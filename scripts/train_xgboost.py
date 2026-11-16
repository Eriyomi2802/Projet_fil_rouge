"""
train_xgboost.py
=================
Entraînement du second modèle de détection de fraude : XGBoost (supervisé).

STRATÉGIE (même logique qu'Isolation Forest, pour comparaison équitable) :
    - Entraînement sur kaggle_creditcard (avec V1-V28 + features ETL)
    - Split train/test (80/20) pour une évaluation rigoureuse et non biaisée
    - Test de robustesse sur kaggle_ieee (features communes uniquement,
      car IEEE-CIS n'a pas les colonnes V1-V28)

DIFFÉRENCE CLÉ AVEC ISOLATION FOREST :
    XGBoost est supervisé : il utilise la colonne is_fraud PENDANT
    l'entraînement. C'est pour cela qu'il devrait obtenir de meilleures
    performances, mais il ne pourra pas être utilisé sur des données
    sans label (ex. données Odoo non labellisées), contrairement à
    Isolation Forest. Cette complémentarité sera documentée dans le
    Livrable Phase 2.

GESTION DU DÉSÉQUILIBRE :
    Le dataset Credit Card Fraud est très déséquilibré (0.17% de fraude).
    On utilise scale_pos_weight pour compenser, plutôt que de sous-échantillonner
    (ce qui ferait perdre de l'information).

MODÈLES SAUVEGARDÉS :
    - models/xgboost_v1.joblib              : modèle entraîné sur 33 features (V1-V28 + communes)
    - models/scaler_xgboost_v1.joblib       : scaler associé (33 features)
    - models/xgboost_common_v1.joblib       : modèle entraîné sur 5 features communes
    - models/scaler_xgboost_common_v1.joblib : scaler associé (5 features communes)
      → Ces deux derniers sont utilisés pour le scoring via l'API,
        qui ne dispose que des 5 features communes.

Usage :
    python scripts/train_xgboost.py

Hélène Cakposse — MSc Data Engineering ECE Paris 2026
"""

import os
import time
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from sqlalchemy import create_engine, text
from pymongo import MongoClient
from dotenv import load_dotenv
from loguru import logger

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, precision_score, recall_score,
    average_precision_score
)

load_dotenv()

POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'filrouge')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)

MONGO_URL = (
    f"mongodb://{os.getenv('MONGO_USER', 'filrouge')}:"
    f"{os.getenv('MONGO_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('MONGO_HOST', 'localhost')}:"
    f"{os.getenv('MONGO_PORT', '27017')}"
)

CREDITCARD_CSV = "data/raw/creditcard.csv"
MODEL_OUTPUT_PATH        = "models/xgboost_v1.joblib"
SCALER_OUTPUT_PATH       = "models/scaler_xgboost_v1.joblib"
MODEL_COMMON_OUTPUT_PATH  = "models/xgboost_common_v1.joblib"
SCALER_COMMON_OUTPUT_PATH = "models/scaler_xgboost_common_v1.joblib"
MODEL_NAME    = "xgboost"
MODEL_VERSION = "v1"

logger.add("logs/train_xgboost.log", rotation="10 MB", retention="30 days")


def get_engine():
    return create_engine(POSTGRES_URL)

def get_mongo():
    return MongoClient(MONGO_URL)


# ============================================================
# 1. Chargement des données
# ============================================================
def load_training_data(engine) -> pd.DataFrame:
    """Fusionne les features V1-V28 (CSV) avec les features ETL (PostgreSQL)."""
    logger.info("Chargement des données d'entraînement (kaggle_creditcard)...")

    query = """
        SELECT raw_id, amount, is_fraud, hour_of_day, day_of_week,
               is_weekend, amount_zscore
        FROM clean_transactions
        WHERE source = 'kaggle_creditcard' AND quality_flag = 'OK'
        ORDER BY raw_id
    """
    clean_df = pd.read_sql(query, engine)
    logger.info(f"{len(clean_df):,} lignes lues depuis clean_transactions")

    raw_df = pd.read_csv(CREDITCARD_CSV)
    raw_df["raw_id"] = raw_df.index + 1

    pca_cols = [c for c in raw_df.columns if c.startswith("V")]
    raw_df = raw_df[["raw_id"] + pca_cols]

    merged = clean_df.merge(raw_df, on="raw_id", how="inner")
    logger.info(f"{len(merged):,} lignes après fusion avec les features V1-V28")

    return merged


def load_test_data(engine) -> pd.DataFrame:
    """Charge les features communes disponibles pour IEEE-CIS."""
    logger.info("Chargement des données de test (kaggle_ieee)...")

    query = """
        SELECT raw_id, amount, is_fraud, hour_of_day, day_of_week,
               is_weekend, amount_zscore
        FROM clean_transactions
        WHERE source = 'kaggle_ieee' AND quality_flag = 'OK'
        ORDER BY raw_id
    """
    df = pd.read_sql(query, engine)
    logger.info(f"{len(df):,} lignes lues pour le test de robustesse")
    return df


def prepare_features(df: pd.DataFrame, feature_cols: list) -> np.ndarray:
    X = df[feature_cols].copy()
    X = X.fillna(0)
    return X.values


# ============================================================
# 2. Entraînement supervisé avec split train/test
# ============================================================
def train_model(X_train_scaled, y_train, scale_pos_weight: float):
    """Entraîne XGBoost en supervisé."""
    logger.info(f"Entraînement de XGBoost (scale_pos_weight={scale_pos_weight:.1f})...")

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1
    )

    start = time.time()
    model.fit(X_train_scaled, y_train)
    elapsed = round(time.time() - start, 2)
    logger.success(f"Entraînement terminé en {elapsed}s")
    return model, elapsed


# ============================================================
# 3. Évaluation
# ============================================================
def evaluate(model, scaler, df, feature_cols: list, dataset_name: str,
             y_override=None, X_override=None):
    """Évalue le modèle XGBoost sur un dataset donné."""
    logger.info(f"Évaluation sur {dataset_name}...")

    if X_override is not None:
        X_scaled = X_override
        y_true = y_override
    else:
        X = prepare_features(df, feature_cols)
        X_scaled = scaler.transform(X)
        y_true = df["is_fraud"].astype(int).values

    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)[:, 1]

    metrics = {
        "dataset": dataset_name,
        "n_samples": len(y_true),
        "n_fraud_real": int(y_true.sum()),
        "n_anomalies_detected": int(predictions.sum()),
        "precision": round(precision_score(y_true, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_true, predictions, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, predictions, zero_division=0), 4),
        "auc_roc": round(roc_auc_score(y_true, probabilities), 4),
        "pr_auc": round(average_precision_score(y_true, probabilities), 4),
    }

    cm = confusion_matrix(y_true, predictions)
    logger.info(f"--- Résultats sur {dataset_name} ---")
    logger.info(f"F1-score : {metrics['f1_score']}")
    logger.info(f"AUC-ROC  : {metrics['auc_roc']}")
    logger.info(f"PR-AUC   : {metrics['pr_auc']}")
    logger.info(f"Precision: {metrics['precision']}  |  Recall: {metrics['recall']}")
    logger.info(f"Matrice de confusion :\n{cm}")
    logger.info(classification_report(y_true, predictions, target_names=["Normal", "Fraude"]))

    return metrics, predictions, probabilities


# ============================================================
# 4. Stockage des prédictions
# ============================================================
def store_predictions(engine, raw_ids, predictions, scores, source: str):
    """Stocke les prédictions XGBoost, par chunks, avec protection anti-doublons."""
    with engine.connect() as conn:
        existing = conn.execute(text("""
            SELECT COUNT(*) as n FROM predictions p
            JOIN clean_transactions c ON p.transaction_id = c.id
            WHERE c.source = :s AND p.model_name = :m
        """), {"s": source, "m": MODEL_NAME}).fetchone().n

    if existing > 0:
        logger.warning(f"{existing:,} prédictions déjà présentes pour {source} (xgboost) — insertion sautée.")
        return

    logger.info(f"Stockage des prédictions pour {source}...")

    with engine.connect() as conn:
        result = conn.execute(text(
            "SELECT id, raw_id FROM clean_transactions WHERE source = :s"
        ), {"s": source})
        id_map = {row.raw_id: row.id for row in result}

    records = []
    for raw_id, pred, score in zip(raw_ids, predictions, scores):
        clean_id = id_map.get(raw_id)
        if clean_id is None:
            continue
        records.append({
            "transaction_id": clean_id,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "prediction": bool(pred),
            "confidence": round(float(score), 4),
        })

    if not records:
        logger.warning(f"Aucune prédiction à stocker pour {source}.")
        return

    pred_df = pd.DataFrame(records)
    CHUNK = 20_000
    total = len(pred_df)
    for start in range(0, total, CHUNK):
        end = min(start + CHUNK, total)
        pred_df.iloc[start:end].to_sql(
            "predictions", engine, if_exists="append", index=False, method="multi"
        )
        logger.info(f"  {end:,}/{total:,} prédictions insérées pour {source}...")

    logger.success(f"{total:,} prédictions stockées pour {source}")


# ============================================================
# Pipeline principal
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("Entraînement XGBoost — Détection de fraude (supervisé)")
    logger.info("=" * 60)

    os.makedirs("models", exist_ok=True)
    engine = get_engine()
    mongo_client = get_mongo()
    db = mongo_client["pipeline_logs"]

    common_features = ["amount", "hour_of_day", "day_of_week", "is_weekend", "amount_zscore"]

    # --- Chargement et préparation ---
    full_df = load_training_data(engine)
    pca_cols = [c for c in full_df.columns if c.startswith("V")]
    train_features = common_features + pca_cols

    X = prepare_features(full_df, train_features)
    y = full_df["is_fraud"].astype(int).values

    # --- Split train/test 80/20 stratifié ---
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, full_df["raw_id"].values,
        test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Split : {len(X_train):,} lignes train, {len(X_test):,} lignes test")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model, train_duration = train_model(X_train_scaled, y_train, scale_pos_weight)

    # --- Évaluation sur le jeu de test interne ---
    metrics_test_internal, preds_internal, probs_internal = evaluate(
        model, scaler, None, train_features, "kaggle_creditcard (test interne 20%)",
        y_override=y_test, X_override=X_test_scaled
    )
    store_predictions(engine, idx_test, preds_internal, probs_internal, "kaggle_creditcard")

    # --- Modèle sur features communes (pour API et Odoo) ---
    test_ieee_df = load_test_data(engine)
    X_train_common = prepare_features(full_df, common_features)
    y_train_common = full_df["is_fraud"].astype(int).values

    scaler_common = StandardScaler()
    X_train_common_scaled = scaler_common.fit_transform(X_train_common)
    scale_pos_weight_common = (y_train_common == 0).sum() / max((y_train_common == 1).sum(), 1)

    model_common, _ = train_model(X_train_common_scaled, y_train_common, scale_pos_weight_common)
    metrics_ieee, preds_ieee, probs_ieee = evaluate(
        model_common, scaler_common, test_ieee_df, common_features, "kaggle_ieee (test robustesse)"
    )
    store_predictions(engine, test_ieee_df["raw_id"].values, preds_ieee, probs_ieee, "kaggle_ieee")

    # --- Feature importance ---
    importances = model.feature_importances_
    feature_importance = sorted(
        zip(train_features, importances), key=lambda x: x[1], reverse=True
    )[:10]
    logger.info("Top 10 features les plus importantes :")
    for feat, imp in feature_importance:
        logger.info(f"  {feat}: {imp:.4f}")

    # --- Sauvegarde des 4 artefacts ---
    joblib.dump(model, MODEL_OUTPUT_PATH)
    joblib.dump(scaler, SCALER_OUTPUT_PATH)
    joblib.dump(model_common, MODEL_COMMON_OUTPUT_PATH)
    joblib.dump(scaler_common, SCALER_COMMON_OUTPUT_PATH)
    logger.success(f"Modèle principal sauvegardé  : {MODEL_OUTPUT_PATH}")
    logger.success(f"Modèle commun sauvegardé     : {MODEL_COMMON_OUTPUT_PATH}")
    logger.success(f"Scaler commun sauvegardé     : {SCALER_COMMON_OUTPUT_PATH}")

    # --- Log MongoDB ---
    log_entry = {
        "pipeline": "train_xgboost",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now().isoformat(),
        "training_duration_seconds": train_duration,
        "hyperparameters": {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "scale_pos_weight": round(scale_pos_weight, 2),
            "random_state": 42
        },
        "features_used_training": train_features,
        "features_used_common": common_features,
        "artifacts": {
            "model_full": MODEL_OUTPUT_PATH,
            "scaler_full": SCALER_OUTPUT_PATH,
            "model_common": MODEL_COMMON_OUTPUT_PATH,
            "scaler_common": SCALER_COMMON_OUTPUT_PATH,
        },
        "feature_importance_top10": [{"feature": f, "importance": float(i)} for f, i in feature_importance],
        "metrics_test_internal": metrics_test_internal,
        "metrics_test_ieee": metrics_ieee,
    }
    db["model_runs"].insert_one(log_entry)

    # --- Résumé final ---
    logger.info("=" * 60)
    logger.success("RÉSUMÉ FINAL")
    logger.info("=" * 60)
    logger.info(f"[Test interne 20%] Credit Card Fraud : F1={metrics_test_internal['f1_score']} | "
                f"Recall={metrics_test_internal['recall']} | Precision={metrics_test_internal['precision']} | "
                f"AUC-ROC={metrics_test_internal['auc_roc']} | PR-AUC={metrics_test_internal['pr_auc']}")
    logger.info(f"[Test robustesse]  IEEE-CIS          : F1={metrics_ieee['f1_score']} | "
                f"Recall={metrics_ieee['recall']} | Precision={metrics_ieee['precision']} | "
                f"AUC-ROC={metrics_ieee['auc_roc']} | PR-AUC={metrics_ieee['pr_auc']}")
    logger.info("=" * 60)
    logger.info("COMPARAISON AVEC ISOLATION FOREST :")
    logger.info("  (même jeu de test 20 % stratifié, random_state=42)")
    logger.info("  Isolation Forest (non supervisé) : F1=0.2029 | Recall=0.2143 | AUC-ROC=0.9516 | PR-AUC=0.0992")
    logger.info(f"  XGBoost (supervisé)              : F1={metrics_test_internal['f1_score']} | "
                f"Recall={metrics_test_internal['recall']} | AUC-ROC={metrics_test_internal['auc_roc']} | "
                f"PR-AUC={metrics_test_internal['pr_auc']}")
    logger.info("=" * 60)
    logger.info("Artefacts disponibles dans models/ :")
    logger.info(f"  {MODEL_OUTPUT_PATH}          (33 features)")
    logger.info(f"  {MODEL_COMMON_OUTPUT_PATH}   (5 features, pour l'API)")
    logger.info(f"  {SCALER_COMMON_OUTPUT_PATH}  (scaler 5 features, pour l'API)")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()