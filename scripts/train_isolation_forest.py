"""
train_isolation_forest.py
==========================
Entraînement du premier modèle de détection d'anomalies : Isolation Forest.

STRATÉGIE (conforme au Livrable Phase 1) :
    - Entraînement sur kaggle_creditcard (dataset principal, bien documenté)
    - Test de robustesse sur kaggle_ieee (validation croisée, contexte différent)
    - Isolation Forest est non supervisé : il ne regarde PAS la colonne is_fraud
      pendant l'entraînement, ce qui le rend utilisable plus tard sur les
      données Odoo (qui n'auront pas de label de fraude).

FEATURES UTILISÉES :
    - V1 à V28 (depuis le CSV original — features PCA, cœur du dataset)
    - Amount (montant brut)
    - amount_zscore, hour_of_day, day_of_week, is_weekend
      (depuis clean_transactions — features calculées par le pipeline ETL)

MODÈLES SAUVEGARDÉS :
    - models/isolation_forest_v1.joblib  : modèle entraîné sur 33 features (V1-V28 + communes)
    - models/scaler_v1.joblib            : scaler associé (33 features)
    - models/isolation_forest_common_v1.joblib : modèle entraîné sur 5 features communes
    - models/scaler_common_v1.joblib           : scaler associé (5 features communes)
      → Ces deux derniers sont utilisés pour scorer les données Odoo,
        qui ne disposent pas des colonnes V1-V28.

Le label is_fraud n'est utilisé qu'APRÈS la prédiction, pour évaluer
la performance du modèle (F1-score, AUC-ROC, PR-AUC, matrice de confusion).

ÉVALUATION :
    Le modèle principal (33 features) est entraîné sur 80 % de Credit Card
    et évalué sur les 20 % restants (split stratifié, random_state=42),
    soit exactement le même découpage que train_xgboost.py, pour une
    comparaison équitable entre les deux modèles.

Usage :
    python scripts/train_isolation_forest.py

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

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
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
MODEL_OUTPUT_PATH         = "models/isolation_forest_v1.joblib"
SCALER_OUTPUT_PATH        = "models/scaler_v1.joblib"
MODEL_COMMON_OUTPUT_PATH  = "models/isolation_forest_common_v1.joblib"
SCALER_COMMON_OUTPUT_PATH = "models/scaler_common_v1.joblib"
MODEL_NAME    = "isolation_forest"
MODEL_VERSION = "v1"

logger.add("logs/train_isolation_forest.log", rotation="10 MB", retention="30 days")


def get_engine():
    return create_engine(POSTGRES_URL)

def get_mongo():
    return MongoClient(MONGO_URL)


# ============================================================
# 1. Chargement des données d'entraînement (Credit Card Fraud)
# ============================================================
def load_training_data(engine) -> pd.DataFrame:
    """
    Fusionne les features V1-V28 du CSV original avec les features
    calculées par le pipeline ETL (amount_zscore, hour_of_day, etc.)
    """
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


# ============================================================
# 2. Chargement des données de test (IEEE-CIS)
# ============================================================
def load_test_data(engine) -> pd.DataFrame:
    """Charge les features disponibles pour IEEE-CIS (sans V1-V28)."""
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


# ============================================================
# 3. Préparation des features
# ============================================================
def prepare_features(df: pd.DataFrame, feature_cols: list) -> np.ndarray:
    """Sélectionne et nettoie les colonnes de features pour le modèle."""
    X = df[feature_cols].copy()
    X = X.fillna(0)
    return X.values


# ============================================================
# 4. Entraînement
# ============================================================
def train_model(X_train_scaled: np.ndarray):
    """Entraîne Isolation Forest en non supervisé."""
    logger.info("Entraînement d'Isolation Forest...")
    model = IsolationForest(
        n_estimators=200,
        contamination=0.0017,
        max_samples="auto",
        random_state=42,
        n_jobs=-1
    )
    start = time.time()
    model.fit(X_train_scaled)
    elapsed = round(time.time() - start, 2)
    logger.success(f"Entraînement terminé en {elapsed}s")
    return model, elapsed


# ============================================================
# 5. Évaluation
# ============================================================
def evaluate(model, scaler, df: pd.DataFrame, feature_cols: list, dataset_name: str):
    """Évalue le modèle sur un dataset donné."""
    logger.info(f"Évaluation sur {dataset_name}...")

    X = prepare_features(df, feature_cols)
    X_scaled = scaler.transform(X)

    raw_predictions = model.predict(X_scaled)
    predictions = (raw_predictions == -1).astype(int)

    scores = model.decision_function(X_scaled)
    anomaly_scores = -scores

    y_true = df["is_fraud"].astype(int).values

    metrics = {
        "dataset": dataset_name,
        "n_samples": len(df),
        "n_fraud_real": int(y_true.sum()),
        "n_anomalies_detected": int(predictions.sum()),
        "precision": round(precision_score(y_true, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_true, predictions, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, predictions, zero_division=0), 4),
        "auc_roc": round(roc_auc_score(y_true, anomaly_scores), 4),
        "pr_auc": round(average_precision_score(y_true, anomaly_scores), 4),
    }

    cm = confusion_matrix(y_true, predictions)
    logger.info(f"--- Résultats sur {dataset_name} ---")
    logger.info(f"F1-score : {metrics['f1_score']}")
    logger.info(f"AUC-ROC  : {metrics['auc_roc']}")
    logger.info(f"PR-AUC   : {metrics['pr_auc']}")
    logger.info(f"Precision: {metrics['precision']}  |  Recall: {metrics['recall']}")
    logger.info(f"Matrice de confusion :\n{cm}")
    logger.info(classification_report(y_true, predictions, target_names=["Normal", "Fraude"]))

    return metrics, predictions, anomaly_scores, df["raw_id"].values


# ============================================================
# 6. Stockage des prédictions dans PostgreSQL
# ============================================================
def store_predictions(engine, raw_ids, predictions, scores, source: str):
    """Stocke les prédictions par chunks, avec protection anti-doublons."""
    with engine.connect() as conn:
        existing = conn.execute(text("""
            SELECT COUNT(*) as n FROM predictions p
            JOIN clean_transactions c ON p.transaction_id = c.id
            WHERE c.source = :s AND p.model_name = :m
        """), {"s": source, "m": MODEL_NAME}).fetchone().n

    if existing > 0:
        logger.warning(f"{existing:,} prédictions déjà présentes pour {source} — insertion sautée.")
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
            "confidence": float(score) if not np.isnan(score) else 0.0,
        })

    if not records:
        logger.warning(f"Aucune prédiction à stocker pour {source}.")
        return

    pred_df = pd.DataFrame(records)
    pred_df["confidence"] = (
        (pred_df["confidence"] - pred_df["confidence"].min())
        / (pred_df["confidence"].max() - pred_df["confidence"].min() + 1e-9)
    ).round(4)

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
    logger.info("Entraînement Isolation Forest — Détection d'anomalies")
    logger.info("=" * 60)

    os.makedirs("models", exist_ok=True)
    engine = get_engine()
    mongo_client = get_mongo()
    db = mongo_client["pipeline_logs"]

    common_features = ["amount", "hour_of_day", "day_of_week", "is_weekend", "amount_zscore"]

    # --- Entraînement sur Credit Card Fraud (avec V1-V28) ---
    train_df = load_training_data(engine)
    pca_cols = [c for c in train_df.columns if c.startswith("V")]
    train_features = common_features + pca_cols

    # --- Split train/test 80/20 stratifié (même découpage que XGBoost) ---
    tr_df, te_df = train_test_split(
        train_df, test_size=0.2, random_state=42, stratify=train_df["is_fraud"]
    )
    logger.info(f"Split : {len(tr_df):,} lignes train, {len(te_df):,} lignes test")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(prepare_features(tr_df, train_features))

    model, train_duration = train_model(X_train_scaled)

    # --- Évaluation sur le jeu de test (20 %) ---
    metrics_train, preds_train, scores_train, ids_train = evaluate(
        model, scaler, te_df, train_features, "kaggle_creditcard (test 20%)"
    )
    store_predictions(engine, ids_train, preds_train, scores_train, "kaggle_creditcard")

    # --- Modèle sur features communes (pour IEEE-CIS et Odoo) ---
    test_df = load_test_data(engine)
    X_train_common = prepare_features(train_df, common_features)
    scaler_common = StandardScaler()
    X_train_common_scaled = scaler_common.fit_transform(X_train_common)

    model_common, _ = train_model(X_train_common_scaled)
    metrics_test, preds_test, scores_test, ids_test = evaluate(
        model_common, scaler_common, test_df, common_features, "kaggle_ieee (test robustesse)"
    )
    store_predictions(engine, ids_test, preds_test, scores_test, "kaggle_ieee")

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
        "pipeline": "train_isolation_forest",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now().isoformat(),
        "training_duration_seconds": train_duration,
        "hyperparameters": {
            "n_estimators": 200,
            "contamination": 0.0017,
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
        "evaluation": "split 80/20 stratifié, random_state=42",
        "metrics_test_internal": metrics_train,
        "metrics_test_ieee": metrics_test,
    }
    db["model_runs"].insert_one(log_entry)

    # --- Résumé final ---
    logger.info("=" * 60)
    logger.success("RÉSUMÉ FINAL")
    logger.info("=" * 60)
    logger.info(f"[Test interne 20%] Credit Card Fraud : F1={metrics_train['f1_score']} | "
                f"Recall={metrics_train['recall']} | Precision={metrics_train['precision']} | "
                f"AUC-ROC={metrics_train['auc_roc']} | PR-AUC={metrics_train['pr_auc']}")
    logger.info(f"[Test robustesse]  IEEE-CIS          : F1={metrics_test['f1_score']} | "
                f"Recall={metrics_test['recall']} | Precision={metrics_test['precision']} | "
                f"AUC-ROC={metrics_test['auc_roc']} | PR-AUC={metrics_test['pr_auc']}")
    logger.info("=" * 60)
    logger.info("Artefacts disponibles dans models/ :")
    logger.info(f"  {MODEL_OUTPUT_PATH}         (33 features, pour Credit Card)")
    logger.info(f"  {MODEL_COMMON_OUTPUT_PATH}  (5 features, pour Odoo)")
    logger.info(f"  {SCALER_COMMON_OUTPUT_PATH} (scaler 5 features, pour Odoo)")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()