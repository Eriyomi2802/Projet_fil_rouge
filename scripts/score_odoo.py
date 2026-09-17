"""
score_odoo.py
==============
Application du modèle Isolation Forest pré-entraîné aux données Odoo.

LOGIQUE :
    Le modèle isolation_forest_common_v1.joblib a été entraîné sur
    kaggle_creditcard avec uniquement les 5 features communes :
        - amount
        - hour_of_day
        - day_of_week
        - is_weekend
        - amount_zscore

    Ce modèle et son scaler (scaler_common_v1.joblib) sont chargés
    directement depuis le dossier models/ — aucun réentraînement,
    aucune recréation de scaler. C'est la garantie de reproductibilité
    et de traçabilité exigée par MiFID II.

    Le modèle renvoie un score d'anomalie pour chaque facture.
    Plus le score est élevé, plus la facture est inhabituelle.

    IMPORTANT : Isolation Forest est non supervisé — il ne dit pas
    qu'une facture EST frauduleuse, mais qu'elle est INHABITUELLE
    par rapport aux patterns appris sur les données d'entraînement.
    C'est à un analyste Symphonia de juger si l'anomalie est réelle.

Usage :
    python scripts/score_odoo.py

Helene Cakposse — MSc Data Engineering ECE Paris 2026
"""

import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from sqlalchemy import create_engine, text
from pymongo import MongoClient
from dotenv import load_dotenv
from loguru import logger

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

MODEL_PATH  = "models/isolation_forest_common_v1.joblib"
SCALER_PATH = "models/scaler_common_v1.joblib"
MODEL_NAME    = "isolation_forest"
MODEL_VERSION = "v1"
SOURCE = "odoo"

COMMON_FEATURES = ["amount", "hour_of_day", "day_of_week", "is_weekend", "amount_zscore"]

logger.add("logs/score_odoo.log", rotation="10 MB", retention="30 days")


def get_engine():
    return create_engine(POSTGRES_URL)

def get_mongo():
    return MongoClient(MONGO_URL)


# ============================================================
# Chargement des données Odoo
# ============================================================
def load_odoo_data(engine) -> pd.DataFrame:
    logger.info("Chargement des données Odoo depuis clean_transactions...")

    query = """
        SELECT id, raw_id, amount, hour_of_day, day_of_week,
               is_weekend, amount_zscore, transaction_date,
               transaction_type, quality_flag
        FROM clean_transactions
        WHERE source = 'odoo' AND quality_flag = 'OK'
        ORDER BY id
    """
    df = pd.read_sql(query, engine)
    logger.info(f"{len(df)} factures Odoo chargées")
    return df


# ============================================================
# Protection anti-doublons
# ============================================================
def already_scored(engine) -> int:
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT COUNT(*) as n FROM predictions p
            JOIN clean_transactions c ON p.transaction_id = c.id
            WHERE c.source = :s AND p.model_name = :m
        """), {"s": SOURCE, "m": MODEL_NAME})
        return result.fetchone().n


def delete_scores(engine):
    with engine.connect() as conn:
        conn.execute(text("""
            DELETE FROM predictions
            WHERE transaction_id IN (
                SELECT id FROM clean_transactions WHERE source = :s
            )
            AND model_name = :m
        """), {"s": SOURCE, "m": MODEL_NAME})
        conn.commit()
    logger.info("Anciens scores Odoo supprimés.")


# ============================================================
# Scoring
# ============================================================
def score(model, scaler, df: pd.DataFrame):
    """Applique le modèle Isolation Forest aux données Odoo."""
    logger.info("Application du modèle Isolation Forest...")

    X = df[COMMON_FEATURES].fillna(0).values
    X_scaled = scaler.transform(X)

    raw_predictions = model.predict(X_scaled)       # -1 = anomalie, 1 = normal
    predictions = (raw_predictions == -1).astype(int)

    scores = -model.decision_function(X_scaled)     # Plus haut = plus suspect

    # Normalisation entre 0 et 1
    score_min, score_max = scores.min(), scores.max()
    if score_max > score_min:
        normalized = ((scores - score_min) / (score_max - score_min)).round(4)
    else:
        normalized = np.zeros(len(scores))

    return predictions, normalized


# ============================================================
# Stockage des prédictions
# ============================================================
def store_scores(engine, df: pd.DataFrame, predictions, scores):
    logger.info("Stockage des scores dans la table predictions...")

    records = []
    for i, (_, row) in enumerate(df.iterrows()):
        records.append({
            "transaction_id": int(row["id"]),
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "prediction": bool(predictions[i]),
            "confidence": float(scores[i]),
        })

    pred_df = pd.DataFrame(records)
    pred_df.to_sql("predictions", engine, if_exists="append", index=False, method="multi")
    logger.success(f"{len(pred_df)} scores stockés pour la source odoo")


# ============================================================
# Rapport des anomalies détectées
# ============================================================
def print_anomaly_report(engine, df: pd.DataFrame, predictions, scores):
    """Affiche un rapport lisible des factures signalées comme anomalies."""

    anomaly_indices = np.where(predictions == 1)[0]

    logger.info("=" * 60)
    logger.info("RAPPORT D'ANOMALIES — FACTURES ODOO SYMPHONIA")
    logger.info("=" * 60)
    logger.info(f"Total factures analysées : {len(df)}")
    logger.info(f"Anomalies détectées      : {len(anomaly_indices)}")
    logger.info(f"Taux d'anomalie          : {len(anomaly_indices)/len(df)*100:.1f}%")
    logger.info("-" * 60)

    if len(anomaly_indices) == 0:
        logger.info("Aucune anomalie détectée.")
        return

    # Récupère les infos brutes depuis raw_transactions
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT r.amount, r.transaction_type,
                   r.transaction_date, r.sender_code
            FROM raw_transactions r
            JOIN clean_transactions c ON c.raw_id = r.id
            WHERE r.source = 'odoo'
            ORDER BY c.id
        """))
        raw_rows = list(result)

    logger.info("Factures signalées comme inhabituelles :")
    logger.info("-" * 60)

    for idx in anomaly_indices:
        if idx < len(raw_rows):
            raw = raw_rows[idx]
            logger.warning(
                f"  Score : {scores[idx]:.3f} | "
                f"Montant : {raw.amount:.2f} € | "
                f"Type : {raw.transaction_type} | "
                f"Date : {raw.transaction_date} | "
                f"Client : {raw.sender_code}"
            )

    logger.info("=" * 60)
    logger.info("Note : ces factures sont INHABITUELLES, pas nécessairement frauduleuses.")
    logger.info("Une revue manuelle par un analyste Symphonia est recommandée.")
    logger.info("=" * 60)


# ============================================================
# Pipeline principal
# ============================================================
def main():
    logger.info("=" * 60)
    logger.info("Scoring Odoo — Isolation Forest")
    logger.info("=" * 60)

    engine = get_engine()
    mongo_client = get_mongo()
    db = mongo_client["pipeline_logs"]

    # Vérification des artefacts
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Modèle introuvable : {MODEL_PATH}")
        logger.error("Lance d'abord : python scripts/train_isolation_forest.py")
        return

    if not os.path.exists(SCALER_PATH):
        logger.error(f"Scaler introuvable : {SCALER_PATH}")
        logger.error("Lance d'abord : python scripts/train_isolation_forest.py")
        return

    # Chargement des artefacts sauvegardés
    logger.info(f"Chargement du modèle  : {MODEL_PATH}")
    logger.info(f"Chargement du scaler  : {SCALER_PATH}")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    logger.success("Modèle et scaler chargés depuis les artefacts sauvegardés")

    # Chargement des données Odoo
    df = load_odoo_data(engine)
    if df.empty:
        logger.error("Aucune donnée Odoo dans clean_transactions.")
        logger.error("Lance d'abord : python scripts/collect_odoo.py")
        logger.error("Puis : python scripts/etl_clean_transform.py --source odoo")
        return

    # Protection anti-doublons
    existing = already_scored(engine)
    if existing > 0:
        logger.warning(f"{existing} scores déjà présents — suppression et recalcul...")
        delete_scores(engine)

    # Scoring
    predictions, normalized_scores = score(model, scaler, df)

    # Stockage
    store_scores(engine, df, predictions, normalized_scores)

    # Rapport
    print_anomaly_report(engine, df, predictions, normalized_scores)

    # Log MongoDB
    log_entry = {
        "pipeline": "score_odoo",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "model_artifact": MODEL_PATH,
        "scaler_artifact": SCALER_PATH,
        "scored_at": datetime.now().isoformat(),
        "source": SOURCE,
        "n_invoices": len(df),
        "n_anomalies": int(predictions.sum()),
        "anomaly_rate": round(float(predictions.sum()) / len(df) * 100, 2),
        "features_used": COMMON_FEATURES,
    }
    db["scoring_runs"].insert_one(log_entry)
    logger.success("Log MongoDB enregistré")


if __name__ == "__main__":
    main()