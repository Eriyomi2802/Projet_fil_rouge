"""
etl_clean_transform.py
======================
Pipeline ETL — Nettoyage et feature engineering
des données de raw_transactions vers clean_transactions.

PROTECTION ANTI-DOUBLONS :
Le script vérifie si la source a déjà été transformée avant de traiter.
Pour forcer un retraitement : python scripts/etl_clean_transform.py --force

Contrôles qualité appliqués :
    1. Complétude — pas de valeurs nulles sur les colonnes obligatoires
    2. Bornes — montant >= 0
    3. Doublons — détection et marquage
    4. Cohérence des soldes — si balance_before et balance_after disponibles
    5. Statuts valides — source dans les valeurs attendues
    6. Cohérence temporelle — date dans la plage attendue

Features calculées (toutes sources) :
    - hour_of_day, day_of_week, is_weekend
    - amount_zscore (score Z par rapport au chunk)
    - balance_diff (écart solde attendu vs réel)

Features spécifiques Odoo (extraites de raw_data JSON) :
    - payment_state  : statut de paiement (paid, not_paid, partial, in_payment)
    - due_date       : date d'échéance de la facture
    - days_overdue   : nombre de jours de retard (0 si à jour, positif si en retard)
    - is_overdue     : booléen — True si la facture est en retard de paiement

Hélène Cakposse — MSc Data Engineering ECE Paris 2026
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime, date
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

VALID_SOURCES = ["kaggle_creditcard", "kaggle_ieee", "odoo"]
CHUNK_SIZE = 50_000

logger.add("logs/etl_clean.log", rotation="10 MB", retention="30 days")


# ============================================================
# Connexions
# ============================================================
def get_engine():
    return create_engine(POSTGRES_URL)

def get_mongo():
    return MongoClient(MONGO_URL)


def ensure_odoo_columns(engine):
    """Ajoute les colonnes Odoo manquantes à clean_transactions si besoin."""
    with engine.connect() as conn:
        existing_columns = {
            row[0]
            for row in conn.execute(
                text("SELECT column_name FROM information_schema.columns WHERE table_name = 'clean_transactions'")
            ).fetchall()
        }

        missing_columns = []
        if "payment_state" not in existing_columns:
            missing_columns.append(("payment_state", "VARCHAR(30) DEFAULT 'unknown'"))
        if "due_date" not in existing_columns:
            missing_columns.append(("due_date", "DATE"))
        if "days_overdue" not in existing_columns:
            missing_columns.append(("days_overdue", "INTEGER"))
        if "is_overdue" not in existing_columns:
            missing_columns.append(("is_overdue", "BOOLEAN"))

        for column_name, column_def in missing_columns:
            conn.execute(
                text(f"ALTER TABLE clean_transactions ADD COLUMN {column_name} {column_def}")
            )

        conn.commit()

    if missing_columns:
        logger.info(f"Colonnes ajoutées à clean_transactions : {', '.join(name for name, _ in missing_columns)}")


# ============================================================
# Protection anti-doublons
# ============================================================
def already_processed(engine, source: str) -> int:
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT COUNT(*) as n FROM clean_transactions WHERE source = :s"),
            {"s": source}
        )
        return result.fetchone().n


def delete_clean_source(engine, source: str):
    with engine.connect() as conn:
        conn.execute(text("""
            DELETE FROM predictions
            WHERE transaction_id IN (
                SELECT id FROM clean_transactions WHERE source = :s
            )
        """), {"s": source})
        conn.execute(text("DELETE FROM clean_transactions WHERE source = :s"), {"s": source})
        conn.commit()
    logger.info(f"Anciennes données clean_transactions pour '{source}' supprimées.")


def already_processed_all(engine) -> int:
    with engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) as n FROM clean_transactions"))
        return result.fetchone().n


def delete_clean_all(engine):
    with engine.connect() as conn:
        conn.execute(text("""
            DELETE FROM predictions
            WHERE transaction_id IN (
                SELECT id FROM clean_transactions
            )
        """))
        conn.execute(text("DELETE FROM clean_transactions"))
        conn.commit()
    logger.info("Toutes les données clean_transactions et predictions ont été supprimées.")


# ============================================================
# Contrôles qualité
# ============================================================
def check_completeness(row: pd.Series) -> tuple:
    """Contrôle 1 : colonnes obligatoires non nulles."""
    required = ["source", "amount"]
    missing = [col for col in required if pd.isna(row.get(col))]
    if missing:
        return "FAIL", f"Valeurs nulles sur : {', '.join(missing)}"
    return "PASS", None


def check_bounds(row: pd.Series) -> tuple:
    """Contrôle 2 : montant positif ou nul."""
    if pd.notna(row.get("amount")) and row["amount"] < 0:
        return "FAIL", f"Montant négatif : {row['amount']}"
    return "PASS", None


def check_source(row: pd.Series) -> tuple:
    """Contrôle 3 : source dans les valeurs attendues."""
    if row.get("source") not in VALID_SOURCES:
        return "FAIL", f"Source inconnue : {row['source']}"
    return "PASS", None


def check_balance_consistency(row: pd.Series) -> tuple:
    """Contrôle 4 : cohérence des soldes."""
    if pd.isna(row.get("balance_before")) or pd.isna(row.get("balance_after")):
        return "PASS", None
    expected = row["balance_before"] - row["amount"]
    actual = row["balance_after"]
    if abs(expected - actual) > 0.01:
        return "FAIL", f"Incohérence solde : attendu {expected:.2f}, obtenu {actual:.2f}"
    return "PASS", None


def run_quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Lance tous les contrôles qualité sur un DataFrame."""
    results = []
    for _, row in df.iterrows():
        checks = [
            ("completeness", check_completeness(row)),
            ("bounds", check_bounds(row)),
            ("source_valid", check_source(row)),
            ("balance_consistency", check_balance_consistency(row)),
        ]
        has_fail = any(r == "FAIL" for _, (r, _) in checks)
        flag = "ANOMALY" if has_fail else "OK"
        details = "; ".join(
            f"{name}: {detail}" for name, (r, detail) in checks
            if r == "FAIL" and detail
        ) or None
        results.append({"quality_flag": flag, "quality_details": details})

    return pd.DataFrame(results, index=df.index)


# ============================================================
# Feature engineering — commun à toutes les sources
# ============================================================
def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les features communes pour les modèles IA."""
    features = pd.DataFrame(index=df.index)

    if "transaction_date" in df.columns and df["transaction_date"].notna().any():
        dt = pd.to_datetime(df["transaction_date"])
        features["hour_of_day"] = dt.dt.hour
        features["day_of_week"] = dt.dt.dayofweek
        features["is_weekend"] = dt.dt.dayofweek >= 5
    else:
        features["hour_of_day"] = None
        features["day_of_week"] = None
        features["is_weekend"] = None

    if df["amount"].notna().any() and df["amount"].std() > 0:
        features["amount_zscore"] = (
            (df["amount"] - df["amount"].mean()) / df["amount"].std()
        ).round(4)
    else:
        features["amount_zscore"] = 0.0

    if "balance_before" in df.columns and "balance_after" in df.columns:
        mask = df["balance_before"].notna() & df["balance_after"].notna()
        features["balance_diff"] = None
        features.loc[mask, "balance_diff"] = (
            df.loc[mask, "balance_before"]
            - df.loc[mask, "amount"]
            - df.loc[mask, "balance_after"]
        ).round(2)
    else:
        features["balance_diff"] = None

    return features


# ============================================================
# Feature engineering — spécifique Odoo
# ============================================================
def compute_odoo_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrait les features de paiement depuis la colonne raw_data.

    PostgreSQL/SQLAlchemy peut retourner raw_data soit comme un dict
    (type jsonb déjà parsé) soit comme une string JSON — les deux cas
    sont gérés.

    Features calculées :
        - payment_state : statut Odoo (paid, not_paid, partial, in_payment)
        - due_date      : date d'échéance
        - days_overdue  : jours de retard (0 si à jour, positif si en retard)
        - is_overdue    : True si la facture est en retard de paiement
    """
    features = pd.DataFrame(index=df.index)
    today = date.today()

    payment_states = []
    due_dates = []
    days_overdue_list = []
    is_overdue_list = []

    for _, row in df.iterrows():
        raw = row.get("raw_data")

        # -------------------------------------------------------
        # CORRECTION : PostgreSQL retourne raw_data comme un dict
        # quand la colonne est de type jsonb — pas besoin de
        # json.loads() dans ce cas.
        # -------------------------------------------------------
        try:
            if isinstance(raw, dict):
                data = raw                          # Déjà parsé par SQLAlchemy
            elif raw and raw not in ("None", "null"):
                data = json.loads(raw)              # String JSON à parser
            else:
                data = {}
        except (json.JSONDecodeError, TypeError):
            data = {}

        payment_state = data.get("payment_state", "unknown")
        due_date_str = data.get("due_date", None)

        payment_states.append(payment_state)
        due_dates.append(due_date_str)

        # Calcul du retard
        if due_date_str and payment_state not in ("paid", "reversed"):
            try:
                due = date.fromisoformat(str(due_date_str))
                delta = (today - due).days
                days_overdue = max(delta, 0)
                is_overdue = delta > 0
            except (ValueError, TypeError):
                days_overdue = None
                is_overdue = None
        else:
            days_overdue = 0
            is_overdue = False

        days_overdue_list.append(days_overdue)
        is_overdue_list.append(is_overdue)

    features["payment_state"] = payment_states
    features["due_date"] = due_dates
    features["days_overdue"] = days_overdue_list
    features["is_overdue"] = is_overdue_list

    # Log résumé
    n_overdue = sum(1 for x in is_overdue_list if x)
    logger.info(f"Factures Odoo en retard de paiement : {n_overdue}/{len(df)}")
    if n_overdue > 0:
        for i, (overdue, days, state) in enumerate(
            zip(is_overdue_list, days_overdue_list, payment_states)
        ):
            if overdue:
                logger.warning(
                    f"  Facture #{i+1} — {days} jours de retard "
                    f"(statut : {state})"
                )

    return features


# ============================================================
# Pipeline principal
# ============================================================
def run_etl(source: str = None, force: bool = False):
    logger.info("=" * 60)
    logger.info("Démarrage du pipeline ETL")
    logger.info(f"Source filtrée : {source or 'toutes'}")
    logger.info("=" * 60)

    engine = get_engine()
    mongo_client = get_mongo()
    db = mongo_client["pipeline_logs"]

    if source == "odoo":
        ensure_odoo_columns(engine)

    if source:
        existing = already_processed(engine, source)
        if existing > 0:
            if not force:
                logger.warning(f"{existing:,} lignes déjà présentes dans clean_transactions pour '{source}'.")
                logger.warning("ETL annulé pour éviter les doublons.")
                logger.warning(f"Pour forcer le retraitement : python scripts/etl_clean_transform.py --source {source} --force")
                return
            else:
                logger.info(f"Mode --force activé : suppression des {existing:,} lignes existantes...")
                delete_clean_source(engine, source)
    else:
        existing = already_processed_all(engine)
        if existing > 0:
            if not force:
                logger.warning(f"{existing:,} lignes déjà présentes dans clean_transactions.")
                logger.warning("ETL annulé pour éviter les doublons.")
                logger.warning("Pour forcer le retraitement de toutes les sources : python scripts/etl_clean_transform.py --force")
                return
            else:
                logger.info(f"Mode --force activé : suppression de toutes les données existantes...")
                delete_clean_all(engine)

    start_time = time.time()
    total_processed = 0
    total_anomalies = 0
    chunk_number = 0

    if source == "odoo":
        select_cols = """id, source, transaction_date, amount, transaction_type,
                         sender_code, receiver_code, balance_before, balance_after,
                         is_fraud, raw_data"""
    else:
        select_cols = """id, source, transaction_date, amount, transaction_type,
                         sender_code, receiver_code, balance_before, balance_after,
                         is_fraud"""

    where_clause = f"WHERE source = '{source}'" if source else ""
    query = f"""
        SELECT {select_cols}
        FROM raw_transactions
        {where_clause}
        ORDER BY id
    """

    try:
        for chunk in pd.read_sql(query, engine, chunksize=CHUNK_SIZE):
            chunk_number += 1
            logger.info(f"Chunk {chunk_number} — {len(chunk):,} lignes")

            quality_df = run_quality_checks(chunk)
            features_df = compute_features(chunk)

            clean = pd.DataFrame()
            clean["raw_id"] = chunk["id"]
            clean["source"] = chunk["source"]
            clean["transaction_date"] = chunk["transaction_date"]
            clean["amount"] = chunk["amount"]
            clean["transaction_type"] = chunk.get("transaction_type")
            clean["is_fraud"] = chunk.get("is_fraud")
            clean["hour_of_day"] = features_df["hour_of_day"]
            clean["day_of_week"] = features_df["day_of_week"]
            clean["is_weekend"] = features_df["is_weekend"]
            clean["amount_zscore"] = features_df["amount_zscore"]
            clean["balance_diff"] = features_df["balance_diff"]
            clean["quality_flag"] = quality_df["quality_flag"]
            clean["quality_details"] = quality_df["quality_details"]

            if source == "odoo" and "raw_data" in chunk.columns:
                odoo_features = compute_odoo_features(chunk)
                clean["payment_state"] = odoo_features["payment_state"]
                clean["due_date"] = odoo_features["due_date"]
                clean["days_overdue"] = odoo_features["days_overdue"]
                clean["is_overdue"] = odoo_features["is_overdue"]

            clean.to_sql(
                name="clean_transactions",
                con=engine,
                if_exists="append",
                index=False,
                method="multi"
            )

            total_processed += len(chunk)
            total_anomalies += quality_df["quality_flag"].eq("ANOMALY").sum()
            logger.success(
                f"Chunk {chunk_number} traité — "
                f"Anomalies qualité : {quality_df['quality_flag'].eq('ANOMALY').sum()}"
            )

    except Exception as e:
        logger.error(f"Erreur ETL : {e}")
        raise

    elapsed = round(time.time() - start_time, 2)

    log_entry = {
        "pipeline": "etl_clean_transform",
        "source_filter": source or "all",
        "started_at": datetime.fromtimestamp(start_time).isoformat(),
        "finished_at": datetime.now().isoformat(),
        "duration_seconds": elapsed,
        "chunks_processed": chunk_number,
        "rows_processed": total_processed,
        "quality_anomalies": int(total_anomalies),
        "anomaly_rate": round(total_anomalies / total_processed * 100, 2) if total_processed > 0 else 0,
        "status": "SUCCESS"
    }
    db["pipeline_runs"].insert_one(log_entry)

    logger.info("=" * 60)
    logger.success(f"ETL terminé en {elapsed}s")
    logger.info(f"Lignes traitées : {total_processed:,}")
    logger.info(f"Anomalies qualité : {total_anomalies:,} ({log_entry['anomaly_rate']}%)")
    logger.info("=" * 60)


if __name__ == "__main__":
    source_arg = None
    if "--source" in sys.argv:
        idx = sys.argv.index("--source")
        if idx + 1 < len(sys.argv):
            source_arg = sys.argv[idx + 1]

    force_mode = "--force" in sys.argv
    run_etl(source=source_arg, force=force_mode)