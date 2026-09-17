"""
load_kaggle_ieee.py
====================
Chargement du dataset Kaggle IEEE-CIS Fraud Detection
dans la table raw_transactions de PostgreSQL.

Dataset : https://www.kaggle.com/competitions/ieee-fraud-detection/data
Fichier  : train_transaction.csv (placer dans data/raw/ieee/)
Volume   : 590 540 transactions, ~3.5% de fraudes

PROTECTION ANTI-DOUBLONS :
Le script vérifie si la source existe déjà en base avant de charger.
Pour forcer un rechargement : python scripts/load_kaggle_ieee.py --force

Usage :
    python scripts/load_kaggle_ieee.py
    python scripts/load_kaggle_ieee.py --force

Helene Cakposse — MSc Data Engineering ECE Paris 2026
"""

import os
import sys
import pandas as pd
from datetime import datetime, timedelta
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'filrouge')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)

DATA_PATH = "data/raw/ieee/train_transaction.csv"
CHUNK_SIZE = 50_000
SOURCE_NAME = "kaggle_ieee"


def already_loaded(engine, source: str) -> int:
    """Retourne le nombre de lignes déjà chargées pour cette source."""
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT COUNT(*) as n FROM raw_transactions WHERE source = :s"),
            {"s": source}
        )
        return result.fetchone().n


def delete_source(engine, source: str):
    """Supprime toutes les lignes d'une source donnée (raw + clean + predictions)."""
    with engine.connect() as conn:
        conn.execute(text("""
            DELETE FROM predictions
            WHERE transaction_id IN (
                SELECT id FROM clean_transactions WHERE source = :s
            )
        """), {"s": source})
        conn.execute(text("DELETE FROM clean_transactions WHERE source = :s"), {"s": source})
        conn.execute(text("DELETE FROM raw_transactions WHERE source = :s"), {"s": source})
        conn.commit()
    print(f"Anciennes données '{source}' supprimées.")


def load():
    force = "--force" in sys.argv

    print("=" * 60)
    print("Démarrage du chargement IEEE-CIS Fraud Detection")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print(f"ERREUR : fichier introuvable : {DATA_PATH}")
        print("Vérifie que train_transaction.csv est bien dans data/raw/ieee/")
        return

    engine = create_engine(POSTGRES_URL)

    # Protection anti-doublons
    existing = already_loaded(engine, SOURCE_NAME)
    if existing > 0:
        if not force:
            print(f"ATTENTION : {existing:,} lignes déjà présentes pour '{SOURCE_NAME}'.")
            print("Chargement annulé pour éviter les doublons.")
            print("Pour forcer un rechargement complet :")
            print("  python scripts/load_kaggle_ieee.py --force")
            return
        else:
            print(f"Mode --force activé : suppression des {existing:,} lignes existantes...")
            delete_source(engine, SOURCE_NAME)

    # TransactionDT = secondes écoulées depuis un point de référence arbitraire
    # On reconstruit une date approximative pour rester cohérent avec le schéma
    base_date = datetime(2017, 12, 1)

    total = 0

    for chunk in pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE):
        df = pd.DataFrame(index=chunk.index)

        df["source"] = SOURCE_NAME
        df["amount"] = chunk["TransactionAmt"].values
        df["is_fraud"] = chunk["isFraud"].astype(bool).values
        df["transaction_type"] = chunk["ProductCD"].astype(str).values

        # TransactionDT est en secondes depuis une origine arbitraire
        df["transaction_date"] = [
            base_date + timedelta(seconds=int(s)) for s in chunk["TransactionDT"]
        ]

        df["sender_code"] = "ANONYMIZED"
        df["receiver_code"] = "ANONYMIZED"
        df["balance_before"] = None
        df["balance_after"] = None
        df["raw_data"] = None  # Les features détaillées restent dans le CSV

        df.to_sql(
            "raw_transactions", engine,
            if_exists="append", index=False, method="multi"
        )

        total += len(chunk)
        print(f"{total:,} lignes chargées...")

    print(f"Terminé ! {total:,} lignes au total.")


def verify():
    engine = create_engine(POSTGRES_URL)
    with engine.connect() as conn:
        result = conn.execute(text(
            "SELECT source, COUNT(*) as total, "
            "SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) as fraudes "
            "FROM raw_transactions WHERE source = :s GROUP BY source"
        ), {"s": SOURCE_NAME})
        row = result.fetchone()
        if row:
            print(f"Vérification : {row.total:,} transactions, "
                  f"{row.fraudes:,} fraudes ({row.fraudes/row.total*100:.2f}%)")


if __name__ == "__main__":
    load()
    verify()