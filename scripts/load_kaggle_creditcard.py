"""
load_kaggle_creditcard.py
=========================
Chargement du dataset Kaggle Credit Card Fraud Detection
dans la table raw_transactions de PostgreSQL.

Dataset : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Fichier  : creditcard.csv (à placer dans data/raw/)
Volume   : 284 807 transactions, 492 fraudes (0,17 %)

PROTECTION ANTI-DOUBLONS :
Le script vérifie si la source existe déjà en base avant de charger.
Pour forcer un rechargement : python scripts/load_kaggle_creditcard.py --force

Usage :
    python scripts/load_kaggle_creditcard.py
    python scripts/load_kaggle_creditcard.py --force

Hélène Cakposse - MSc Data Engineering ECE Paris 2026
"""

import os
import sys
import pandas as pd
from datetime import datetime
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

DATA_PATH = "data/raw/creditcard.csv"
CHUNK_SIZE = 50_000
SOURCE_NAME = "kaggle_creditcard"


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

    print("Démarrage du chargement...")
    engine = create_engine(POSTGRES_URL)

    # Protection anti-doublons
    existing = already_loaded(engine, SOURCE_NAME)
    if existing > 0:
        if not force:
            print(f"ATTENTION : {existing:,} lignes déjà présentes pour '{SOURCE_NAME}'.")
            print("Chargement annulé pour éviter les doublons.")
            print("Pour forcer un rechargement complet :")
            print("  python scripts/load_kaggle_creditcard.py --force")
            return
        else:
            print(f"Mode --force activé : suppression des {existing:,} lignes existantes...")
            delete_source(engine, SOURCE_NAME)

    base_date = datetime(2013, 9, 1)
    total = 0

    for chunk in pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE):
        df = pd.DataFrame(index=chunk.index)
        df["source"] = "kaggle_creditcard"
        df["amount"] = chunk["Amount"].values
        df["is_fraud"] = chunk["Class"].astype(bool).values
        df["transaction_type"] = "card_payment"
        df["transaction_date"] = pd.to_datetime(
            chunk["Time"].values, unit="s", origin=base_date
        )
        df["sender_code"] = "ANONYMIZED"
        df["receiver_code"] = "ANONYMIZED"
        df["balance_before"] = None
        df["balance_after"] = None
        df["raw_data"] = None

        df.to_sql("raw_transactions", engine,
                  if_exists="append", index=False, method="multi")

        total += len(chunk)
        print(f"{total:,} lignes chargées...")

    print(f"Terminé ! {total:,} lignes au total.")


if __name__ == "__main__":
    load()