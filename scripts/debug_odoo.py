"""
debug_odoo.py — Script de diagnostic temporaire
Vérifie que raw_data est bien lu depuis raw_transactions
et que le parsing JSON fonctionne correctement.
"""
import json
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os

load_dotenv()

POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'filrouge')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)

engine = create_engine(POSTGRES_URL)

# Simule exactement ce que fait l'ETL
query = """
    SELECT id, source, transaction_date, amount, transaction_type,
           sender_code, receiver_code, balance_before, balance_after,
           is_fraud, raw_data
    FROM raw_transactions
    WHERE source = 'odoo'
    ORDER BY id
    LIMIT 5
"""

df = pd.read_sql(query, engine)

print("=== Colonnes du chunk ===")
print(df.columns.tolist())
print()

print("=== Type de raw_data ===")
print(df["raw_data"].dtype)
print()

print("=== Valeurs brutes raw_data ===")
for i, val in enumerate(df["raw_data"]):
    print(f"  Ligne {i}: {repr(val)}")
print()

print("=== Parsing JSON ===")
for i, val in enumerate(df["raw_data"]):
    try:
        data = json.loads(val) if val and val not in ("None", "null") else {}
        print(f"  Ligne {i}: payment_state={data.get('payment_state')} | due_date={data.get('due_date')}")
    except Exception as e:
        print(f"  Ligne {i}: ERREUR — {e} | valeur={repr(val)}")