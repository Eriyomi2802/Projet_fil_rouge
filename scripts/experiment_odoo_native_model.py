"""
experiment_odoo_native_model.py
=================================
EXPÉRIMENTATION — pas un script de production.

Teste directement l'hypothèse de la condition n°1 (voir slide "Avancement
du projet") : entraîner Isolation Forest sur l'historique Symphonia
lui-même plutôt que sur Kaggle Credit Card, pour voir concrètement ce
que ça donne avec le volume de données actuel.

Contrairement à isolation_forest_common_v1.joblib (entraîné sur Kaggle,
utilisé en production dans l'API), ce script entraîne un modèle
JETABLE, uniquement pour ce test : il n'est pas sauvegardé dans models/
et n'est pas utilisé par l'API ni le dashboard.

Deux réglages testés en parallèle, pour comparer :
    - contamination=0.0017 : identique au modèle de production
      (calé sur le taux de fraude connu de Kaggle Credit Card).
      Sur ~130 factures, ça revient à chercher 0 à 1 facture "anormale"
      dans tout le jeu de données — un réglage qui n'a pas vraiment de
      sens ici, gardé seulement pour comparer à armes égales avec le
      modèle de prod.
    - contamination=0.05 : réglage plus courant pour de la détection
      d'anomalies exploratoire (cherche environ 5% de points atypiques).
      Donne un résultat plus interprétable pour juger si le modèle
      repère quelque chose de cohérent ou s'il isole des factures au
      hasard.

Usage :
    python scripts/experiment_odoo_native_model.py

Helene Cakposse — MSc Data Engineering ECE Paris 2026
"""
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine

load_dotenv()

POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'filrouge')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)

COMMON_FEATURES = ["amount", "hour_of_day", "day_of_week", "is_weekend", "amount_zscore"]


def load_odoo_data() -> pd.DataFrame:
    """Charge les factures Odoo déjà nettoyées par le pipeline ETL existant."""
    engine = create_engine(POSTGRES_URL)
    query = f"""
        SELECT raw_id, {", ".join(COMMON_FEATURES)}, payment_state, due_date, days_overdue
        FROM clean_transactions
        WHERE source = 'odoo'
        ORDER BY raw_id
    """
    df = pd.read_sql(query, engine)
    df["is_weekend"] = df["is_weekend"].astype(int)
    return df


def run_experiment(df: pd.DataFrame, contamination: float, label: str):
    logger.info("=" * 60)
    logger.info(f"Expérience : contamination={contamination} ({label})")

    X = df[COMMON_FEATURES].copy()

    # Un scaler DÉDIÉ à cette expérience, recalibré sur les données Odoo
    # elles-mêmes — pas le scaler de production (celui-là a été calibré
    # sur Kaggle et n'aurait aucun sens ici).
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        contamination=contamination,
        n_estimators=100,
        random_state=42,
    )
    predictions = model.fit_predict(X_scaled)
    scores = -model.decision_function(X_scaled)

    df_result = df.copy()
    df_result["is_anomaly"] = predictions == -1
    df_result["anomaly_score"] = scores

    n_anomalies = df_result["is_anomaly"].sum()
    logger.info(f"Factures signalées comme anomalies : {n_anomalies}/{len(df_result)}")

    if n_anomalies > 0:
        logger.info("Détail des factures signalées :")
        cols = ["raw_id", "amount", "hour_of_day", "day_of_week", "is_weekend",
                "payment_state", "days_overdue", "anomaly_score"]
        flagged = df_result[df_result["is_anomaly"]].sort_values("anomaly_score", ascending=False)
        for _, row in flagged[cols].iterrows():
            logger.warning(
                f"  Facture #{row['raw_id']} — {row['amount']:.2f}€, "
                f"{row['hour_of_day']}h, jour {row['day_of_week']}, "
                f"statut={row['payment_state']}, retard={row['days_overdue']}j, "
                f"score={row['anomaly_score']:.4f}"
            )
    else:
        logger.info("Aucune facture signalée avec ce réglage.")

    return df_result


if __name__ == "__main__":
    logger.info("Chargement des factures Odoo depuis clean_transactions...")
    df = load_odoo_data()
    logger.info(f"{len(df)} factures chargées.")

    if len(df) < 10:
        logger.error("Pas assez de factures pour un test significatif (minimum 10).")
        raise SystemExit(1)

    # Réglage 1 : identique à la production (comparaison à armes égales)
    result_prod = run_experiment(df, contamination=0.0017, label="identique à la production")

    # Réglage 2 : plus exploratoire, pour un résultat interprétable
    result_explo = run_experiment(df, contamination=0.05, label="exploratoire, 5%")

    logger.info("=" * 60)
    logger.info("Expérience terminée.")
    logger.info(
        "Rappel : ce modèle est jetable, il n'est pas sauvegardé et ne remplace "
        "pas isolation_forest_common_v1.joblib utilisé en production."
    )