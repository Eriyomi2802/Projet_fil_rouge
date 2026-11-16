"""
analyse_seuil_xgboost.py
========================
Objectif : montrer comment le seuil de décision de XGBoost pilote le compromis
entre rappel (fraudes détectées) et précision (fiabilité des alertes).

Par défaut, model.predict() classe une transaction en fraude si la probabilité
prédite est >= 0,5. Ce seuil est arbitraire : en détection de fraude, où une
fraude manquée coûte plus cher qu'une fausse alerte, on peut l'abaisser pour
augmenter le rappel, au prix de plus de fausses alertes.

Ce script reprend exactement les réglages de train_xgboost.py
(33 variables, mêmes hyperparamètres, même découpage 80/20 stratifié, random_state=42)
et affiche, pour plusieurs seuils : fraudes détectées, fraudes manquées,
fausses alertes, rappel, précision, F1 et F2.

Le F2-score donne deux fois plus de poids au rappel qu'à la précision :
c'est la métrique de synthèse adaptée quand on priorise le rappel.

NOTE MÉTHODOLOGIQUE :
Ce tableau est une ANALYSE du compromis, calculée sur le jeu de test.
Pour fixer un seuil en production, il faudrait le choisir sur un jeu de
validation distinct, puis le confirmer sur le jeu de test.

Usage, depuis la racine du projet, avec la base PostgreSQL démarrée :
    docker-compose exec python python scripts/analyse_seuil_xgboost.py

Sans base de données (variables reconstruites depuis le CSV) :
    docker-compose exec python python scripts/analyse_seuil_xgboost.py --csv

Résultats : affichés à l'écran et enregistrés dans logs/analyse_seuil_xgboost.json

Helene Cakposse — MSc Data Engineering ECE Paris 2026
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

COMMON = ["amount", "hour_of_day", "day_of_week", "is_weekend", "amount_zscore"]
CREDITCARD_CSV = "data/raw/creditcard.csv"
SORTIE_JSON = "logs/analyse_seuil_xgboost.json"
SEUILS = [0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01]

POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'filrouge')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)


# ============================================================
# Chargement des données (mêmes requêtes que train_xgboost.py)
# ============================================================
def charger_creditcard_db() -> pd.DataFrame:
    from sqlalchemy import create_engine
    engine = create_engine(POSTGRES_URL)
    query = """
        SELECT raw_id, amount, is_fraud, hour_of_day, day_of_week,
               is_weekend, amount_zscore
        FROM clean_transactions
        WHERE source = 'kaggle_creditcard' AND quality_flag = 'OK'
        ORDER BY raw_id
    """
    clean_df = pd.read_sql(query, engine)
    raw_df = pd.read_csv(CREDITCARD_CSV)
    raw_df["raw_id"] = raw_df.index + 1
    pca_cols = [c for c in raw_df.columns if c.startswith("V")]
    raw_df = raw_df[["raw_id"] + pca_cols]
    return clean_df.merge(raw_df, on="raw_id", how="inner")


def charger_creditcard_csv() -> pd.DataFrame:
    """Version approchée : variables reconstruites depuis Time et Amount du CSV."""
    df = pd.read_csv(CREDITCARD_CSV)
    t = df["Time"].values
    out = df[[c for c in df.columns if c.startswith("V")]].copy()
    out["amount"] = df["Amount"]
    out["hour_of_day"] = ((t // 3600) % 24).astype(int)
    out["day_of_week"] = ((t // 86400) % 7).astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["amount_zscore"] = (out["amount"] - out["amount"].mean()) / out["amount"].std()
    out["is_fraud"] = df["Class"].astype(int)
    return out


# ============================================================
# Entraînement (mêmes réglages que train_xgboost.py)
# ============================================================
def entrainer_et_predire(df: pd.DataFrame):
    pca = [c for c in df.columns if c.startswith("V")]
    cols = COMMON + pca
    X = df[cols].copy().fillna(0).values
    y = df["is_fraud"].astype(int).values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    sc = StandardScaler()
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)

    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=spw, eval_metric="aucpr", random_state=42, n_jobs=-1,
    )
    model.fit(X_tr_s, y_tr)
    return y_te, model.predict_proba(X_te_s)[:, 1]


# ============================================================
# Analyse des seuils
# ============================================================
def analyser(y_true: np.ndarray, proba: np.ndarray, seuil: float) -> dict:
    pred = (proba >= seuil).astype(int)
    vp = int(((pred == 1) & (y_true == 1)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return {
        "seuil": seuil,
        "fraudes_detectees": vp,
        "fraudes_manquees": fn,
        "fausses_alertes": fp,
        "rappel": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(fbeta_score(y_true, pred, beta=1, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, pred, beta=2, zero_division=0)), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", action="store_true",
                        help="Version approchée sans base de données")
    args = parser.parse_args()
    debut = time.time()

    df = charger_creditcard_csv() if args.csv else charger_creditcard_db()
    y_te, proba = entrainer_et_predire(df)
    n_fraudes = int(y_te.sum())
    print(f"Jeu de test : {len(y_te):,} transactions, {n_fraudes} fraudes\n")

    resultats = [analyser(y_te, proba, s) for s in SEUILS]

    print(f"{'Seuil':>6s} {'Détectées':>10s} {'Manquées':>9s} {'Fausses alertes':>16s} "
          f"{'Rappel':>7s} {'Précision':>10s} {'F1':>6s} {'F2':>6s}")
    print("-" * 79)
    for r in resultats:
        defaut = "  <- seuil par défaut" if r["seuil"] == 0.5 else ""
        print(f"{r['seuil']:6.2f} {r['fraudes_detectees']:>6d}/{n_fraudes:<3d} {r['fraudes_manquees']:9d} "
              f"{r['fausses_alertes']:16d} {r['rappel']:7.3f} {r['precision']:10.3f} "
              f"{r['f1']:6.3f} {r['f2']:6.3f}{defaut}")

    meilleur_f2 = max(resultats, key=lambda r: r["f2"])
    print(f"\nMeilleur F2 parmi les seuils testés : seuil = {meilleur_f2['seuil']} "
          f"(rappel {meilleur_f2['rappel']:.3f}, précision {meilleur_f2['precision']:.3f}, "
          f"{meilleur_f2['fausses_alertes']} fausses alertes)")
    print("Rappel : analyse sur le jeu de test. En production, le seuil se choisit "
          "sur un jeu de validation distinct.")

    os.makedirs(os.path.dirname(SORTIE_JSON), exist_ok=True)
    with open(SORTIE_JSON, "w", encoding="utf-8") as f:
        json.dump({"mode": "csv_approche" if args.csv else "base_de_donnees",
                   "n_test": len(y_te), "n_fraudes_test": n_fraudes,
                   "resultats": resultats, "meilleur_f2": meilleur_f2},
                  f, ensure_ascii=False, indent=2)
    print(f"\nRésultats enregistrés dans {SORTIE_JSON} ({time.time() - debut:.0f} s)")


if __name__ == "__main__":
    main()