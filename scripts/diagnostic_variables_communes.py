"""
diagnostic_variables_communes.py
================================
Objectif : séparer, dans la chute d'AUC-ROC observée entre Credit Card et IEEE-CIS,
ce qui vient de la perte des variables V1 à V28 et ce qui vient du changement de jeu de données.

Le problème de départ : les modèles testés sur IEEE-CIS n'utilisent que 5 variables communes,
alors que les modèles évalués sur Credit Card en utilisent 33. La comparaison mélange donc deux effets.

Ce script calcule la colonne manquante : le modèle à 5 variables évalué sur Credit Card lui-même.
Il reprend exactement les réglages de train_isolation_forest.py et train_xgboost.py
(mêmes hyperparamètres, même découpage 80/20 stratifié, random_state=42).

ÉVALUATION (identique pour les deux modèles) :
  - cas Credit Card : entraînement sur 80 %, évaluation sur les 20 % restants (stratifié)
  - cas IEEE-CIS    : modèle à 5 variables entraîné sur tout Credit Card, évalué sur IEEE-CIS

MÉTRIQUES : AUC-ROC, PR-AUC (average precision), F1, précision, rappel.
La PR-AUC est la métrique de référence ici : avec 0,17 % de fraudes, l'AUC-ROC
est gonflée par la masse de transactions normales bien classées.
Repère : la PR-AUC d'un modèle aléatoire vaut le taux de fraude du jeu évalué.

Il rejoue aussi les cas des scripts d'entraînement, ce qui sert de contrôle :
  - XGBoost 33 variables sur Credit Card          : environ 0,968
  - Isolation Forest 33 variables sur Credit Card : environ 0,952
  - modèles à 5 variables sur IEEE-CIS            : environ 0,53

Usage, depuis la racine du projet, avec la base PostgreSQL démarrée :
    docker-compose exec python python scripts/diagnostic_variables_communes.py

Sans base de données (version approchée, variables reconstruites depuis le CSV, pas de test IEEE-CIS) :
    docker-compose exec python python scripts/diagnostic_variables_communes.py --csv

Résultats : affichés à l'écran et enregistrés dans logs/diagnostic_variables_communes.json
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

COMMON = ["amount", "hour_of_day", "day_of_week", "is_weekend", "amount_zscore"]
CREDITCARD_CSV = "data/raw/creditcard.csv"
SORTIE_JSON = "logs/diagnostic_variables_communes.json"

POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'filrouge')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)


# ============================================================
# Chargement des données (mêmes requêtes que les scripts d'entraînement)
# ============================================================
def charger_creditcard_db(engine) -> pd.DataFrame:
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


def charger_ieee_db(engine) -> pd.DataFrame:
    query = """
        SELECT raw_id, amount, is_fraud, hour_of_day, day_of_week,
               is_weekend, amount_zscore
        FROM clean_transactions
        WHERE source = 'kaggle_ieee' AND quality_flag = 'OK'
        ORDER BY raw_id
    """
    return pd.read_sql(query, engine)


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


def preparer(df: pd.DataFrame, cols: list) -> np.ndarray:
    return df[cols].copy().fillna(0).values


# ============================================================
# Métriques et modèles (mêmes réglages que les scripts d'entraînement)
# ============================================================
def metriques(y_true, pred, score) -> dict:
    return {
        "auc_roc": round(float(roc_auc_score(y_true, score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, score)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "rappel": round(float(recall_score(y_true, pred, zero_division=0)), 4),
    }


def nouveau_xgb(spw: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=spw, eval_metric="aucpr", random_state=42, n_jobs=-1,
    )


def xgb_test_interne(cc: pd.DataFrame, cols: list) -> dict:
    """Entraînement sur 80 % de Credit Card, évaluation sur les 20 % restants (stratifié)."""
    X = preparer(cc, cols)
    y = cc["is_fraud"].astype(int).values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler()
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    m = nouveau_xgb(spw)
    m.fit(X_tr_s, y_tr)
    return metriques(y_te, m.predict(X_te_s), m.predict_proba(X_te_s)[:, 1])


def xgb_commun_sur_ieee(cc: pd.DataFrame, ieee: pd.DataFrame) -> dict:
    """Comme train_xgboost.py : modèle à 5 variables entraîné sur tout Credit Card, testé sur IEEE-CIS."""
    X = preparer(cc, COMMON)
    y = cc["is_fraud"].astype(int).values
    sc = StandardScaler()
    X_s = sc.fit_transform(X)
    m = nouveau_xgb((y == 0).sum() / max((y == 1).sum(), 1))
    m.fit(X_s, y)
    X_i = sc.transform(preparer(ieee, COMMON))
    return metriques(ieee["is_fraud"].astype(int).values, m.predict(X_i), m.predict_proba(X_i)[:, 1])


def decouper_cc(cc: pd.DataFrame):
    """Même découpage 80/20 stratifié que les scripts d'entraînement."""
    return train_test_split(cc, test_size=0.2, random_state=42, stratify=cc["is_fraud"])


def if_ajuster(cc: pd.DataFrame, cols: list):
    sc = StandardScaler()
    X_s = sc.fit_transform(preparer(cc, cols))
    m = IsolationForest(n_estimators=200, contamination=0.0017, max_samples="auto",
                        random_state=42, n_jobs=-1)
    m.fit(X_s)
    return m, sc


def if_evaluer(m, sc, df: pd.DataFrame, cols: list) -> dict:
    X_s = sc.transform(preparer(df, cols))
    pred = (m.predict(X_s) == -1).astype(int)
    return metriques(df["is_fraud"].astype(int).values, pred, -m.decision_function(X_s))


# ============================================================
# Programme principal
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", action="store_true",
                        help="Version approchée sans base de données (pas de test IEEE-CIS)")
    args = parser.parse_args()
    debut = time.time()

    if args.csv:
        print("MODE APPROCHÉ : variables reconstruites depuis le CSV, pas de test IEEE-CIS.\n")
        cc, ieee = charger_creditcard_csv(), None
    else:
        from sqlalchemy import create_engine
        engine = create_engine(POSTGRES_URL)
        cc, ieee = charger_creditcard_db(engine), charger_ieee_db(engine)
    print(f"Credit Card : {len(cc):,} lignes, {int(cc['is_fraud'].sum())} fraudes "
          f"(taux = PR-AUC du hasard : {cc['is_fraud'].mean():.4f})")
    if ieee is not None:
        print(f"IEEE-CIS    : {len(ieee):,} lignes, {int(ieee['is_fraud'].sum())} fraudes "
              f"(taux = PR-AUC du hasard : {ieee['is_fraud'].mean():.4f})")
    print()

    pca = [c for c in cc.columns if c.startswith("V")]
    complet = COMMON + pca
    res = {}

    # ---------- XGBoost ----------
    res["XGBoost"] = {
        "33 variables, Credit Card": xgb_test_interne(cc, complet),
        "5 variables, Credit Card": xgb_test_interne(cc, COMMON),
    }
    if ieee is not None:
        res["XGBoost"]["5 variables, IEEE-CIS"] = xgb_commun_sur_ieee(cc, ieee)

    # ---------- Isolation Forest ----------
    # Cas Credit Card : entraînement sur 80 %, évaluation sur les 20 % restants
    cc_tr, cc_te = decouper_cc(cc)
    m33, sc33 = if_ajuster(cc_tr, complet)
    m5, sc5 = if_ajuster(cc_tr, COMMON)
    res["Isolation Forest"] = {
        "33 variables, Credit Card": if_evaluer(m33, sc33, cc_te, complet),
        "5 variables, Credit Card": if_evaluer(m5, sc5, cc_te, COMMON),
    }
    # Cas IEEE-CIS : comme train_isolation_forest.py, modèle à 5 variables entraîné sur tout Credit Card
    if ieee is not None:
        m5_full, sc5_full = if_ajuster(cc, COMMON)
        res["Isolation Forest"]["5 variables, IEEE-CIS"] = if_evaluer(m5_full, sc5_full, ieee, COMMON)

    # ---------- Affichage ----------
    print(f"{'Modèle':18s} {'Cas':28s} {'AUC-ROC':>8s} {'PR-AUC':>8s} {'F1':>7s} {'Précision':>10s} {'Rappel':>8s}")
    print("-" * 93)
    for modele, cas in res.items():
        for nom, m in cas.items():
            print(f"{modele:18s} {nom:28s} {m['auc_roc']:8.3f} {m['pr_auc']:8.3f} {m['f1']:7.3f} "
                  f"{m['precision']:10.3f} {m['rappel']:8.3f}")
        print()

    print("Décomposition de la baisse d'AUC-ROC :")
    for modele, cas in res.items():
        a33 = cas["33 variables, Credit Card"]["auc_roc"]
        a5 = cas["5 variables, Credit Card"]["auc_roc"]
        print(f"  {modele} : {a33:.3f} (33 variables) -> {a5:.3f} (5 variables, même jeu) "
              f": perte due aux variables retirées = {a33 - a5:.3f}")
        if "5 variables, IEEE-CIS" in cas:
            ai = cas["5 variables, IEEE-CIS"]["auc_roc"]
            total = a33 - ai
            print(f"           puis {a5:.3f} -> {ai:.3f} (autre jeu) : perte due au changement de jeu = {a5 - ai:.3f}")
            print(f"           baisse totale = {total:.3f} "
                  f"(variables {100 * (a33 - a5) / total:.0f} %, jeu {100 * (a5 - ai) / total:.0f} %)")

    os.makedirs(os.path.dirname(SORTIE_JSON), exist_ok=True)
    with open(SORTIE_JSON, "w", encoding="utf-8") as f:
        json.dump({"mode": "csv_approche" if args.csv else "base_de_donnees", "resultats": res},
                  f, ensure_ascii=False, indent=2)
    print(f"\nRésultats enregistrés dans {SORTIE_JSON} ({time.time() - debut:.0f} s)")


if __name__ == "__main__":
    main()