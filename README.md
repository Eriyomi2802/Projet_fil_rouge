# Projet Fil Rouge — Détection d'anomalies financières
**Helene Cakposse — MSc Data Engineering ECE Paris 2026**

Système de détection de fraudes et d'anomalies sur données financières transactionnelles — application au contexte d'un cabinet de conseil IT.

---

## Structure du projet

```
projet_fil_rouge/
├── docker-compose.yml          # Orchestration des services
├── Dockerfile.python           # Environnement ETL et modèles IA
├── Dockerfile.api              # Environnement FastAPI
├── requirements.txt            # Dépendances Python
├── .env.example                # Variables d'environnement (à copier en .env)
├── .gitignore
├── README.md
│
├── scripts/
│   ├── init_db.sql             # Création des tables PostgreSQL (auto au démarrage)
│   ├── load_kaggle_creditcard.py  # Chargement dataset Credit Card Fraud
│   ├── etl_clean_transform.py  # Pipeline ETL : nettoyage + feature engineering
│   └── api/                    # Code FastAPI (Phase 3)
│
├── data/
│   └── raw/                    # Datasets bruts (non versionnés)
│       ├── creditcard.csv      # À télécharger sur Kaggle
│       └── ieee_fraud/         # À télécharger sur Kaggle
│
├── dags/                       # DAGs Airflow (Phase 2 - suite)
└── logs/                       # Logs de pipeline (non versionnés)
```

---

## Démarrage rapide

### 1. Prérequis
- Docker Desktop installé et démarré
- Python 3.11+ (optionnel, pour exécuter les scripts en local)
- Compte Kaggle pour télécharger les datasets

### 2. Configuration
```bash
# Copie le fichier de variables d'environnement
cp .env.example .env

# Modifie les mots de passe si nécessaire (optionnel en local)
```

### 3. Démarrage des services
```bash
# Lance tous les services en arrière-plan
docker-compose up -d

# Vérifie que tout est démarré
docker-compose ps

# Logs en temps réel
docker-compose logs -f
```

### 4. Téléchargement des datasets Kaggle
```bash
# Option A : via la CLI Kaggle (recommandé)
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/ --unzip
kaggle competitions download -c ieee-fraud-detection -p data/raw/ --unzip

# Option B : téléchargement manuel
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# → Télécharge creditcard.csv dans data/raw/
```

### 5. Chargement des données
```bash
# Exécute le script dans le container Python
docker-compose exec python python scripts/load_kaggle_creditcard.py

# Vérifie le chargement
docker-compose exec postgres psql -U filrouge -d financial_anomalies \
  -c "SELECT source, COUNT(*) FROM raw_transactions GROUP BY source;"
```

### 6. Pipeline ETL
```bash
docker-compose exec python python scripts/etl_clean_transform.py
```

---

## Accès aux services

| Service | URL | Identifiants |
|---|---|---|
| PostgreSQL | localhost:5432 | filrouge / filrouge_pwd |
| MongoDB | localhost:27017 | filrouge / filrouge_pwd |
| FastAPI (Phase 3) | http://localhost:8000/docs | — |

---

## Architecture des données

```
Sources
  ├── Kaggle Credit Card Fraud    ─┐
  ├── Kaggle IEEE-CIS Fraud        ├─→ raw_transactions
  └── Odoo (Symphonia) [Phase 2]  ─┘
                                        ↓ ETL
                                   clean_transactions
                                        ↓ Modèles IA
                                      predictions
```

---

## Planning des phases

| Phase | Statut | Description |
|---|---|---|
| Phase 1 — Conception | ✅ Terminée | CDC + Livrable Phase 1 |
| Phase 2 — Architecture | 🔄 En cours | ETL + modèles IA |
| Phase 3 — Déploiement | ⏳ À venir | API + Docker + CI/CD |
| Phase 4 — Pilotage | ⏳ À venir | Gouvernance + KPIs |

---

## Réglementation

Ce projet respecte les exigences du RGPD, de la LCEN, de MiFID II et de Bâle III.
Voir le Livrable Phase 1 pour le détail de la conformité réglementaire.
