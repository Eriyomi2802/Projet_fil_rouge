# Projet fil rouge : détection d'anomalies financières

Hélène Cakposse, MSc Data Engineering, ECE Paris, 2026.

Système de détection de fraudes et d'anomalies sur données financières transactionnelles, appliqué au contexte d'un cabinet de conseil IT (factures clients en retard, anomalies de facturation). Il combine un pipeline ETL, deux modèles (Isolation Forest non supervisé, XGBoost supervisé), une API sécurisée et un tableau de bord.

## Livrables

| Document | Fichier |
|---|---|
| Cahier des charges | [docs/livrables/CDC_Fil_Rouge_Cakposse.pdf](docs/livrables/CDC_Fil_Rouge_Cakposse.pdf) |
| Phase 1 : Conception | [docs/livrables/Livrable_Phase1_Cakposse.pdf](docs/livrables/Livrable_Phase1_Cakposse.pdf) |
| Phase 2 : Architecture de gestion de données | [docs/livrables/Livrable_Phase2_Cakposse.pdf](docs/livrables/Livrable_Phase2_Cakposse.pdf) |
| Phase 3 : Déploiement | [docs/livrables/Livrable_Phase3_Cakposse.pdf](docs/livrables/Livrable_Phase3_Cakposse.pdf) |
| Phase 4 : Pilotage | [docs/livrables/Livrable_Phase4_Cakposse.pdf](docs/livrables/Livrable_Phase4_Cakposse.pdf) |

Documents de conformité RGPD (novembre 2026) :

| Document | Fichier |
|---|---|
| Registre des traitements (article 30) | [docs/rgpd/Registre_traitements_Art30.pdf](docs/rgpd/Registre_traitements_Art30.pdf) |
| Analyse d'impact simplifiée (AIPD) | [docs/rgpd/AIPD_simplifiee.pdf](docs/rgpd/AIPD_simplifiee.pdf) |

## Architecture

```
Sources
  ├── Kaggle Credit Card Fraud    ─┐
  ├── Kaggle IEEE-CIS Fraud        ├─> raw_transactions (PostgreSQL + TimescaleDB)
  └── Odoo (Symphonia)            ─┘            │ ETL (pandas)
                                                v
                                        clean_transactions
                                                │ modèles (Isolation Forest, XGBoost)
                                                v
                                           predictions ──> API FastAPI ──> Dashboard Streamlit
MongoDB : journaux de pipeline, métadonnées des modèles, synchronisations Odoo, journal des requêtes API
```

Services Docker Compose : `postgres`, `mongodb`, `python` (ETL et entraînement), `odoo_scheduler` (synchronisation quotidienne d'Odoo à 02h00, avec rattrapage au démarrage), `api` (FastAPI), `dashboard` (Streamlit, consomme uniquement l'API).

## Structure du dépôt

```
├── docker-compose.yml        Orchestration des services
├── Dockerfile.python         Image ETL, modèles, scheduler, dashboard
├── Dockerfile.api            Image FastAPI
├── requirements.txt
├── .env.example              Variables d'environnement (à copier en .env)
├── .github/workflows/ci.yml  Intégration continue (tests et build des images)
├── docs/
│   ├── livrables/            CDC et livrables des phases 1 à 4 (PDF)
│   ├── rgpd/                 Registre des traitements et AIPD
│   └── benchmark_api.json    Mesure des temps de réponse du 16 novembre 2026
├── models/                   Modèles entraînés et scalers (.joblib)
├── scripts/
│   ├── init_db.sql                  Schéma PostgreSQL (créé au démarrage)
│   ├── migrations/                  Évolutions du schéma (index de performance)
│   ├── load_kaggle_creditcard.py    Chargement du jeu Credit Card Fraud
│   ├── load_kaggle_ieee.py          Chargement du jeu IEEE-CIS
│   ├── collect_odoo.py              Collecte des factures Odoo (pseudonymisation)
│   ├── etl_clean_transform.py       Nettoyage et feature engineering
│   ├── train_isolation_forest.py    Entraînement Isolation Forest
│   ├── train_xgboost.py             Entraînement XGBoost
│   ├── score_odoo.py                Scoring des factures Odoo
│   ├── scheduler.py                 Synchronisation quotidienne et rattrapage
│   ├── benchmark_api.py             Mesure des temps de réponse de l'API
│   ├── api/main.py                  API FastAPI
│   └── dashboard.py                 Tableau de bord Streamlit
└── tests/                    Tests pytest (71 tests)
```

## Démarrage rapide

Prérequis : Docker Desktop, et un compte Kaggle pour les jeux de données.

```bash
# 1. Configuration
cp .env.example .env          # puis adapter les mots de passe, SECRET_KEY et PSEUDO_SALT

# 2. Démarrage
docker compose up -d
docker compose ps

# 3. Jeux de données Kaggle (non versionnés, dans data/raw/)
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/ --unzip
kaggle competitions download -c ieee-fraud-detection -p data/raw/ --unzip

# 4. Chargement et ETL
docker compose exec python python scripts/load_kaggle_creditcard.py
docker compose exec python python scripts/load_kaggle_ieee.py
docker compose exec python python scripts/etl_clean_transform.py
```

Les modèles entraînés sont fournis dans `models/` : l'API fonctionne sans réentraînement. Pour réentraîner : `docker compose exec python python scripts/train_isolation_forest.py` puis `train_xgboost.py`.

La connexion à Odoo est facultative : sans les variables `ODOO_*`, le projet fonctionne avec les jeux Kaggle.

## Accès aux services

| Service | URL |
|---|---|
| API (documentation Swagger) | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| PostgreSQL | localhost:5432 |
| MongoDB | localhost:27017 |

Les valeurs par défaut du `docker-compose.yml` sont destinées au développement local. Elles doivent être remplacées via le fichier `.env` pour tout autre usage.

## Tests

71 tests : 62 sans base de données et 9 d'intégration (PostgreSQL requis).

```bash
# Tests sans base de données (exécutés par la CI)
docker compose exec api python -m pytest -m "not integration" -q

# Tous les tests, avec les services démarrés et les données chargées
docker compose exec api python -m pytest -q
```

Les tests d'intégration ne sont pas exécutés par la CI (GitHub Actions) : ils se lancent en local.

## Performance

```bash
python scripts/benchmark_api.py     # API démarrée ; résultats dans logs/benchmark_api.json
```

Le script mesure les temps de réponse (médiane, 95e centile, maximum) de chaque endpoint et les compare au seuil de 500 ms du cahier des charges. La mesure du 16 novembre 2026 est conservée dans `docs/benchmark_api.json` : les consultations répondent en environ 25 ms et la prédiction à deux modèles en 144 ms (95e centile). Deux index et un moteur de connexion réutilisé ont réduit `/overdue` de 703 ms à 25 ms (voir la Phase 3, section 3.3).

## Sécurité et conformité

- Authentification de l'API par jeton JWT (compte de service unique, durée de validité configurable).
- Moindre privilège en base : l'API se connecte avec le rôle en lecture seule `api_reader`. Les rôles `etl_writer` et `api_reader` sont définis dans `scripts/init_db.sql` ; l'ETL et la collecte utilisent encore l'utilisateur principal (voir Limites).
- CORS restreint à l'adresse du dashboard ; en `API_ENV=production`, l'API refuse de démarrer avec les secrets par défaut.
- Chaque requête à l'API est journalisée dans MongoDB (`api_requests` : route, code retour, durée, utilisateur), sans son contenu, puis supprimée automatiquement après 365 jours.
- Données nominatives Odoo pseudonymisées en mémoire avant tout stockage (HMAC-SHA256 avec clé secrète `PSEUDO_SALT`).
- Secrets hors du dépôt (`.env` ignoré par Git).
- Dépendances mises à jour le 16 novembre 2026 pour corriger les alertes Dependabot (python-jose, python-multipart, pymongo, requests, python-dotenv, tqdm, pytest). Les alertes restantes (Streamlit sous Windows, scikit-learn) ne s'appliquent pas à ce projet et ont été fermées avec justification ; la montée de version de scikit-learn et de Streamlit est reportée pour ne pas invalider les modèles entraînés.
- Cadre réglementaire étudié : RGPD, LCEN, MiFID II, Bâle III (voir livrable Phase 1). Registre des traitements et AIPD dans `docs/rgpd/`.

## Limites et perspectives

Les écarts entre la conception et la réalisation sont détaillés dans le [Livrable Phase 4, section 8.1](docs/livrables/Livrable_Phase4_Cakposse.pdf). En résumé :

- orchestration par un scheduler Python plutôt que par Airflow ;
- Autoencoder non entraîné ; pondération des classes (`scale_pos_weight`) à la place de SMOTE, et jeu de test séparé à la place d'une validation croisée ;
- API en compte de service unique ;
- communications en HTTP dans le réseau Docker local : un proxy TLS serait ajouté pour un déploiement réel ;
- schéma géré par `init_db.sql` et `scripts/migrations/` plutôt que par Alembic ; pas d'archivage Parquet ;
- rôle `etl_writer` défini, mais l'ETL et la collecte utilisent encore l'utilisateur principal, car l'ETL supprime des lignes au rechargement ;
- tests d'intégration hors CI.

Perspectives : règles métier supplémentaires (seuil de montant, destinataire jamais rencontré) avec notifications, précision moyenne (aire sous la courbe précision-rappel) pour l'évaluation des modèles, et mise à jour de scikit-learn et de Streamlit après ré-entraînement.
