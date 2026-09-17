# TODO — Projet Fil Rouge
# Helene Cakposse — MSc Data Engineering ECE Paris 2026
# Mise à jour : juin 2026
# ============================================================
# Ce fichier liste les tâches restantes par phase.
# Coche avec [x] quand c'est fait.
# ============================================================


## VALIDATIONS EN ATTENTE

- [ ] Validation du nouveau sujet par M. Derraz (email envoyé)
- [ ] Accès Odoo Symphonia (accord maître de stage obtenu, accès en cours)
- [ ] Signature autorisation utilisation données Symphonia


## PHASE 1 — Conception (BC01) ✅ TERMINÉE

- [x] Cahier des charges rédigé
- [x] Livrable Phase 1 rédigé (analyse des besoins + veille réglementaire)
- [x] Note de présentation pour le maître de stage
- [ ] Validation finale par M. Derraz


## PHASE 2 — Architecture (BC02) 🔄 EN COURS

### Environnement technique
- [x] Docker Compose configuré (PostgreSQL + MongoDB + Python)
- [x] Schéma PostgreSQL créé (4 tables + rôles RBAC)
- [x] Dataset Kaggle Credit Card Fraud téléchargé
- [x] Script de chargement load_kaggle_creditcard.py fonctionnel
- [x] Pipeline ETL etl_clean_transform.py fonctionnel
- [x] 284 807 transactions chargées en raw_transactions
- [x] 284 807 transactions transformées en clean_transactions

### Données Kaggle
- [x] Télécharger le dataset IEEE-CIS Fraud Detection
- [x] Créer le script load_kaggle_ieee.py
- [x] Charger les données IEEE-CIS en base (brut, puis les nettoyer)
  - `docker-compose exec python python scripts/load_kaggle_ieee.py`
  - 590 540 transactions attendues (source = 'kaggle_ieee')
- [x] Vérifier le chargement IEEE en base
  - `docker-compose exec postgres psql -U filrouge -d financial_anomalies -c "SELECT source, COUNT(*) FROM raw_transactions WHERE source='kaggle_ieee';"`
- [x] Transformer les données IEEE via ETL
  - `docker-compose exec python python scripts/etl_clean_transform.py`
- [x] Vérifier les données transformées
  - `docker-compose exec postgres psql -U filrouge -d financial_anomalies -c "SELECT source, COUNT(*), COUNT(*) FILTER(WHERE is_fraud) as fraudes FROM clean_transactions GROUP BY source;"`

### À faire — Modèles IA
- [x] Script train_isolation_forest.py (modèle non supervisé)
- [ ] Script train_xgboost.py (modèle supervisé)
- [ ] Comparaison des performances (F1-score, AUC-ROC)
- [ ] Stockage des prédictions dans la table predictions
- [ ] Rapport de feature importance (SHAP values pour XGBoost)

### À faire — Connecteur Odoo (quand accès disponibles)
- [ ] ⚠️  ANONYMISATION OBLIGATOIRE avant tout stockage
      → Créer script anonymize_odoo.py
      → Hash déterministe sur noms clients/fournisseurs/consultants
      → Suppression IBAN, emails, téléphones
      → Validation : aucune donnée nominative en base
- [ ] Script collect_odoo.py (connexion API XML-RPC)
- [ ] Extraction : factures (account.move)
- [ ] Extraction : paiements (account.payment)
- [ ] Extraction : projets (project.project)
- [ ] Extraction : notes de frais (hr.expense)
- [ ] Intégration dans le pipeline ETL existant

### À faire — Documentation Phase 2
- [ ] Schéma de données finalisé (dbdiagram.io ou draw.io)
- [ ] Documentation du pipeline ETL
- [ ] Rapport sur la qualité des données
- [ ] Livrable Phase 2 rédigé


## PHASE 3 — Déploiement (BC03) ⏳ À VENIR

- [ ] API FastAPI — endpoints de prédiction
- [ ] Dockerfile.api finalisé (dossier scripts/api/ à créer)
- [ ] Dashboard Streamlit — visualisation des anomalies
- [ ] Tests unitaires (pytest) sur les fonctions critiques
- [ ] Pipeline CI/CD GitHub Actions
- [ ] Documentation API (Swagger auto-généré)
- [ ] Livrable Phase 3 rédigé


## PHASE 4 — Pilotage (BC04) ⏳ À VENIR

- [ ] Plan de gouvernance
- [ ] Suivi budgétaire (coûts infrastructure, temps passé)
- [ ] KPIs du projet définis et mesurés
- [ ] Plan d'accompagnement utilisateurs
- [ ] Rapport de pilotage rédigé
- [ ] Présentation finale orale préparée
- [ ] Livrable Phase 4 rédigé


## NOTES TECHNIQUES

### Rappels importants
- Les colonnes V1-V28 du dataset Credit Card ne sont PAS en base PostgreSQL
  → Les lire directement depuis data/raw/creditcard.csv pour l'entraînement IA
- Le fichier .env ne doit JAMAIS être commité sur Git
- Toujours anonymiser les données Odoo AVANT insertion en base

### Commandes utiles
```bash
# === DÉMARRAGE & ARRÊT ===
# Démarrer tous les services
docker-compose up -d

# Vérifier l'état des services
docker-compose ps

# Voir les logs en temps réel
docker-compose logs -f python

# Arrêter les services
docker-compose down

# === CHARGEMENT DES DONNÉES ===
# Charger le dataset Credit Card Fraud (284 807 transactions)
docker-compose exec python python scripts/load_kaggle_creditcard.py

# Charger le dataset IEEE-CIS (590 540 transactions)
docker-compose exec python python scripts/load_kaggle_ieee.py

# Vérifier les données chargées en raw_transactions
docker-compose exec postgres psql -U filrouge -d financial_anomalies -c "SELECT source, COUNT(*), COUNT(*) FILTER(WHERE is_fraud) as fraudes FROM raw_transactions GROUP BY source;"

# === PIPELINE ETL ===
# Lancer le nettoyage et feature engineering
docker-compose exec python python scripts/etl_clean_transform.py

# Vérifier les données transformées en clean_transactions
docker-compose exec postgres psql -U filrouge -d financial_anomalies -c "SELECT source, COUNT(*), COUNT(*) FILTER(WHERE is_fraud) as fraudes FROM clean_transactions GROUP BY source;"

# === ACCÈS DIRECTES ===
# Accès PostgreSQL interactif
docker-compose exec postgres psql -U filrouge -d financial_anomalies

# Accès MongoDB (si nécessaire)
docker-compose exec mongodb mongo --username filrouge --password xxxxx

# Shell Python dans le container
docker-compose exec python python
```
