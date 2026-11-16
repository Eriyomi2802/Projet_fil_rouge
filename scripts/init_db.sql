-- ============================================================
-- Initialisation de la base de données
-- Projet Fil Rouge — Détection d'anomalies financières
-- Hélène Cakposse — MSc Data Engineering ECE Paris 2026
-- ============================================================
-- Ce script est exécuté automatiquement au premier démarrage
-- du container PostgreSQL.
-- ============================================================

-- Extension TimescaleDB pour les séries temporelles
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- ============================================================
-- RÔLES (principe du moindre privilège — Bâle III / DSP2)
-- ============================================================

-- Rôle lecture seule pour l'API FastAPI
DO $$ BEGIN
    CREATE ROLE api_reader WITH LOGIN PASSWORD 'api_reader_pwd';
EXCEPTION WHEN duplicate_object THEN RAISE NOTICE 'Rôle api_reader déjà existant.';
END $$;

-- Rôle écriture pour le pipeline ETL (scheduler Python)
DO $$ BEGIN
    CREATE ROLE etl_writer WITH LOGIN PASSWORD 'etl_writer_pwd';
EXCEPTION WHEN duplicate_object THEN RAISE NOTICE 'Rôle etl_writer déjà existant.';
END $$;

-- ============================================================
-- TABLE 1 : raw_transactions
-- Données brutes importées — jamais modifiées (source de vérité)
-- Correspond à l'exigence MiFID II de traçabilité
-- ============================================================
CREATE TABLE IF NOT EXISTS raw_transactions (
    id                  SERIAL PRIMARY KEY,
    source              VARCHAR(30) NOT NULL,
                        -- 'kaggle_creditcard', 'kaggle_ieee', 'odoo'
    transaction_date    TIMESTAMP,
    amount              DECIMAL(15, 2),
    transaction_type    VARCHAR(50),
    sender_code         VARCHAR(100),   -- Pseudonymisé pour données Odoo
    receiver_code       VARCHAR(100),   -- Pseudonymisé pour données Odoo
    balance_before      DECIMAL(15, 2),
    balance_after       DECIMAL(15, 2),
    is_fraud            BOOLEAN,        -- NULL pour données Odoo sans label
    raw_data            JSONB,          -- Colonnes supplémentaires selon la source
    loaded_at           TIMESTAMP DEFAULT NOW()
);

-- Index pour accélérer les requêtes fréquentes
CREATE INDEX IF NOT EXISTS idx_raw_source ON raw_transactions(source);
CREATE INDEX IF NOT EXISTS idx_raw_date ON raw_transactions(transaction_date);
CREATE INDEX IF NOT EXISTS idx_raw_fraud ON raw_transactions(is_fraud);

-- Droits
GRANT INSERT, UPDATE ON raw_transactions TO etl_writer;
GRANT USAGE, SELECT ON SEQUENCE raw_transactions_id_seq TO etl_writer;
GRANT SELECT ON raw_transactions TO api_reader;

-- ============================================================
-- TABLE 2 : clean_transactions
-- Données après ETL — features calculées pour les modèles IA
-- Référence vers raw_transactions pour la traçabilité MiFID II
-- ============================================================
CREATE TABLE IF NOT EXISTS clean_transactions (
    id                  SERIAL PRIMARY KEY,
    raw_id              INTEGER REFERENCES raw_transactions(id),
    source              VARCHAR(30) NOT NULL,
    transaction_date    TIMESTAMP,

    -- Features temporelles
    hour_of_day         INTEGER,        -- 0-23
    day_of_week         INTEGER,        -- 0=lundi, 6=dimanche
    is_weekend          BOOLEAN,

    -- Features financières
    amount              DECIMAL(15, 2),
    amount_zscore       DECIMAL(8, 4),  -- Score Z du montant par type
    balance_diff        DECIMAL(15, 2), -- Écart solde attendu vs réel
    transaction_type    VARCHAR(50),

    -- Label
    is_fraud            BOOLEAN,        -- NULL si non labellisé (données Odoo)

    -- Qualité
    quality_flag        VARCHAR(20) DEFAULT 'OK',
                        -- 'OK', 'ANOMALY', 'REJECTED'
    quality_details     TEXT,           -- Détail si problème détecté

    -- Features spécifiques Odoo
    payment_state       VARCHAR(30) DEFAULT 'unknown',
    due_date            DATE,
    days_overdue        INTEGER,
    is_overdue          BOOLEAN,

    processed_at        TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_clean_raw_id ON clean_transactions(raw_id);
CREATE INDEX IF NOT EXISTS idx_clean_date ON clean_transactions(transaction_date);
CREATE INDEX IF NOT EXISTS idx_clean_fraud ON clean_transactions(is_fraud);
CREATE INDEX IF NOT EXISTS idx_clean_quality ON clean_transactions(quality_flag);
-- Index de performance (voir scripts/migrations/001_index_performance.sql)
CREATE INDEX IF NOT EXISTS idx_clean_source ON clean_transactions(source);
CREATE INDEX IF NOT EXISTS idx_clean_overdue ON clean_transactions(days_overdue DESC) WHERE source = 'odoo' AND is_overdue;

GRANT INSERT, UPDATE ON clean_transactions TO etl_writer;
GRANT USAGE, SELECT ON SEQUENCE clean_transactions_id_seq TO etl_writer;
GRANT SELECT ON clean_transactions TO api_reader;

-- ============================================================
-- TABLE 3 : predictions
-- Résultats des modèles IA
-- Liées à clean_transactions — traçabilité complète
-- ============================================================
CREATE TABLE IF NOT EXISTS predictions (
    id                  SERIAL PRIMARY KEY,
    transaction_id      INTEGER REFERENCES clean_transactions(id),
    model_name          VARCHAR(50) NOT NULL,
                        -- 'isolation_forest', 'xgboost', 'autoencoder'
    model_version       VARCHAR(20) NOT NULL,
    prediction          BOOLEAN NOT NULL,   -- TRUE = anomalie détectée
    confidence          DECIMAL(5, 4),      -- Score entre 0 et 1
    predicted_at        TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pred_transaction ON predictions(transaction_id);
CREATE INDEX IF NOT EXISTS idx_pred_model ON predictions(model_name);
CREATE INDEX IF NOT EXISTS idx_pred_result ON predictions(prediction);
CREATE INDEX IF NOT EXISTS idx_pred_anomalies ON predictions(confidence DESC) WHERE prediction;

GRANT INSERT ON predictions TO etl_writer;
GRANT USAGE, SELECT ON SEQUENCE predictions_id_seq TO etl_writer;
GRANT SELECT ON predictions TO api_reader;

-- ============================================================
-- TABLE 4 : data_quality_log
-- Résultats des contrôles qualité du pipeline ETL
-- ============================================================
CREATE TABLE IF NOT EXISTS data_quality_log (
    id                  SERIAL PRIMARY KEY,
    raw_id              INTEGER REFERENCES raw_transactions(id),
    check_name          VARCHAR(100) NOT NULL,
    result              VARCHAR(10) NOT NULL,    -- 'PASS' ou 'FAIL'
    details             TEXT,
    checked_at          TIMESTAMP DEFAULT NOW()
);

GRANT INSERT ON data_quality_log TO etl_writer;
GRANT USAGE, SELECT ON SEQUENCE data_quality_log_id_seq TO etl_writer;
GRANT SELECT ON data_quality_log TO api_reader;

-- ============================================================
-- Confirmation
-- ============================================================
DO $$
BEGIN
    RAISE NOTICE '✓ Base de données initialisée avec succès';
    RAISE NOTICE '  Tables créées : raw_transactions, clean_transactions, predictions, data_quality_log';
    RAISE NOTICE '  Rôles créés : api_reader, etl_writer';
END $$;
