-- Index de performance pour les endpoints /overdue et /anomalies.
-- À appliquer sur une base déjà créée (init_db.sql ne s'exécute qu'à la
-- première création du volume) :
--   docker-compose exec postgres psql -U filrouge -d financial_anomalies -f /dev/stdin < ce_fichier
-- ou, depuis PowerShell, copier les trois instructions dans psql -c.
CREATE INDEX IF NOT EXISTS idx_clean_source ON clean_transactions(source);
CREATE INDEX IF NOT EXISTS idx_clean_overdue ON clean_transactions(days_overdue DESC) WHERE source = 'odoo' AND is_overdue;
CREATE INDEX IF NOT EXISTS idx_pred_anomalies ON predictions(confidence DESC) WHERE prediction;
ANALYZE clean_transactions;
ANALYZE predictions;
