"""
collect_odoo.py
================
Collecte et pseudonymisation des données Odoo de Symphonia.

Sources collectées :
    - account.move (factures, avec statut de paiement)
    - project.project (projets)

PSEUDONYMISATION OBLIGATOIRE (RGPD) :
    Toutes les données nominatives sont pseudonymisées EN MÉMOIRE,
    avant tout stockage en base. Aucune donnée brute sensible
    ne touche PostgreSQL.

    Méthode : HMAC-SHA256 déterministe avec clé secrète (PSEUDO_SALT), tronqué à 10 caractères.
    Le même nom donnera toujours le même code, ce qui permet
    de détecter des patterns (ex. un même client dans plusieurs
    factures) sans jamais exposer son identité.

    Données pseudonymisées :
        - Nom du client/partenaire → CLIENT_XXXXXXXX
        - Nom du projet            → PROJET_XXXXXXXX

    Données supprimées :
        - Emails, téléphones, adresses (non collectés)
        - IBAN / coordonnées bancaires (non collectés)

Colonne raw_data (JSON) :
    Stocke les métadonnées Odoo spécifiques non présentes
    dans le schéma commun, exploitées par l'ETL :
        - payment_state : statut de paiement (paid, not_paid, partial, in_payment)
        - due_date      : date d'échéance de la facture
        - invoice_ref   : référence interne de la facture (non sensible)

Usage :
    python scripts/collect_odoo.py
    python scripts/collect_odoo.py --force   (purge et recharge)

Hélène Cakposse — MSc Data Engineering ECE Paris 2026
"""

import os
import sys
import json
import hmac
import hashlib
import xmlrpc.client
import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# ============================================================
# Configuration
# ============================================================
ODOO_URL      = os.getenv("ODOO_URL", "")
ODOO_EMAIL    = os.getenv("ODOO_EMAIL", "")
ODOO_PASSWORD = os.getenv("ODOO_PASSWORD", "")
ODOO_DB       = os.getenv("ODOO_DB", "")

POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'filrouge')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)

SOURCE_NAME = "odoo"

logger.add("logs/collect_odoo.log", rotation="10 MB", retention="30 days")


# ============================================================
# Connexion Odoo via XML-RPC
# ============================================================
def connect_odoo():
    """Établit la connexion XML-RPC avec l'instance Odoo."""
    logger.info(f"Connexion à Odoo : {ODOO_URL}")

    common = xmlrpc.client.ServerProxy(f"{ODOO_URL}/xmlrpc/2/common")

    if not ODOO_DB:
        try:
            db_list = xmlrpc.client.ServerProxy(f"{ODOO_URL}/xmlrpc/2/db").list()
            if db_list:
                db_name = db_list[0]
                logger.info(f"Base Odoo détectée automatiquement : {db_name}")
            else:
                logger.error("Impossible de détecter la base Odoo. Ajoute ODOO_DB dans ton .env")
                sys.exit(1)
        except Exception as e:
            logger.error(f"Erreur lors de la détection de la base : {e}")
            logger.info("Astuce : ajoute ODOO_DB=nom_de_ta_base dans ton fichier .env")
            sys.exit(1)
    else:
        db_name = ODOO_DB

    uid = common.authenticate(db_name, ODOO_EMAIL, ODOO_PASSWORD, {})
    if not uid:
        logger.error("Authentification Odoo échouée. Vérifie ODOO_EMAIL et ODOO_PASSWORD dans .env")
        sys.exit(1)

    logger.success(f"Connecté à Odoo (uid={uid}, base={db_name})")

    models = xmlrpc.client.ServerProxy(f"{ODOO_URL}/xmlrpc/2/object")
    return models, db_name, uid


# ============================================================
# Pseudonymisation
# ============================================================
def pseudonymize(value: str, prefix: str, key: bytes = None) -> str:
    """
    Pseudonymisation déterministe par HMAC-SHA256 avec une clé secrète.

    Le même nom donne toujours le même code (on peut donc détecter des
    patterns par client) mais, sans la clé PSEUDO_SALT, il est impossible
    de retrouver un nom en testant une liste de candidats, ce qui était
    possible avec un simple hash MD5 sans clé.

    Il s'agit de pseudonymisation au sens du RGPD (la table de
    correspondance reste réalisable par qui détient la clé), pas
    d'anonymisation.
    """
    if not value or str(value).strip() in ("", "False", "None"):
        return f"{prefix}_INCONNU"
    key = key if key is not None else _pseudo_key()
    digest = hmac.new(key, str(value).strip().lower().encode(), hashlib.sha256).hexdigest()
    return f"{prefix}_{digest[:10].upper()}"


def _pseudo_key() -> bytes:
    salt = os.getenv("PSEUDO_SALT", "")
    if not salt:
        raise RuntimeError(
            "PSEUDO_SALT manquant dans .env : cette clé secrète est obligatoire "
            "pour pseudonymiser les données Odoo (ex. `openssl rand -hex 32`)."
        )
    return salt.encode()


# ============================================================
# Protection anti-doublons
# ============================================================
def already_loaded(engine, source: str) -> int:
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT COUNT(*) as n FROM raw_transactions WHERE source = :s"),
            {"s": source}
        )
        return result.fetchone().n


def delete_source(engine, source: str):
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
    logger.info(f"Anciennes données '{source}' supprimées.")


# ============================================================
# Collecte des factures (account.move)
# ============================================================
def collect_invoices(models, db_name: str, uid: int) -> pd.DataFrame:
    """
    Collecte les factures depuis Odoo et les pseudonymise immédiatement.

    Champs collectés :
        - name             : référence interne de la facture (non sensible)
        - invoice_date     : date de facturation
        - amount_total     : montant TTC
        - payment_state    : statut de paiement → stocké dans raw_data
        - partner_id       : nom du client → PSEUDONYMISÉ
        - move_type        : type (out_invoice=vente, in_invoice=achat)
        - invoice_date_due : date d'échéance → stockée dans raw_data
        - state            : état de la facture (posted = confirmée)
    """
    logger.info("Collecte des factures (account.move)...")

    fields = ["name", "invoice_date", "amount_total", "payment_state",
              "partner_id", "move_type", "invoice_date_due", "state"]

    records = models.execute_kw(
        db_name, uid, ODOO_PASSWORD,
        "account.move", "search_read",
        [[["move_type", "in", ["out_invoice", "in_invoice"]], ["state", "=", "posted"]]],
        {"fields": fields}
    )

    if not records:
        logger.warning("Aucune facture trouvée dans Odoo.")
        return pd.DataFrame()

    logger.info(f"{len(records)} factures récupérées depuis Odoo")

    rows = []
    for r in records:
        # Pseudonymisation du client
        partner_name = r["partner_id"][1] if r["partner_id"] else ""
        sender_code = pseudonymize(partner_name, "CLIENT")

        # Type de transaction
        move_type = r.get("move_type", "")
        transaction_type = "facture_vente" if move_type == "out_invoice" else "facture_achat"

        # Dates
        invoice_date = r.get("invoice_date") or None
        due_date = r.get("invoice_date_due") or None
        payment_state = r.get("payment_state", "")
        invoice_ref = r.get("name", "")

        # Métadonnées Odoo stockées en JSON dans raw_data
        raw_data = json.dumps({
            "payment_state": payment_state,
            "due_date": due_date,
            "invoice_ref": invoice_ref,
        })

        rows.append({
            "source": SOURCE_NAME,
            "amount": r.get("amount_total", 0.0),
            "is_fraud": False,
            "transaction_type": transaction_type,
            "transaction_date": invoice_date,
            "sender_code": sender_code,
            "receiver_code": "SYMPHONIA",
            "balance_before": None,
            "balance_after": None,
            "raw_data": raw_data,
        })

    df = pd.DataFrame(rows)
    logger.success(f"{len(df)} factures pseudonymisées et prêtes pour l'insertion")
    return df


# ============================================================
# Collecte des projets (project.project)
# ============================================================
def collect_projects(models, db_name: str, uid: int) -> pd.DataFrame:
    """
    Collecte les projets depuis Odoo.
    Utilisés pour enrichir le contexte métier des factures.
    Non insérés dans raw_transactions — affichés dans les logs.
    """
    logger.info("Collecte des projets (project.project)...")

    fields = ["name", "partner_id", "date_start", "date", "description"]

    records = models.execute_kw(
        db_name, uid, ODOO_PASSWORD,
        "project.project", "search_read",
        [[]],
        {"fields": fields}
    )

    if not records:
        logger.warning("Aucun projet trouvé dans Odoo.")
        return pd.DataFrame()

    logger.info(f"{len(records)} projets récupérés depuis Odoo")

    rows = []
    for r in records:
        partner_name = r["partner_id"][1] if r.get("partner_id") else ""
        rows.append({
            "projet_code": pseudonymize(r.get("name", ""), "PROJET"),
            "client_code": pseudonymize(partner_name, "CLIENT"),
            "date_debut": r.get("date_start") or None,
            "date_fin": r.get("date") or None,
        })

    df = pd.DataFrame(rows)
    logger.success(f"{len(df)} projets pseudonymisés")
    return df


# ============================================================
# Insertion dans PostgreSQL
# ============================================================
def insert_invoices(engine, df: pd.DataFrame):
    """
    Insère les factures dans raw_transactions.
    raw_data (JSON) contient payment_state, due_date et invoice_ref
    pour exploitation ultérieure par le pipeline ETL.
    """
    logger.info("Insertion des factures dans raw_transactions...")

    cols = ["source", "amount", "is_fraud", "transaction_type",
            "transaction_date", "sender_code", "receiver_code",
            "balance_before", "balance_after", "raw_data"]

    df[cols].to_sql(
        "raw_transactions", engine,
        if_exists="append", index=False, method="multi"
    )
    logger.success(f"{len(df)} factures insérées dans raw_transactions")


# ============================================================
# Pipeline principal
# ============================================================
def main():
    force = "--force" in sys.argv

    logger.info("=" * 60)
    logger.info("Collecte Odoo — Symphonia")
    logger.info("=" * 60)

    if not ODOO_EMAIL or not ODOO_PASSWORD:
        logger.error("ODOO_EMAIL et ODOO_PASSWORD doivent être définis dans le fichier .env")
        sys.exit(1)

    engine = create_engine(POSTGRES_URL)

    # Protection anti-doublons
    existing = already_loaded(engine, SOURCE_NAME)
    if existing > 0:
        if not force:
            logger.warning(f"{existing} lignes déjà présentes pour '{SOURCE_NAME}'.")
            logger.warning("Collecte annulée pour éviter les doublons.")
            logger.warning("Pour forcer : python scripts/collect_odoo.py --force")
            return
        else:
            logger.info(f"Mode --force : suppression des {existing} lignes existantes...")
            delete_source(engine, SOURCE_NAME)

    # Connexion Odoo
    models, db_name, uid = connect_odoo()

    # Collecte
    invoices_df = collect_invoices(models, db_name, uid)
    projects_df = collect_projects(models, db_name, uid)

    # Insertion des factures
    if not invoices_df.empty:
        insert_invoices(engine, invoices_df)
    else:
        logger.warning("Aucune facture à insérer.")

    # Résumé projets
    if not projects_df.empty:
        logger.info("Projets collectés (non insérés dans raw_transactions) :")
        logger.info(f"  {len(projects_df)} projets pseudonymisés")
        logger.info(f"  Codes projets : {projects_df['projet_code'].tolist()}")

    # Vérification finale
    with engine.connect() as conn:
        result = conn.execute(text(
            "SELECT COUNT(*) as n FROM raw_transactions WHERE source = :s"
        ), {"s": SOURCE_NAME})
        total = result.fetchone().n

    logger.info("=" * 60)
    logger.success(f"Collecte Odoo terminée : {total} factures en base")
    logger.info("Prochaine étape : lancer l'ETL sur la source odoo")
    logger.info("  python scripts/etl_clean_transform.py --source odoo")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()