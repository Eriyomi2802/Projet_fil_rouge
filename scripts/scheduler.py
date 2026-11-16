"""
scheduler.py
=============
Automatise la synchronisation quotidienne des données Odoo Symphonia :
recollecte les factures depuis Odoo, puis relance le pipeline ETL sur
la seule source "odoo" — dans cet ordre, et uniquement dans cet ordre,
pour ne jamais retraiter des données périmées (voir l'incident du
20/08/2026 : une facture "reversed" comptée comme en retard parce que
l'ETL avait été relancé sans recollecter au préalable).

Ce script ne réimplémente rien : il appelle collect_odoo.py puis
etl_clean_transform.py exactement comme tu le ferais à la main, mais
selon un horaire fixe au lieu d'un lancement manuel.

Fréquence par défaut : tous les jours à 02h00 (heure creuse, avant
l'arrivée de l'équipe). Modifiable via la variable d'environnement
ODOO_SYNC_TIME dans .env (format "HH:MM").

Usage :
    python scripts/scheduler.py
    (lancé automatiquement par le service "odoo_scheduler" du
    docker-compose, pas besoin de l'exécuter à la main)

Rattrapage : au démarrage, si la dernière synchronisation réussie date de plus de
ODOO_CATCHUP_HOURS (24 h par défaut), une synchronisation est lancée tout de suite.

Pour forcer une synchronisation immédiate sans attendre l'horaire,
mettre ODOO_SYNC_ON_STARTUP=true dans .env.

Hélène Cakposse — MSc Data Engineering ECE Paris 2026
"""
import os
import sys
import subprocess
from datetime import datetime

import schedule
import time
from loguru import logger
from dotenv import load_dotenv
from pymongo import MongoClient
from sqlalchemy import create_engine, text

load_dotenv()

SYNC_TIME = os.getenv("ODOO_SYNC_TIME", "02:00")
RUN_ON_STARTUP = os.getenv("ODOO_SYNC_ON_STARTUP", "false").lower() == "true"

MONGO_URL = (
    f"mongodb://{os.getenv('MONGO_USER', 'filrouge')}:"
    f"{os.getenv('MONGO_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('MONGO_HOST', 'localhost')}:"
    f"{os.getenv('MONGO_PORT', '27017')}/"
)

POSTGRES_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'filrouge')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'financial_anomalies')}"
)


def snapshot_overdue_to_mongo():
    """
    Enregistre un instantané quotidien de l'état des factures en retard,
    juste après un retraitement ETL réussi. Un document par jour (upsert
    sur la date) : si la synchronisation tourne plusieurs fois le même
    jour, le dernier état écrase le précédent plutôt que de dupliquer.

    C'est le point de départ d'un vrai historique — les jours passés
    avant la mise en place de cette fonction ne sont pas reconstitués
    rétroactivement, faute de donnée conservée à l'époque.
    """
    try:
        engine = create_engine(POSTGRES_URL)
        with engine.connect() as conn:
            row = conn.execute(text("""
                SELECT COUNT(*) AS n_overdue,
                       COALESCE(MAX(days_overdue), 0) AS max_days,
                       COALESCE(SUM(amount), 0) AS total_amount
                FROM clean_transactions
                WHERE source = 'odoo' AND is_overdue = TRUE
            """)).fetchone()

        today = datetime.utcnow().strftime("%Y-%m-%d")
        client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=3000)
        db = client["pipeline_logs"]
        db["overdue_snapshots"].update_one(
            {"date": today},
            {"$set": {
                "date": today,
                "n_overdue": int(row.n_overdue),
                "max_days_overdue": int(row.max_days),
                "total_amount": float(row.total_amount),
                "created_at": datetime.utcnow(),
            }},
            upsert=True,
        )
        client.close()
        logger.info(f"Instantané factures en retard enregistré : {row.n_overdue} factures, {row.max_days}j max.")
    except Exception as e:
        logger.warning(f"Impossible d'enregistrer l'instantané des factures en retard : {e}")


def log_run_to_mongo(status: str, detail: str, duration_seconds: float):
    """Journalise chaque synchronisation, sur le même principe que
    model_runs/scoring_runs déjà utilisés par les scripts d'entraînement."""
    try:
        client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=3000)
        db = client["pipeline_logs"]
        db["odoo_sync_runs"].insert_one({
            "status": status,
            "detail": detail,
            "duration_seconds": round(duration_seconds, 2),
            "created_at": datetime.utcnow(),
        })
        client.close()
    except Exception as e:
        # La synchronisation ne doit jamais échouer à cause d'un souci de
        # journalisation : on log localement et on continue.
        logger.warning(f"Impossible de journaliser le run dans MongoDB : {e}")


CATCHUP_HOURS = float(os.getenv("ODOO_CATCHUP_HOURS", "24"))


def needs_catchup(last_success, now, max_age_hours):
    """Vrai si aucune synchronisation réussie n'est connue, ou si la
    dernière date de plus de max_age_hours (exécution de 02h00 manquée
    parce que le conteneur ou la machine était éteint)."""
    if last_success is None:
        return True
    return (now - last_success).total_seconds() > max_age_hours * 3600


def last_successful_sync():
    """Date (UTC) de la dernière synchronisation réussie, ou None
    (aucune, ou MongoDB injoignable)."""
    try:
        client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=3000)
        doc = client["pipeline_logs"]["odoo_sync_runs"].find_one(
            {"status": "succes"}, sort=[("created_at", -1)]
        )
        client.close()
        return doc["created_at"] if doc else None
    except Exception as e:
        logger.warning(f"Impossible de lire l'historique des synchronisations : {e}")
        return None


def run_command(description: str, args: list) -> bool:
    """Exécute un script et retourne True si le code de sortie est 0."""
    logger.info(f"→ {description}...")
    result = subprocess.run(
        [sys.executable] + args,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        logger.success(f"✓ {description} terminé")
        return True
    else:
        logger.error(f"✗ {description} a échoué (code {result.returncode})")
        logger.error(result.stderr[-2000:])  # dernières lignes utiles seulement
        return False


def sync_odoo():
    """
    Recollecte les données Odoo puis retraite la source 'odoo' dans
    le pipeline ETL. Si la collecte échoue, l'ETL n'est PAS lancé —
    inutile de retraiter sur une collecte incomplète ou en erreur.
    """
    logger.info("=" * 60)
    logger.info(f"Synchronisation Odoo démarrée — {datetime.now().isoformat()}")
    debut = time.time()

    collecte_ok = run_command(
        "Collecte des données Odoo",
        ["scripts/collect_odoo.py", "--force"],
    )

    if not collecte_ok:
        duree = time.time() - debut
        log_run_to_mongo("echec_collecte", "collect_odoo.py a échoué", duree)
        logger.error("Synchronisation interrompue : l'ETL ne sera pas lancé sur une collecte en échec.")
        return

    etl_ok = run_command(
        "Retraitement ETL (source odoo)",
        ["scripts/etl_clean_transform.py", "--source", "odoo", "--force"],
    )

    duree = time.time() - debut
    if etl_ok:
        log_run_to_mongo("succes", "Collecte + ETL Odoo terminés", duree)
        logger.success(f"Synchronisation Odoo terminée avec succès en {duree:.1f}s")
        snapshot_overdue_to_mongo()
    else:
        log_run_to_mongo("echec_etl", "collect_odoo.py OK mais etl_clean_transform.py a échoué", duree)
        logger.error("Synchronisation partielle : collecte réussie, retraitement ETL en échec.")

    logger.info("=" * 60)


def last_snapshot_date() -> str:
    """
    Renvoie la date (YYYY-MM-DD) du dernier instantané enregistré dans
    overdue_snapshots, ou une chaîne vide si aucun n'existe encore.
    """
    try:
        client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=3000)
        db = client["pipeline_logs"]
        doc = db["overdue_snapshots"].find_one(sort=[("date", -1)])
        client.close()
        return doc["date"] if doc else ""
    except Exception as e:
        logger.warning(f"Impossible de lire la date du dernier instantané : {e}")
        return ""


if __name__ == "__main__":
    logger.info(f"Scheduler Odoo démarré — synchronisation programmée chaque jour à {SYNC_TIME}")
    schedule.every().day.at(SYNC_TIME).do(sync_odoo)

    # Rattrapage : si la synchronisation de 02h00 a été manquée (machine ou
    # conteneur éteint), on la relance au démarrage au lieu d'attendre demain.
    if not RUN_ON_STARTUP and needs_catchup(last_successful_sync(), datetime.utcnow(), CATCHUP_HOURS):
        logger.warning(f"Aucune synchronisation réussie depuis plus de {CATCHUP_HOURS:g} h : rattrapage immédiat")
        sync_odoo()

    if RUN_ON_STARTUP:
        logger.info("ODOO_SYNC_ON_STARTUP=true : synchronisation immédiate au démarrage")
        sync_odoo()
    else:
        # Rattrapage automatique : si le conteneur n'était pas actif à l'heure
        # programmée (PC éteint, Docker arrêté, etc.), la synchro du jour est
        # silencieusement manquée par la librairie "schedule", qui ne rattrape
        # rien d'elle-même. On vérifie donc ici si un instantané existe déjà
        # pour aujourd'hui ; sinon, on synchronise immédiatement plutôt que
        # d'attendre potentiellement plusieurs jours le prochain passage à
        # l'heure programmée.
        today = datetime.utcnow().strftime("%Y-%m-%d")
        derniere_date = last_snapshot_date()
        if derniere_date != today:
            logger.info(
                f"Dernier instantané enregistré : {derniere_date or 'aucun'} — "
                f"synchronisation de rattrapage déclenchée."
            )
            sync_odoo()
        else:
            logger.info("Synchronisation déjà effectuée aujourd'hui, rien à rattraper.")

    while True:
        schedule.run_pending()
        time.sleep(60)