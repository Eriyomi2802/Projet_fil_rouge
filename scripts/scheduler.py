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

Pour forcer une synchronisation immédiate sans attendre l'horaire,
mettre ODOO_SYNC_ON_STARTUP=true dans .env.

Helene Cakposse — MSc Data Engineering ECE Paris 2026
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

load_dotenv()

SYNC_TIME = os.getenv("ODOO_SYNC_TIME", "02:00")
RUN_ON_STARTUP = os.getenv("ODOO_SYNC_ON_STARTUP", "false").lower() == "true"

MONGO_URL = (
    f"mongodb://{os.getenv('MONGO_USER', 'filrouge')}:"
    f"{os.getenv('MONGO_PASSWORD', 'filrouge_pwd')}@"
    f"{os.getenv('MONGO_HOST', 'localhost')}:"
    f"{os.getenv('MONGO_PORT', '27017')}/"
)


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
    else:
        log_run_to_mongo("echec_etl", "collect_odoo.py OK mais etl_clean_transform.py a échoué", duree)
        logger.error("Synchronisation partielle : collecte réussie, retraitement ETL en échec.")

    logger.info("=" * 60)


if __name__ == "__main__":
    logger.info(f"Scheduler Odoo démarré — synchronisation programmée chaque jour à {SYNC_TIME}")
    schedule.every().day.at(SYNC_TIME).do(sync_odoo)

    if RUN_ON_STARTUP:
        logger.info("ODOO_SYNC_ON_STARTUP=true : synchronisation immédiate au démarrage")
        sync_odoo()

    while True:
        schedule.run_pending()
        time.sleep(60)