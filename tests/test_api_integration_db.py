"""
test_api_integration_db.py
============================
Tests d'intégration pour /anomalies et /overdue — les deux seuls
endpoints qui interrogent réellement PostgreSQL.

Contrairement à test_api.py, ces tests ont besoin de l'environnement
Docker Compose démarré (base peuplée par le pipeline ETL). Ils sont
marqués "integration" pour pouvoir être exclus facilement des lancements
rapides, ou de la CI tant qu'aucune base n'y est disponible.

Lancer uniquement les tests rapides (sans DB) :
    pytest -m "not integration"

Lancer aussi ces tests d'intégration (nécessite docker-compose up -d
puis le pipeline ETL déjà exécuté au moins une fois) :
    pytest -m integration
"""
import pytest
from fastapi.testclient import TestClient

from scripts.api.main import app, API_USERNAME, API_PASSWORD

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def auth_headers(client):
    response = client.post("/token", data={"username": API_USERNAME, "password": API_PASSWORD})
    assert response.status_code == 200, "Échec de connexion : vérifie API_USERNAME/API_PASSWORD"
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


class TestAnomalies:
    def test_anomalies_sans_filtre_repond_200(self, client, auth_headers):
        response = client.get("/anomalies", headers=auth_headers)
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_anomalies_filtrees_sur_kaggle_creditcard(self, client, auth_headers):
        """
        C'est le filtre à utiliser en démo — jamais source=odoo, puisqu'on
        sait qu'Isolation Forest n'y détecte aucune anomalie statistique
        (voir slide Résultats).
        """
        response = client.get(
            "/anomalies", params={"source": "kaggle_creditcard", "limit": 5}, headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert all(row["source"] == "kaggle_creditcard" for row in data)
        assert len(data) <= 5

    def test_min_confidence_est_respecte(self, client, auth_headers):
        response = client.get("/anomalies", params={"min_confidence": 0.9}, headers=auth_headers)
        data = response.json()
        assert all(row["confidence_score"] >= 0.9 for row in data)

    def test_source_odoo_ne_renvoie_rien_a_ce_stade(self, client, auth_headers):
        """
        Documente explicitement l'état actuel plutôt que de le laisser
        surprendre en démo : ce test doit être mis à jour le jour où la
        détection statistique devient pertinente sur Odoo (voir les 4
        conditions en notes de présentateur de la slide Résultats).
        """
        response = client.get("/anomalies", params={"source": "odoo"}, headers=auth_headers)
        assert response.json() == []


class TestOverdue:
    def test_overdue_sans_filtre_repond_200(self, client, auth_headers):
        response = client.get("/overdue", headers=auth_headers)
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_toutes_les_factures_retournees_sont_bien_en_retard(self, client, auth_headers):
        data = client.get("/overdue", headers=auth_headers).json()
        assert all(row["days_overdue"] > 0 for row in data)

    def test_aucune_facture_reversed_ou_paid_dans_les_resultats(self, client, auth_headers):
        """
        Vérifie en conditions réelles (vraie base) ce que
        test_etl_overdue_rule.py vérifie déjà en isolation : une facture
        payée ou annulée ne doit jamais apparaître dans /overdue.
        """
        data = client.get("/overdue", headers=auth_headers).json()
        assert all(row["payment_state"] not in ("paid", "reversed") for row in data)

    def test_min_days_filtre_correctement(self, client, auth_headers):
        response = client.get("/overdue", params={"min_days": 300}, headers=auth_headers)
        data = response.json()
        assert all(row["days_overdue"] >= 300 for row in data)

    def test_resultats_tries_par_retard_decroissant(self, client, auth_headers):
        data = client.get("/overdue", headers=auth_headers).json()
        jours = [row["days_overdue"] for row in data]
        assert jours == sorted(jours, reverse=True)