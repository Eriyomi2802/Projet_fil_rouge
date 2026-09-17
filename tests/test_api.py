"""
test_api.py
============
Tests de l'API FastAPI (scripts/api/main.py).

Ces tests utilisent le TestClient de FastAPI avec les VRAIS artefacts
modèles chargés depuis models/ (pas de mock) : ils vérifient donc à la
fois la mécanique de l'API et que les modèles produisent des sorties
cohérentes. Aucune base de données n'est nécessaire pour ces tests.

Depuis l'ajout du JWT, tous les endpoints sauf "/", "/health" et "/token"
sont protégés. Le fixture "auth_headers" obtient un vrai token via /token
et le réutilise pour les appels protégés.

Prérequis :
    - Être lancé depuis la racine du projet (les modèles sont chargés via
      des chemins relatifs "models/...")
    - Le dossier models/ doit contenir les 4 artefacts communs
    - API_USERNAME / API_PASSWORD doivent être définis (ou les valeurs par
      défaut du code sont utilisées : voir scripts/api/main.py)

Les endpoints /anomalies et /overdue nécessitent une vraie connexion
PostgreSQL : ils sont couverts séparément dans test_api_integration_db.py
(marqués @pytest.mark.integration, à lancer seulement avec docker-compose
up -d).

Lancer :
    pytest tests/test_api.py -v
"""
import pytest
from fastapi.testclient import TestClient

from scripts.api.main import app, API_USERNAME, API_PASSWORD


@pytest.fixture(scope="module")
def client():
    """
    Le context manager déclenche l'event 'startup' de FastAPI, qui charge
    les modèles depuis models/ — sans lui, models{} resterait vide.
    """
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def auth_headers(client):
    """Se connecte avec le compte de service et retourne l'en-tête Bearer prêt à l'emploi."""
    response = client.post("/token", data={"username": API_USERNAME, "password": API_PASSWORD})
    assert response.status_code == 200, "Échec de connexion : vérifie API_USERNAME/API_PASSWORD"
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


TRANSACTION_NORMALE = {
    "amount": 85.0,
    "hour_of_day": 14,
    "day_of_week": 2,
    "is_weekend": False,
    "amount_zscore": 0.3,
}

TRANSACTION_EXTREME = {
    "amount": 45000.0,
    "hour_of_day": 3,
    "day_of_week": 6,
    "is_weekend": True,
    "amount_zscore": 8.5,
}


class TestHealth:
    """/health doit rester accessible sans authentification (monitoring)."""

    def test_health_repond_200_sans_token(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_confirme_les_modeles_charges(self, client):
        data = client.get("/health").json()
        assert isinstance(data, dict)
        assert len(data) > 0


class TestAuthentification:
    def test_login_avec_bons_identifiants_renvoie_un_token(self, client):
        response = client.post("/token", data={"username": API_USERNAME, "password": API_PASSWORD})
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["expires_in_minutes"] > 0

    def test_login_avec_mauvais_mot_de_passe_renvoie_401(self, client):
        response = client.post("/token", data={"username": API_USERNAME, "password": "mauvais_mdp"})
        assert response.status_code == 401

    def test_login_avec_mauvais_identifiant_renvoie_401(self, client):
        response = client.post("/token", data={"username": "inconnu", "password": API_PASSWORD})
        assert response.status_code == 401

    @pytest.mark.parametrize("endpoint,method,payload", [
        ("/predict/isolation-forest", "post", TRANSACTION_NORMALE),
        ("/predict/both", "post", TRANSACTION_NORMALE),
        ("/anomalies", "get", None),
        ("/overdue", "get", None),
    ])
    def test_endpoints_proteges_refusent_sans_token(self, client, endpoint, method, payload):
        if method == "post":
            response = client.post(endpoint, json=payload)
        else:
            response = client.get(endpoint)
        assert response.status_code == 401

    def test_token_invalide_est_rejete(self, client):
        response = client.post(
            "/predict/isolation-forest",
            json=TRANSACTION_NORMALE,
            headers={"Authorization": "Bearer un.token.invalide"},
        )
        assert response.status_code == 401


class TestPredictIsolationForest:
    def test_transaction_normale_repond_200(self, client, auth_headers):
        response = client.post("/predict/isolation-forest", json=TRANSACTION_NORMALE, headers=auth_headers)
        assert response.status_code == 200

    def test_reponse_contient_les_champs_attendus(self, client, auth_headers):
        data = client.post("/predict/isolation-forest", json=TRANSACTION_NORMALE, headers=auth_headers).json()
        assert "is_anomaly" in data
        assert "confidence_score" in data
        assert "interpretation" in data
        assert "model" in data

    def test_confidence_score_est_borne_entre_0_et_1(self, client, auth_headers):
        data = client.post("/predict/isolation-forest", json=TRANSACTION_EXTREME, headers=auth_headers).json()
        assert 0.0 <= data["confidence_score"] <= 1.0

    def test_champ_manquant_renvoie_une_erreur_422(self, client, auth_headers):
        """amount est un champ requis : son absence doit être rejetée proprement."""
        transaction_incomplete = {"hour_of_day": 14, "day_of_week": 2, "is_weekend": False}
        response = client.post("/predict/isolation-forest", json=transaction_incomplete, headers=auth_headers)
        assert response.status_code == 422

    def test_heure_hors_bornes_renvoie_une_erreur_422(self, client, auth_headers):
        """hour_of_day doit être entre 0 et 23 (contrainte Pydantic Field)."""
        transaction_invalide = {**TRANSACTION_NORMALE, "hour_of_day": 25}
        response = client.post("/predict/isolation-forest", json=transaction_invalide, headers=auth_headers)
        assert response.status_code == 422


class TestPredictBoth:
    def test_reponse_200_avec_les_trois_blocs(self, client, auth_headers):
        data = client.post("/predict/both", json=TRANSACTION_NORMALE, headers=auth_headers).json()
        assert "isolation_forest" in data
        assert "xgboost" in data
        assert "consensus" in data

    def test_coherence_is_anomaly_et_interpretation(self, client, auth_headers):
        """
        Non-régression du bug du 20/08 : l'interprétation d'Isolation
        Forest ne doit jamais dire 'Normal' si is_anomaly=True.
        """
        data = client.post("/predict/both", json=TRANSACTION_EXTREME, headers=auth_headers).json()
        if_result = data["isolation_forest"]
        if if_result["is_anomaly"]:
            assert "Normal" not in if_result["interpretation"]

    def test_coherence_is_fraud_et_interpretation_xgboost(self, client, auth_headers):
        data = client.post("/predict/both", json=TRANSACTION_EXTREME, headers=auth_headers).json()
        xgb_result = data["xgboost"]
        if xgb_result["is_fraud"]:
            assert "Normal" not in xgb_result["interpretation"]

    def test_consensus_est_une_phrase_non_vide(self, client, auth_headers):
        data = client.post("/predict/both", json=TRANSACTION_NORMALE, headers=auth_headers).json()
        assert isinstance(data["consensus"], str)
        assert len(data["consensus"]) > 0

    @pytest.mark.parametrize("transaction", [TRANSACTION_NORMALE, TRANSACTION_EXTREME])
    def test_consensus_coherent_avec_les_deux_modeles(self, client, auth_headers, transaction):
        """
        Le texte de consensus doit refléter fidèlement is_anomaly et
        is_fraud, quel que soit le cas de figure.
        """
        data = client.post("/predict/both", json=transaction, headers=auth_headers).json()
        is_anomaly = data["isolation_forest"]["is_anomaly"]
        is_fraud = data["xgboost"]["is_fraud"]
        consensus = data["consensus"]

        if is_anomaly and is_fraud:
            assert "deux modèles" in consensus.lower()
        elif not is_anomaly and not is_fraud:
            assert "aucun" in consensus.lower()
        else:
            # Un seul des deux modèles signale une anomalie : le
            # consensus doit nommer explicitement les deux modèles.
            assert "isolation forest" in consensus.lower()
            assert "xgboost" in consensus.lower()


class TestExplicabiliteSHAP:
    """Vérifie que /predict/both explique désormais la décision XGBoost."""

    def test_shap_explanation_est_present(self, client, auth_headers):
        data = client.post("/predict/both", json=TRANSACTION_EXTREME, headers=auth_headers).json()
        assert data["xgboost"]["shap_explanation"] is not None

    def test_shap_explanation_a_la_bonne_structure(self, client, auth_headers):
        explanation = client.post(
            "/predict/both", json=TRANSACTION_EXTREME, headers=auth_headers
        ).json()["xgboost"]["shap_explanation"]

        assert "top_features" in explanation
        assert "summary" in explanation
        assert 1 <= len(explanation["top_features"]) <= 3
        assert isinstance(explanation["summary"], str) and len(explanation["summary"]) > 0

        for feature in explanation["top_features"]:
            assert "feature" in feature
            assert "label" in feature
            assert "contribution" in feature
            assert feature["direction"] in ("augmente le risque", "diminue le risque")

    def test_top_features_tries_par_importance_decroissante(self, client, auth_headers):
        """Le premier facteur listé doit être celui qui pèse le plus (en valeur absolue)."""
        top_features = client.post(
            "/predict/both", json=TRANSACTION_EXTREME, headers=auth_headers
        ).json()["xgboost"]["shap_explanation"]["top_features"]

        magnitudes = [abs(f["contribution"]) for f in top_features]
        assert magnitudes == sorted(magnitudes, reverse=True)

    def test_summary_cite_le_premier_facteur(self, client, auth_headers):
        explanation = client.post(
            "/predict/both", json=TRANSACTION_EXTREME, headers=auth_headers
        ).json()["xgboost"]["shap_explanation"]

        top_label = explanation["top_features"][0]["label"]
        assert top_label in explanation["summary"]