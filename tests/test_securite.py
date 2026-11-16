"""
Tests de durcissement : configuration sécurisée, CORS restreint,
pseudonymisation par HMAC et rattrapage du scheduler.
Aucun de ces tests n'a besoin de base de données.
"""
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from scripts.api import main as api
from scripts import collect_odoo, scheduler


# ------------------------------------------------------------
# Configuration sécurisée
# ------------------------------------------------------------
class TestConfigurationSecurisee:
    def test_developpement_tolere_les_valeurs_par_defaut(self):
        api.validate_security_config("development", api.DEFAULT_SECRET_KEY, api.DEFAULT_API_PASSWORD)

    def test_production_refuse_la_cle_par_defaut(self):
        with pytest.raises(RuntimeError, match="SECRET_KEY"):
            api.validate_security_config("production", api.DEFAULT_SECRET_KEY, "autre")

    def test_production_refuse_le_mot_de_passe_par_defaut(self):
        with pytest.raises(RuntimeError, match="API_PASSWORD"):
            api.validate_security_config("production", "une-vraie-cle", api.DEFAULT_API_PASSWORD)

    def test_production_accepte_des_secrets_personnalises(self):
        api.validate_security_config("production", "une-vraie-cle", "un-vrai-mot-de-passe")


class TestMoindrePrivilege:
    def test_l_api_utilise_le_role_en_lecture_seule(self):
        assert "api_reader" in api.POSTGRES_URL


# ------------------------------------------------------------
# CORS
# ------------------------------------------------------------
class TestCors:
    def test_origine_non_autorisee_n_est_pas_acceptee(self):
        with TestClient(api.app) as c:
            r = c.get("/health", headers={"Origin": "https://site-malveillant.example"})
        assert r.status_code == 200
        assert "access-control-allow-origin" not in r.headers

    def test_origine_du_dashboard_est_acceptee(self):
        origine = api.CORS_ORIGINS[0]
        with TestClient(api.app) as c:
            r = c.get("/health", headers={"Origin": origine})
        assert r.headers.get("access-control-allow-origin") == origine


# ------------------------------------------------------------
# Pseudonymisation
# ------------------------------------------------------------
class TestPseudonymisation:
    CLE = b"cle-de-test"

    def test_deterministe(self):
        a = collect_odoo.pseudonymize("Client Exemple", "CLIENT", self.CLE)
        b = collect_odoo.pseudonymize("client exemple ", "CLIENT", self.CLE)
        assert a == b and a.startswith("CLIENT_")

    def test_noms_differents_codes_differents(self):
        a = collect_odoo.pseudonymize("Client A", "CLIENT", self.CLE)
        b = collect_odoo.pseudonymize("Client B", "CLIENT", self.CLE)
        assert a != b

    def test_la_cle_change_le_resultat(self):
        a = collect_odoo.pseudonymize("Client A", "CLIENT", b"cle-1")
        b = collect_odoo.pseudonymize("Client A", "CLIENT", b"cle-2")
        assert a != b

    def test_ne_contient_pas_le_nom_d_origine(self):
        code = collect_odoo.pseudonymize("Societe Generale", "CLIENT", self.CLE)
        assert "societe" not in code.lower()

    def test_valeur_vide_donne_inconnu(self):
        assert collect_odoo.pseudonymize("", "CLIENT", self.CLE) == "CLIENT_INCONNU"
        assert collect_odoo.pseudonymize("False", "CLIENT", self.CLE) == "CLIENT_INCONNU"

    def test_refuse_de_fonctionner_sans_cle_secrete(self, monkeypatch):
        monkeypatch.delenv("PSEUDO_SALT", raising=False)
        with pytest.raises(RuntimeError, match="PSEUDO_SALT"):
            collect_odoo.pseudonymize("Client A", "CLIENT")


# ------------------------------------------------------------
# Rattrapage du scheduler
# ------------------------------------------------------------
class TestRattrapageScheduler:
    NOW = datetime(2026, 11, 20, 12, 0, 0)

    def test_aucune_synchronisation_connue_declenche_le_rattrapage(self):
        assert scheduler.needs_catchup(None, self.NOW, 24)

    def test_synchronisation_recente_ne_declenche_rien(self):
        assert not scheduler.needs_catchup(self.NOW - timedelta(hours=10), self.NOW, 24)

    def test_synchronisation_ancienne_declenche_le_rattrapage(self):
        assert scheduler.needs_catchup(self.NOW - timedelta(hours=30), self.NOW, 24)
