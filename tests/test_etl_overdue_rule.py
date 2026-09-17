"""
test_etl_overdue_rule.py
=========================
Tests unitaires pour compute_odoo_features() (scripts/etl_clean_transform.py),
en particulier la règle métier des factures en retard (days_overdue / is_overdue).

Contexte : le 20/08/2026, une facture au statut "reversed" (annulée par
avoir) a été identifiée comme comptant potentiellement comme "en retard"
dans les résultats affichés — c'est justement le cas que l'exclusion
`payment_state not in ("paid", "reversed")` doit empêcher. Ces tests
verrouillent ce comportement pour ne pas le régresser silencieusement.

Lancer uniquement ces tests (rapides, aucune dépendance externe) :
    pytest tests/test_etl_overdue_rule.py -v
"""
import json
from datetime import date, timedelta

import pandas as pd
import pytest

from scripts.etl_clean_transform import compute_odoo_features


def _facture(payment_state: str, jours_avant_echeance: int, id_: int = 1) -> dict:
    """
    Construit une ligne de facture Odoo synthétique.

    jours_avant_echeance négatif = échéance déjà passée (facture en retard
    si le statut ne l'exclut pas) ; positif = échéance future.
    """
    due_date = date.today() - timedelta(days=jours_avant_echeance)
    return {
        "id": id_,
        "raw_data": {
            "payment_state": payment_state,
            "due_date": due_date.isoformat(),
        },
    }


class TestReglesDeStatut:
    """Chaque statut Odoo doit être traité comme prévu par la règle métier."""

    def test_facture_reversed_en_retard_nest_pas_comptee(self):
        """
        Cas exact du 20/08 : une facture annulée (reversed) dont
        l'échéance est dépassée depuis longtemps ne doit PAS compter
        comme en retard.
        """
        df = pd.DataFrame([_facture("reversed", jours_avant_echeance=359)])
        resultat = compute_odoo_features(df)
        assert resultat.loc[0, "is_overdue"] == False  # noqa: E712
        assert resultat.loc[0, "days_overdue"] == 0

    def test_facture_paid_en_retard_nest_pas_comptee(self):
        df = pd.DataFrame([_facture("paid", jours_avant_echeance=100)])
        resultat = compute_odoo_features(df)
        assert resultat.loc[0, "is_overdue"] == False  # noqa: E712
        assert resultat.loc[0, "days_overdue"] == 0

    def test_facture_not_paid_en_retard_est_bien_comptee(self):
        df = pd.DataFrame([_facture("not_paid", jours_avant_echeance=15)])
        resultat = compute_odoo_features(df)
        assert resultat.loc[0, "is_overdue"] == True  # noqa: E712
        assert resultat.loc[0, "days_overdue"] == 15

    def test_facture_partial_en_retard_est_bien_comptee(self):
        df = pd.DataFrame([_facture("partial", jours_avant_echeance=30)])
        resultat = compute_odoo_features(df)
        assert resultat.loc[0, "is_overdue"] == True  # noqa: E712
        assert resultat.loc[0, "days_overdue"] == 30

    def test_facture_not_paid_pas_encore_echue_nest_pas_en_retard(self):
        """Échéance dans le futur -> pas en retard, même si not_paid."""
        df = pd.DataFrame([_facture("not_paid", jours_avant_echeance=-10)])
        resultat = compute_odoo_features(df)
        assert resultat.loc[0, "is_overdue"] == False  # noqa: E712
        assert resultat.loc[0, "days_overdue"] == 0


class TestFormatsDeRawData:
    """raw_data peut arriver sous forme de dict (jsonb) ou de string JSON."""

    def test_raw_data_en_dict(self):
        df = pd.DataFrame([{
            "id": 1,
            "raw_data": {"payment_state": "not_paid", "due_date": "2020-01-01"},
        }])
        resultat = compute_odoo_features(df)
        assert resultat.loc[0, "payment_state"] == "not_paid"

    def test_raw_data_en_string_json(self):
        df = pd.DataFrame([{
            "id": 1,
            "raw_data": json.dumps({"payment_state": "not_paid", "due_date": "2020-01-01"}),
        }])
        resultat = compute_odoo_features(df)
        assert resultat.loc[0, "payment_state"] == "not_paid"

    def test_raw_data_vide_ou_invalide_ne_fait_pas_planter(self):
        df = pd.DataFrame([
            {"id": 1, "raw_data": None},
            {"id": 2, "raw_data": "null"},
            {"id": 3, "raw_data": "pas du json valide"},
        ])
        resultat = compute_odoo_features(df)
        assert len(resultat) == 3
        assert resultat["is_overdue"].tolist() == [False, False, False]


class TestJeuDeFacturesMixte:
    """Reproduit un mini jeu de factures pour vérifier le comptage global."""

    def test_comptage_correct_sur_plusieurs_statuts(self):
        df = pd.DataFrame([
            _facture("not_paid", jours_avant_echeance=5, id_=1),   # en retard
            _facture("not_paid", jours_avant_echeance=40, id_=2),  # en retard
            _facture("paid", jours_avant_echeance=100, id_=3),     # exclue
            _facture("reversed", jours_avant_echeance=359, id_=4), # exclue
            _facture("partial", jours_avant_echeance=2, id_=5),    # en retard
        ])
        resultat = compute_odoo_features(df)
        assert resultat["is_overdue"].sum() == 3