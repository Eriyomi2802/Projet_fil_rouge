"""
test_interpret_score.py
========================
Tests unitaires pour interpret_score() (scripts/api/main.py).

Contexte : un bug a été identifié le 20/08/2026 lors de la préparation
de la démo Symphonia. Une transaction pouvait recevoir simultanément
is_anomaly=True et l'interprétation "Normal — aucune anomalie détectée",
parce que le texte était dérivé du score continu indépendamment de la
décision binaire du modèle. Ces tests garantissent que ce cas ne peut
plus se reproduire.

Lancer uniquement ces tests (rapides, aucune dépendance externe) :
    pytest tests/test_interpret_score.py -v
"""
import pytest
from scripts.api.main import interpret_score


class TestInterpretScoreCoherence:
    """Le texte retourné ne doit jamais contredire la décision binaire."""

    def test_is_anomaly_false_donne_toujours_normal(self):
        """Peu importe le score, si is_anomaly=False, le texte doit dire 'Normal'."""
        for score in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
            resultat = interpret_score(score, is_anomaly=False)
            assert resultat == "Normal — aucune anomalie détectée"

    def test_is_anomaly_true_ne_dit_jamais_normal(self):
        """
        Régression du bug du 20/08 : quand is_anomaly=True, le texte ne
        doit JAMAIS contenir "Normal", même avec un score très faible.
        """
        for score in [0.0, 0.05, 0.1115, 0.2, 0.39]:
            resultat = interpret_score(score, is_anomaly=True)
            assert "Normal" not in resultat, (
                f"Score={score}, is_anomaly=True mais le texte dit encore "
                f"'Normal' : {resultat!r}"
            )

    def test_cas_exact_du_bug_du_20_08(self):
        """
        Reproduit exactement le cas observé pendant la préparation de la
        démo (transaction à 45 000 €, confidence_score=0.1115).
        """
        resultat = interpret_score(0.1115, is_anomaly=True)
        assert resultat == (
            "Anomalie détectée (signal faible) — écart mineur mais jugé "
            "significatif par le modèle"
        )


class TestInterpretScoreSeuils:
    """Vérifie les tranches de score quand is_anomaly=True."""

    @pytest.mark.parametrize("score,attendu", [
        (0.85, "Très suspect — vérification manuelle fortement recommandée"),
        (0.80, "Très suspect — vérification manuelle fortement recommandée"),
        (0.70, "Modérément suspect — à surveiller"),
        (0.60, "Modérément suspect — à surveiller"),
        (0.50, "Légèrement inhabituel — dans les limites acceptables"),
        (0.40, "Légèrement inhabituel — dans les limites acceptables"),
        (0.20, "Anomalie détectée (signal faible) — écart mineur mais jugé significatif par le modèle"),
    ])
    def test_tranches_de_score(self, score, attendu):
        assert interpret_score(score, is_anomaly=True) == attendu


class TestInterpretScoreXGBoost:
    """
    XGBoost utilise la même fonction avec sa propre probabilité et son
    propre seuil binaire (fraud_probability >= 0.5). Même exigence de
    cohérence que pour Isolation Forest.
    """

    def test_proba_juste_sous_le_seuil_de_fraude(self):
        """proba=0.49 -> is_fraud=False -> ne doit jamais dire 'suspect'."""
        resultat = interpret_score(0.49, is_anomaly=False)
        assert resultat == "Normal — aucune anomalie détectée"

    def test_proba_elevee_donne_le_bon_texte(self):
        resultat = interpret_score(0.9402, is_anomaly=True)
        assert resultat == "Très suspect — vérification manuelle fortement recommandée"