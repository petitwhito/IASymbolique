"""
Tests pour CounterArgumentEvaluator (counter_agent/evaluation/evaluator.py).

Régression couverte : la ponctuation était supprimée au lieu d'être
remplacée par un espace, donc les élisions françaises fusionnaient les
mots (« l'homme » -> « lhomme », « d'accord » -> « daccord ») et ne
matchaient jamais la forme sans élision (« homme ») dans le calcul de
pertinence. De même, un mot complexe suivi de ponctuation
(« paradigme, ») n'était pas reconnu dans la complexité du vocabulaire.

Les modules réels evaluator.py (et definitions.py quand il est présent
à côté) sont chargés directement depuis leurs fichiers : importer le
package counter_agent passerait par ses __init__, qui tirent l'agent
complet (LLM, logique), inutile ici. Aucun appel LLM/réseau.
"""

import importlib.util
import sys
import types
import unittest
from enum import Enum
from pathlib import Path


def _counter_agent_dir():
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "counter_agent"
        if (candidate / "evaluation" / "evaluator.py").exists():
            return candidate
        if parent.name == "counter_agent" and (
            parent / "evaluation" / "evaluator.py"
        ).exists():
            return parent
    raise FileNotFoundError("counter_agent/evaluation/evaluator.py introuvable")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub_definitions():
    """Définitions minimales si definitions.py n'est pas à côté (prep locale).

    Dans le dépôt, le vrai definitions.py est chargé ; ce repli ne sert
    qu'à exécuter les tests sur une copie partielle de l'arbre.
    """
    module = types.ModuleType("counter_agent_under_test.agent.definitions")

    class CounterArgumentType(Enum):
        DIRECT_REFUTATION = "direct_refutation"
        COUNTER_EXAMPLE = "counter_example"
        ALTERNATIVE_EXPLANATION = "alternative_explanation"
        PREMISE_CHALLENGE = "premise_challenge"
        REDUCTIO_AD_ABSURDUM = "reductio_ad_absurdum"

    class ArgumentStrength(Enum):
        WEAK = "weak"
        MODERATE = "moderate"
        STRONG = "strong"
        DECISIVE = "decisive"

    class RhetoricalStrategy(Enum):
        SOCRATIC_QUESTIONING = "socratic_questioning"

    module.Argument = object
    module.CounterArgument = object
    module.CounterArgumentType = CounterArgumentType
    module.ArgumentStrength = ArgumentStrength
    module.RhetoricalStrategy = RhetoricalStrategy
    module.EvaluationResult = object
    return module


def _load_evaluator_module():
    ca_dir = _counter_agent_dir()
    pkg_name = "counter_agent_under_test"
    if f"{pkg_name}.evaluation.evaluator" in sys.modules:
        return sys.modules[f"{pkg_name}.evaluation.evaluator"]
    for name in (pkg_name, f"{pkg_name}.agent", f"{pkg_name}.evaluation"):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = []
            sys.modules[name] = package
    definitions_path = ca_dir / "agent" / "definitions.py"
    if definitions_path.exists():
        _load_module(f"{pkg_name}.agent.definitions", definitions_path)
    else:
        sys.modules[f"{pkg_name}.agent.definitions"] = _stub_definitions()
    return _load_module(
        f"{pkg_name}.evaluation.evaluator", ca_dir / "evaluation" / "evaluator.py"
    )


_evaluator = _load_evaluator_module()
CounterArgumentEvaluator = _evaluator.CounterArgumentEvaluator
CounterArgumentType = sys.modules[
    "counter_agent_under_test.agent.definitions"
].CounterArgumentType


class TestExtractKeywordsElisions(unittest.TestCase):
    def setUp(self):
        self.evaluator = CounterArgumentEvaluator()

    def test_elision_ne_fusionne_pas_les_mots(self):
        keywords = self.evaluator._extract_keywords(
            "L'homme est mortel, l'argument tient"
        )
        self.assertEqual(keywords, {"homme", "mortel", "argument", "tient"})

    def test_apostrophe_typographique(self):
        keywords = self.evaluator._extract_keywords("l’homme et l’idée")
        self.assertEqual(keywords, {"homme", "idée"})

    def test_forme_avec_et_sans_elision_matchent(self):
        avec = self.evaluator._extract_keywords("l'homme mortel")
        sans = self.evaluator._extract_keywords("homme mortel")
        self.assertEqual(avec, sans)

    def test_trait_d_union_separe(self):
        keywords = self.evaluator._extract_keywords("peut-être mortel")
        self.assertIn("mortel", keywords)
        self.assertNotIn("peutêtre", keywords)

    def test_mots_vides_toujours_filtres(self):
        keywords = self.evaluator._extract_keywords("le chat et le chien")
        self.assertEqual(keywords, {"chat", "chien"})


class TestRelevanceElisions(unittest.TestCase):
    def test_pertinence_compte_le_mot_elide(self):
        evaluator = CounterArgumentEvaluator()
        original = types.SimpleNamespace(
            content="L'homme est mortel",
            premises=["L'homme est mortel"],
            conclusion="L'homme est mortel",
        )
        counter = types.SimpleNamespace(
            counter_content="homme mortel, cet argument est faux",
            counter_type=CounterArgumentType.DIRECT_REFUTATION,
            rhetorical_strategy="",
        )
        # Chevauchement complet (homme, mortel) + cible conclusion
        # complète + mention « argument » : 0.4 + 0.5 + 0.1 = 1.0.
        # Avant le correctif, « lhomme » ne matchait pas « homme ».
        self.assertAlmostEqual(
            evaluator._evaluate_relevance(original, counter), 1.0
        )


class TestVocabularyComplexityPunctuation(unittest.TestCase):
    def setUp(self):
        self.evaluator = CounterArgumentEvaluator()

    def test_mot_complexe_suivi_de_ponctuation_compte(self):
        avec = self.evaluator._assess_vocabulary_complexity(
            "paradigme, ontologie."
        )
        sans = self.evaluator._assess_vocabulary_complexity(
            "paradigme ontologie"
        )
        self.assertEqual(avec, sans)
        self.assertGreater(avec, 0.0)

    def test_texte_vide_inchange(self):
        self.assertEqual(self.evaluator._assess_vocabulary_complexity(""), 0.0)


if __name__ == "__main__":
    unittest.main()
