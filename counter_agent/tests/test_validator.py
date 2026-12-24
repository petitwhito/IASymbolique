"""Tests de régression pour CounterArgumentValidator.

Couvre l'extraction des mots clés (`_extract_key_words`) et la cohérence
prémisses/conclusion qui s'appuie dessus (`check_logical_coherence`) :
les élisions françaises (« l'homme ») et les traits d'union
(« peut-être ») ne doivent pas fusionner les mots.

Le vrai `validator.py` est chargé depuis son fichier ; ses dépendances
(`definitions`, `tweety_bridge`) sont remplacées par des stubs pour ne
pas tirer l'agent complet ni TweetyProject (Java). Aucun appel
LLM/réseau.

Lancement : python3 counter_agent/tests/test_validator.py -v
(collectable aussi par pytest.)
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path


def _load_validator():
    # Stubs des dépendances importées par validator.py.
    for name in ("counter_agent", "counter_agent.agent", "counter_agent.logic"):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules.setdefault(name, package)

    definitions = types.ModuleType("counter_agent.agent.definitions")
    for class_name in (
        "Argument",
        "CounterArgument",
        "CounterArgumentType",
        "ArgumentStrength",
        "ValidationResult",
    ):
        setattr(definitions, class_name, type(class_name, (), {}))
    sys.modules["counter_agent.agent.definitions"] = definitions

    tweety_bridge = types.ModuleType("counter_agent.logic.tweety_bridge")
    tweety_bridge.TweetyBridge = type(
        "TweetyBridge", (), {"__init__": lambda self, path=None: None}
    )
    sys.modules["counter_agent.logic.tweety_bridge"] = tweety_bridge

    validator_path = (
        Path(__file__).resolve().parents[1] / "logic" / "validator.py"
    )
    spec = importlib.util.spec_from_file_location(
        "counter_agent.logic.validator", validator_path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


validator = _load_validator()


class TestExtractKeyWords(unittest.TestCase):
    def setUp(self):
        self.validator = validator.CounterArgumentValidator()

    def test_elision_apostrophe_droite(self):
        # Avant le correctif : ['lhomme', 'mortel'].
        self.assertEqual(
            self.validator._extract_key_words("L'homme est mortel"),
            ["homme", "mortel"],
        )

    def test_elision_d_accord(self):
        # Avant le correctif : ['daccord'].
        self.assertEqual(
            self.validator._extract_key_words("d'accord"), ["accord"]
        )

    def test_elision_apostrophe_typographique(self):
        # Avant le correctif : ['lhomme'].
        self.assertEqual(
            self.validator._extract_key_words("l’homme"), ["homme"]
        )

    def test_trait_d_union(self):
        # Avant le correctif : ['peutêtre'] ; « être » est un mot vide.
        self.assertEqual(
            self.validator._extract_key_words("peut-être"), ["peut"]
        )

    def test_ponctuation_collee_aux_mots(self):
        self.assertEqual(
            self.validator._extract_key_words("mortel, fragile."),
            ["mortel", "fragile"],
        )

    def test_mots_vides_et_mots_courts_inchanges(self):
        self.assertEqual(
            self.validator._extract_key_words("le chat et le chien"),
            ["chat", "chien"],
        )

    def test_texte_sans_mot_cle(self):
        self.assertEqual(self.validator._extract_key_words("!!! ..."), [])
        self.assertEqual(self.validator._extract_key_words(""), [])


class TestCheckLogicalCoherence(unittest.TestCase):
    def setUp(self):
        self.validator = validator.CounterArgumentValidator()

    def test_coherence_avec_elision_dans_la_premisse(self):
        # Avant le correctif : False (« lhomme » != « homme »).
        self.assertTrue(
            self.validator.check_logical_coherence(
                ["L'homme est mortel"], "homme"
            )
        )

    def test_coherence_avec_trait_d_union(self):
        # Avant le correctif : False (« peutêtre » != « peut »).
        self.assertTrue(
            self.validator.check_logical_coherence(
                ["Il peut-être venir"], "peut"
            )
        )

    def test_incoherence_sans_mot_commun(self):
        self.assertFalse(
            self.validator.check_logical_coherence(
                ["Socrate est mortel"], "les chats dorment"
            )
        )

    def test_premisses_ou_conclusion_vides(self):
        self.assertFalse(
            self.validator.check_logical_coherence([], "homme")
        )
        self.assertFalse(
            self.validator.check_logical_coherence(["L'homme est mortel"], "")
        )


if __name__ == "__main__":
    unittest.main()
