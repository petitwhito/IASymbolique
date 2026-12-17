"""
Tests pour ArgumentParser (counter_agent/agent/parser.py).

Régression couverte : sur « A car B » / « A parce que B », le parseur
retournait la phrase entière comme prémisse ET comme conclusion.

Les modules réels parser.py et definitions.py sont chargés directement
depuis leurs fichiers : importer le package counter_agent passerait par
ses __init__, qui tirent l'agent complet (LLM, logique, évaluation),
inutile ici. Aucun stub : seul un namespace de package vide est créé
pour satisfaire l'import relatif `from .definitions import ...`.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path


def _load_parser_module():
    agent_dir = Path(__file__).resolve().parent.parent / "agent"
    package_name = "counter_agent_agent_under_test"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(agent_dir)]
        sys.modules[package_name] = package
        for name in ("definitions", "parser"):
            spec = importlib.util.spec_from_file_location(
                f"{package_name}.{name}", agent_dir / f"{name}.py"
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[f"{package_name}.{name}"] = module
            spec.loader.exec_module(module)
    return sys.modules[f"{package_name}.parser"]


ArgumentParser = _load_parser_module().ArgumentParser


class TestArgumentParserMarkers(unittest.TestCase):
    def setUp(self):
        self.parser = ArgumentParser()

    def test_car_decoupe_premisse_et_conclusion(self):
        argument = self.parser.parse_argument(
            "Socrate est mortel car Socrate est un homme"
        )
        self.assertEqual(argument.premises, ["Socrate est un homme"])
        self.assertEqual(argument.conclusion, "Socrate est mortel")

    def test_parce_que_decoupe_premisse_et_conclusion(self):
        argument = self.parser.parse_argument(
            "Socrate est mortel parce que Socrate est un homme"
        )
        self.assertEqual(argument.premises, ["Socrate est un homme"])
        self.assertEqual(argument.conclusion, "Socrate est mortel")

    def test_car_au_milieu_de_plusieurs_phrases(self):
        argument = self.parser.parse_argument(
            "Tous les hommes sont mortels. "
            "Socrate est mortel car Socrate est un homme. "
            "C'est connu."
        )
        self.assertEqual(argument.premises, ["Socrate est un homme"])
        self.assertEqual(argument.conclusion, "Socrate est mortel")

    def test_casse_d_origine_preservee(self):
        argument = self.parser.parse_argument(
            "Marie est fatiguée car elle rentre de Paris"
        )
        self.assertEqual(argument.premises, ["elle rentre de Paris"])
        self.assertEqual(argument.conclusion, "Marie est fatiguée")

    def test_donc_en_debut_de_phrase_inchange(self):
        # Comportement déjà correct avant le correctif, à conserver.
        argument = self.parser.parse_argument(
            "Socrate est un homme. Donc Socrate est mortel."
        )
        self.assertEqual(argument.premises, ["Socrate est un homme"])
        self.assertEqual(argument.conclusion, "Donc Socrate est mortel")

    def test_donc_dans_la_meme_phrase(self):
        argument = self.parser.parse_argument(
            "Il pleut donc le sol est mouillé"
        )
        self.assertEqual(argument.premises, ["Il pleut"])
        self.assertEqual(argument.conclusion, "le sol est mouillé")

    def test_sans_marqueur_plusieurs_phrases_inchange(self):
        argument = self.parser.parse_argument(
            "Tous les hommes sont mortels. Socrate est un homme."
        )
        self.assertEqual(argument.premises, ["Tous les hommes sont mortels"])
        self.assertEqual(argument.conclusion, "Socrate est un homme")

    def test_carte_ne_declenche_pas_le_marqueur_car(self):
        texte = "La carte routière est utile pour voyager"
        argument = self.parser.parse_argument(texte)
        # Pas de découpe sur le « car » de « carte » : le texte reste
        # entier en conclusion, prémisse implicite (repli existant).
        self.assertEqual(argument.conclusion, texte)
        self.assertEqual(argument.premises, [f"Prémisse implicite: {texte}"])

    def test_comment_ne_declenche_pas_le_marqueur_comme(self):
        texte = "Comment Socrate peut-il être mortel"
        argument = self.parser.parse_argument(texte)
        self.assertEqual(argument.conclusion, texte)
        self.assertNotIn("ment Socrate peut-il être mortel", argument.premises)

    def test_invariant_premisse_differente_de_la_conclusion(self):
        cas = [
            "Socrate est mortel car Socrate est un homme",
            "Socrate est mortel parce que Socrate est un homme",
            "Socrate est un homme. Donc Socrate est mortel.",
            "Il pleut donc le sol est mouillé",
            "Tous les hommes sont mortels. Socrate est un homme.",
            "La carte routière est utile pour voyager",
            "Il pleut car il pleut",
            "Il pleut, il pleut",
            "Le ciel est bleu",
        ]
        for texte in cas:
            with self.subTest(texte=texte):
                argument = self.parser.parse_argument(texte)
                self.assertTrue(argument.premises)
                self.assertTrue(argument.conclusion)
                for premise in argument.premises:
                    self.assertNotEqual(
                        premise.lower(), argument.conclusion.lower()
                    )


if __name__ == "__main__":
    unittest.main()
