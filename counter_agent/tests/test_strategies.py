"""Tests de régression pour counter_agent/agent/strategies.py.

La sélection de stratégie plantait dans les cas les plus courants :

- ``suggest_strategy`` retournait ``RhetoricalStrategy.COUNTER_EXAMPLE``,
  qui n'existe pas (COUNTER_EXAMPLE est un CounterArgumentType) :
  AttributeError dès que le contenu contenait « tous » ou « chaque ».
- ``get_best_strategy`` triait les candidats sur
  ``self.strategies[s]['effectiveness']``, alors que ``self.strategies``
  associe chaque stratégie à une méthode : TypeError pour les 4 types
  de contre-argument ayant plusieurs candidats.

Lançable directement (``python3 counter_agent/tests/test_strategies.py``)
et collectable par pytest. Aucun appel LLM/réseau : on charge les vrais
modules ``definitions`` et ``strategies`` depuis leurs fichiers, sans
exécuter le ``__init__`` de ``counter_agent`` (qui tire l'agent complet).
"""

import importlib
import sys
import types
import unittest
from pathlib import Path

_COUNTER_AGENT_DIR = Path(__file__).resolve().parent.parent


def _load_strategies():
    # Paquets factices pointant sur les vrais dossiers, pour que
    # l'import relatif ``from .definitions import ...`` de strategies.py
    # charge le vrai definitions.py sans exécuter counter_agent/__init__.py.
    for name, path in (
        ("counter_agent", _COUNTER_AGENT_DIR),
        ("counter_agent.agent", _COUNTER_AGENT_DIR / "agent"),
    ):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(path)]
            sys.modules[name] = package
    definitions = importlib.import_module("counter_agent.agent.definitions")
    strategies = importlib.import_module("counter_agent.agent.strategies")
    return definitions, strategies


definitions, strategies = _load_strategies()
Argument = definitions.Argument
CounterArgumentType = definitions.CounterArgumentType
RhetoricalStrategy = definitions.RhetoricalStrategy


def _argument(content="Socrate est mortel"):
    return Argument(
        content=content,
        premises=["Socrate est un homme"],
        conclusion="Socrate est mortel",
        argument_type="deductive",
        confidence=0.9,
    )


class TestSuggestStrategy(unittest.TestCase):
    def setUp(self):
        self.strategies = strategies.RhetoricalStrategies()

    def test_generalisation_tous(self):
        # Avant le correctif : AttributeError (COUNTER_EXAMPLE inexistant
        # dans RhetoricalStrategy).
        self.assertEqual(
            self.strategies.suggest_strategy(
                "deductive", "Tous les chats dorment le jour"
            ),
            RhetoricalStrategy.ANALOGICAL_COUNTER,
        )

    def test_generalisation_chaque(self):
        self.assertEqual(
            self.strategies.suggest_strategy(
                "inductive", "Chaque étudiant réussit cet examen"
            ),
            RhetoricalStrategy.ANALOGICAL_COUNTER,
        )

    def test_statistiques_inchange(self):
        self.assertEqual(
            self.strategies.suggest_strategy(
                "inductive", "Les statistiques montrent une hausse"
            ),
            RhetoricalStrategy.STATISTICAL_EVIDENCE,
        )
        self.assertEqual(
            self.strategies.suggest_strategy(
                "inductive", "Les données sont claires"
            ),
            RhetoricalStrategy.STATISTICAL_EVIDENCE,
        )

    def test_statistiques_prioritaires_sur_generalisation(self):
        # Ordre d'origine conservé : le test « statistique/données »
        # passe avant le test « tous/chaque ».
        self.assertEqual(
            self.strategies.suggest_strategy(
                "inductive", "Tous les chiffres des statistiques le montrent"
            ),
            RhetoricalStrategy.STATISTICAL_EVIDENCE,
        )

    def test_types_argument_inchanges(self):
        self.assertEqual(
            self.strategies.suggest_strategy("deductive", "Donc il pleut"),
            RhetoricalStrategy.REDUCTIO_AD_ABSURDUM,
        )
        self.assertEqual(
            self.strategies.suggest_strategy("inductive", "Il pleut souvent"),
            RhetoricalStrategy.AUTHORITY_APPEAL,
        )
        self.assertEqual(
            self.strategies.suggest_strategy("abductive", "Le sol est mouillé"),
            RhetoricalStrategy.ANALOGICAL_COUNTER,
        )

    def test_defaut_socratique(self):
        self.assertEqual(
            self.strategies.suggest_strategy("autre", "Il fait beau"),
            RhetoricalStrategy.SOCRATIC_QUESTIONING,
        )


class TestGetBestStrategy(unittest.TestCase):
    def setUp(self):
        self.strategies = strategies.RhetoricalStrategies()

    def test_chaque_type_retourne_une_strategie(self):
        # Avant le correctif : TypeError (« method object is not
        # subscriptable ») pour les 4 types à plusieurs candidats.
        expected = {
            CounterArgumentType.DIRECT_REFUTATION: (
                RhetoricalStrategy.STATISTICAL_EVIDENCE
            ),
            CounterArgumentType.COUNTER_EXAMPLE: (
                RhetoricalStrategy.ANALOGICAL_COUNTER
            ),
            CounterArgumentType.ALTERNATIVE_EXPLANATION: (
                RhetoricalStrategy.ANALOGICAL_COUNTER
            ),
            CounterArgumentType.PREMISE_CHALLENGE: (
                RhetoricalStrategy.SOCRATIC_QUESTIONING
            ),
            CounterArgumentType.REDUCTIO_AD_ABSURDUM: (
                RhetoricalStrategy.REDUCTIO_AD_ABSURDUM
            ),
        }
        for counter_type, strategy in expected.items():
            with self.subTest(counter_type=counter_type):
                result = self.strategies.get_best_strategy(
                    _argument(), counter_type
                )
                self.assertIsInstance(result, RhetoricalStrategy)
                self.assertEqual(result, strategy)

    def test_type_inconnu_retombe_sur_socratique(self):
        self.assertEqual(
            self.strategies.get_best_strategy(_argument(), None),
            RhetoricalStrategy.SOCRATIC_QUESTIONING,
        )


if __name__ == "__main__":
    unittest.main()
