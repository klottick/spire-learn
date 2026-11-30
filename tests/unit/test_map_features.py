"""Public map path summaries on synthetic graphs."""

from math import log2
import unittest

from spire_learn.neural.map_features import MAP_EXTRA, subtree_summary


class MapFeaturesTests(unittest.TestCase):
    def test_subtree_summary_small_map(self):
        nodes = [
            {"row": 0, "kind": "monster", "revealed": 1},
            {"row": 1, "kind": "elite", "revealed": 1, "burning": 1},
            {"row": 2, "kind": "question", "visited": 0, "resolved_room": "shop", "encounter": "cultist"},
            {"row": 3, "kind": "boss", "revealed": 1},
        ]
        edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
        summary = subtree_summary(nodes, edges, 0)
        self.assertEqual(len(summary), MAP_EXTRA)
        self.assertEqual(summary, (0.1, 0.1, 0, 0.1, 0, 0, 0, 0, 0, 0.1, 0, 0, 1, log2(3) / 10))
        nodes[2].update(resolved_room="elite", encounter="gremlin_nob")
        self.assertEqual(subtree_summary(nodes, edges, 0), summary)
