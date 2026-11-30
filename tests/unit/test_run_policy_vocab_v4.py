import unittest

from spire_learn.neural.run_policy_features import FeatureVocab, V3FeatureVocab, extend_vocab
from spire_learn.neural.run_record import OPTION_KINDS, STAGE2_TYPES, V3_TYPES


class V4VocabTests(unittest.TestCase):
    def test_vocab_extension_keeps_ids(self):
        old = V3FeatureVocab(("z", "a"), ("slime_boss", "boss_unknown"))
        grown = extend_vocab(old, iter(("a", "b", "b")), OPTION_KINDS, STAGE2_TYPES)
        self.assertEqual(grown.names, ("z", "a", "b"))
        self.assertEqual(grown.kinds, OPTION_KINDS)
        self.assertEqual(grown.types, V3_TYPES + STAGE2_TYPES)
        for table, index in (("names", "name_id"), ("bosses", "boss_id"),
                             ("kinds", "kind_id"), ("types", "type_id")):
            for entry in getattr(old, table):
                self.assertEqual(getattr(old, index)(entry), getattr(grown, index)(entry))
        for vocab, schema, width in ((old, "spire-learn-run-policy-vocab-v2", 6),
                                     (grown, "spire-learn-run-policy-vocab-v3", 22)):
            self.assertEqual(vocab.to_json()["schema"], schema)
            loaded = FeatureVocab.from_json(vocab.to_json())
            self.assertEqual(loaded.to_json(), vocab.to_json())
            self.assertEqual(loaded.extra_features, width)
        bad = grown.to_json()
        bad["types"].append(bad["types"][0])
        with self.assertRaises(ValueError):
            FeatureVocab.from_json(bad)
