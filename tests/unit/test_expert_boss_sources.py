"""Boss-source counts for a synthetic expert decision dataset."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tests.unit.test_seed_bosses import CHARACTERS, _run, _verified


class ExpertBossSourcesTest(unittest.TestCase):
    def test_boss_source_counts(self):
        from scripts.neural import expert_boss_sources_entry as entry
        from spire_learn.neural import expert_decisions as ed
        from spire_learn.neural import seed_bosses as sb

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "expert-v2"
            dataset.mkdir()
            inputs = {}
            expected = {}
            for index, (log_character, character) in enumerate(zip(CHARACTERS, sb.CHARACTERS)):
                logged = _run(3 * index + 1, None, log_character, {1: "Hexaghost"})
                derived = _verified(3 * index + 2, 31337, log_character, acts=())
                unknown = _run(3 * index + 3, None, log_character)
                bosses = ("hexaghost", ed._encounter_map()[sb.derived_bosses(31337)[0]], "boss_unknown")
                for run in (logged, derived, unknown):
                    path = root / f"{run['timestamp']}.json"
                    path.write_text(json.dumps(run))
                    inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
                with (dataset / f"{character}.jsonl").open("w") as rows:
                    for run, boss in zip((logged, derived, unknown), bosses):
                        rows.write(json.dumps({"run_id": str(run["timestamp"]), "character": character,
                                               "state": {"act": 1, "boss": boss}}) + "\n")
                expected[character] = {"logged": 1, "derived": 1, "unknown": 1}
            (dataset / "coverage.json").write_text(json.dumps({"inputs": inputs}))
            out = root / "counts.json"
            self.assertEqual(entry.main(["--dataset", str(dataset), "--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text()), expected)
