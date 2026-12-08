"""``boss_rows_check``: round-0 provenance, the live act-boss mapping and the TRAINED/UNTRAINED/STOP verdict.

Everything here is stdlib only: the policy (vocabulary and ``bosses.weight``) comes from an injected reader, so no test
needs torch except the one gated test of the real weight read.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from scripts.neural import boss_rows_check as check
from scripts.neural import repin_determinism as det
from spire_learn.neural.run_policy_features import UNKNOWN_ID, FeatureVocab

ROOT = Path(__file__).resolve().parents[2]
EPOCH = "gym-1.2.9"
POLICY_SHA = "ab" * 32
BOSSES = ("boss_unknown", "bronze_automaton", "champ", "collector", "hexaghost")
VOCAB = FeatureVocab(("strike",), BOSSES)
EMBED = 3


def record(act: int, boss: str) -> dict:
    return {"character": "ironclad", "ascension": 20, "act": act, "floor": 17 * (act - 1) + 1, "hp": 50,
            "max_hp": 80, "gold": 99, "deck": [["strike", 0, 0]], "relics": ["burning_blood"], "potions": [None],
            "keys": [False, False, False], "relic_counters": [], "boss": boss}


OPTIONS = [{"kind": "card", "ident": "strike", "upgrades": 0, "extra": []},
           {"kind": "skip", "ident": "skip", "upgrades": 0, "extra": []}]


def expert_row(split: str, act: int, boss: str, *, kind: str = "card_reward") -> str:
    return json.dumps({"run_id": "1", "character": "ironclad", "split": split, "type": kind, "floor": 1,
                       "state": record(act, boss), "options": OPTIONS, "chosen": 0, "run_floor_reached": 30,
                       "run_victory": False, "tags": []}) + "\n"


def write_expert(directory: Path, counts: dict) -> Path:
    """``counts`` maps ``(split, act, boss)`` to a number of rows."""
    path = directory / "expert.jsonl"
    path.write_text("".join(expert_row(split, act, boss) * n for (split, act, boss), n in counts.items()))
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_round0(directory: Path, expert: Path, *, expert_sha: str | None = None) -> tuple[Path, str]:
    path = directory / "summary.json"
    path.write_text(json.dumps({
        "architecture": "run-policy-arch-v4", "status": "complete",
        "hashes": {"expert_dataset_sha256": sha(expert) if expert_sha is None else expert_sha},
        "provenance": {"expert": str(expert), "round": 0},
    }))
    return path, sha(path)


def run_spec(act_bosses: dict, decisions, *, act_reached: int | None = None, censor: str | None = None,
             virtual: int = 0) -> dict:
    """One run: its public ``act_bosses``, its policy rows as ``(act, record boss)`` pairs, an optional censor reason
    and how many of its last rows are virtual Emerald skips (each written just before a scored row of its number)."""
    acts = [act for act, _ in decisions]
    return {"act_bosses": act_bosses, "decisions": list(decisions), "censor": censor, "virtual": virtual,
            "act_reached": act_reached if act_reached is not None else max(acts, default=1)}


def write_chunk(directory: Path, first: int, runs, *, policy_sha: str = POLICY_SHA, epoch: str = EPOCH) -> Path:
    """A ``full_run_entry`` stage-2 chunk that passes the shared chunk reader's ownership and completeness checks."""
    directory.mkdir(parents=True)
    run_rows, policy_rows = [], []
    for offset, spec in enumerate(runs):
        index = first + offset
        run_id = f"run-{index:03d}"
        decisions, virtual = spec["decisions"], spec["virtual"]
        scored = len(decisions) - virtual
        rules = {"policy:map": scored, "policy:emerald_reward": virtual}
        run_rows.append({"index": index, "seed": 1000 + index, "run_id": run_id, "fights": 0,
                         "decisions": scored, "noncombat_decisions": scored, "mechanical": 0,
                         "heuristic_rules": {rule: n for rule, n in rules.items() if n},
                         "act_reached": spec["act_reached"], "act_bosses": spec["act_bosses"],
                         "censored": spec["censor"] is not None, "censor_reason": spec["censor"]})
        base = {"partition": "train", "round": 40, "sampled": True, "logp": -0.1, "return_before": 0.0,
                "policy_summary_sha256": policy_sha}
        for number, (act, boss) in enumerate(decisions[:scored]):
            if number >= scored - virtual:  # a virtual Emerald skip just before this scored row
                emerald, skip = decisions[scored + number - (scored - virtual)]
                policy_rows.append({**base, "run": run_id, "decision": number, "rule": "policy:emerald_reward",
                                    "type": "emerald_reward", "virtual": True, "chosen": 1,
                                    "options": [{"kind": "key", "ident": "emerald", "upgrades": 0, "extra": []},
                                                {"kind": "skip", "ident": "skip", "upgrades": 0, "extra": []}],
                                    "record": record(emerald, skip)})
            policy_rows.append({**base, "run": run_id, "decision": number, "rule": "policy:map", "type": "map",
                                "options": OPTIONS, "chosen": 0, "record": record(act, boss)})
    summary = {"schema": "spire-learn-full-run-v1",
               "provenance": {"rules_epoch": epoch, "runs": [first, len(runs)],
                              "run_seeds": [row["seed"] for row in run_rows],
                              "stage2": {"policy_summary_sha256": policy_sha, "round": 40, "sample": True}},
               "aggregates": {"runs": len(runs)}}
    (directory / "summary.json").write_text(json.dumps(summary))
    (directory / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in run_rows))
    (directory / "fights.jsonl").write_text("")
    (directory / "policy_decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in policy_rows))
    return directory


def good_runs() -> list[dict]:
    return [
        run_spec({"1": "hexaghost", "2": "champ"}, [(1, "hexaghost"), (2, "champ"), (2, "champ")]),
        run_spec({"1": "hexaghost", "2": "collector"}, [(1, "hexaghost"), (2, "collector")]),
        run_spec({"1": "hexaghost", "2": "bronze_automaton"}, [(2, "bronze_automaton")]),
        run_spec({"1": "hexaghost"}, [(1, "hexaghost")]),  # died in Act 1: no Act 2 assignment needed
    ]


def weights(vocab: FeatureVocab = VOCAB) -> list[list[float]]:
    rows = [[float(index), 0.0, 0.0] for index in range(vocab.sizes["bosses"])]
    rows[1] = [0.0] * EMBED  # padding
    return rows


class Fixture:
    def __init__(self, test: unittest.TestCase):
        directory = tempfile.TemporaryDirectory()
        test.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def round0(self, counts: dict) -> tuple[Path, str]:
        expert_dir = self.root / "expert"
        expert_dir.mkdir()
        expert = write_expert(expert_dir, counts)
        return write_round0(self.root, expert)

    def chunks(self, *groups) -> list[Path]:
        paths, first = [], 0
        for position, runs in enumerate(groups):
            paths.append(write_chunk(self.root / f"chunk-{position}" / "run", first, runs))
            first += len(runs)
        return paths


TRAINED_COUNTS = {("train", 2, "champ"): 2266, ("train", 2, "collector"): 2499,
                  ("train", 2, "bronze_automaton"): 7}


class ExpertRowsTests(unittest.TestCase):
    def test_only_act2_train_rows_counted(self):
        fixture = Fixture(self)
        summary, digest = fixture.round0({
            ("train", 2, "champ"): 3, ("train", 2, "collector"): 4, ("train", 2, "boss_unknown"): 1,
            ("train", 1, "champ"): 5, ("train", 3, "collector"): 6,
            ("selection", 2, "champ"): 7, ("final", 2, "collector"): 8,
        })
        self.assertEqual(check.expert_rows(summary, digest), {"champ": 3, "collector": 4, "boss_unknown": 1})

    def test_stop_on_round0_sha_mismatch(self):
        fixture = Fixture(self)
        summary, digest = fixture.round0(TRAINED_COUNTS)
        with self.assertRaises(check.CheckStop) as caught:
            check.expert_rows(summary, "0" * 64)
        self.assertEqual(caught.exception.reason, "provenance")
        with self.assertRaises(check.CheckStop):
            check.expert_rows(fixture.root / "absent.json", digest)
        # The default anchor is the plan's R0SHA, which a fixture summary is not.
        with self.assertRaises(check.CheckStop):
            check.expert_rows(summary)

    def test_stop_on_expert_sha_mismatch(self):
        fixture = Fixture(self)
        expert = write_expert(fixture.root, TRAINED_COUNTS)
        summary, digest = write_round0(fixture.root, expert, expert_sha="1" * 64)
        with self.assertRaises(check.CheckStop) as caught:
            check.expert_rows(summary, digest)
        self.assertEqual(caught.exception.reason, "provenance")
        other = fixture.root / "other"
        other.mkdir()
        missing, missing_digest = write_round0(other, fixture.root / "absent.jsonl", expert_sha=sha(expert))
        with self.assertRaises(check.CheckStop):
            check.expert_rows(missing, missing_digest)
        # The dataset is hashed again after it is read: a change while reading is a STOP.
        good = fixture.root / "good"
        good.mkdir()
        good_summary, good_digest = write_round0(good, expert)
        with mock.patch.object(check, "sha256_file", side_effect=[sha(expert), "2" * 64]):
            with self.assertRaises(check.CheckStop) as caught:
                check.expert_rows(good_summary, good_digest)
        self.assertIn("changed", str(caught.exception))
        relative = fixture.root / "relative"
        relative.mkdir()
        (relative / "summary.json").write_text(json.dumps({
            "hashes": {"expert_dataset_sha256": sha(expert)}, "provenance": {"expert": "expert.jsonl"}}))
        with self.assertRaises(check.CheckStop):
            check.expert_rows(relative / "summary.json", sha(relative / "summary.json"))


class LiveMappingTests(unittest.TestCase):
    def test_counts_and_encoded_ids(self):
        fixture = Fixture(self)
        chunks = fixture.chunks(good_runs()[:2], good_runs()[2:])
        live = check.live_mapping(chunks, VOCAB, policy_sha256=POLICY_SHA, expected_epoch=EPOCH)
        self.assertEqual(live, {
            "champ": {"rows": 2, "ids": {VOCAB.boss_id("champ")}},
            "collector": {"rows": 1, "ids": {VOCAB.boss_id("collector")}},
            "bronze_automaton": {"rows": 1, "ids": {VOCAB.boss_id("bronze_automaton")}},
        })

    def test_stop_on_record_vs_public_assignment_mismatch(self):
        cases = {
            "other boss": run_spec({"1": "hexaghost", "2": "champ"}, [(2, "collector")]),
            "no Act 2 assignment": run_spec({"1": "hexaghost"}, [(2, "champ")]),
            "not reached": run_spec({"1": "hexaghost", "2": "champ"}, [(2, "champ")], act_reached=1),
        }
        for label, bad in cases.items():
            with self.subTest(label):
                fixture = Fixture(self)
                chunks = fixture.chunks([*good_runs(), bad])
                with self.assertRaises(check.CheckStop) as caught:
                    check.live_mapping(chunks, VOCAB)
                self.assertEqual(caught.exception.reason, "mapping")

    def test_stop_on_other_policy_or_epoch(self):
        fixture = Fixture(self)
        chunks = fixture.chunks(good_runs())
        with self.assertRaises(check.CheckStop) as caught:
            check.live_mapping(chunks, VOCAB, policy_sha256="cd" * 32)
        self.assertEqual(caught.exception.reason, "rollouts")
        with self.assertRaises(check.CheckStop):
            check.live_mapping(chunks, VOCAB, expected_epoch="gym-1.2.4")

    def test_stop_on_unreadable_rollouts(self):
        fixture = Fixture(self)
        chunk, = fixture.chunks(good_runs())
        with self.assertRaises(check.CheckStop) as caught:
            check.live_mapping([chunk, fixture.root / "absent"], VOCAB)
        self.assertEqual(caught.exception.reason, "rollouts")
        (chunk / "policy_decisions.jsonl").write_text("")  # rows the runs record are missing
        with self.assertRaises(check.CheckStop):
            check.live_mapping([chunk], VOCAB)


def live_for(vocab: FeatureVocab, **rows: int) -> dict:
    return {boss: {"rows": n, "ids": {vocab.boss_id(boss)}} for boss, n in rows.items()}


class VerdictTests(unittest.TestCase):
    def test_trained(self):
        fixture = Fixture(self)
        summary, digest = fixture.round0(TRAINED_COUNTS)
        expert = check.expert_rows(summary, digest)
        self.assertEqual(expert["champ"], 2266)
        self.assertEqual(expert["collector"], 2499)
        live = check.live_mapping(fixture.chunks(good_runs()), VOCAB)
        result = check.verdict(expert, live, VOCAB)
        self.assertEqual(result["verdict"], "TRAINED")
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["checked"]["champ"],
                         {"id": VOCAB.boss_id("champ"), "expert_train_rows": 2266, "live_rows": 2})
        self.assertEqual(result["checked"]["collector"],
                         {"id": VOCAB.boss_id("collector"), "expert_train_rows": 2499, "live_rows": 1})

    def test_untrained_below_min_rows(self):
        live = live_for(VOCAB, champ=5, collector=5, bronze_automaton=5)
        result = check.verdict({"champ": 99, "collector": 2499}, live, VOCAB)
        self.assertEqual(result["verdict"], "UNTRAINED")
        self.assertEqual(result["rows"], [{"boss": "champ", "id": VOCAB.boss_id("champ")}])
        result = check.verdict({"bronze_automaton": 2433}, live, VOCAB)
        self.assertEqual([row["boss"] for row in result["rows"]], ["champ", "collector"])
        self.assertEqual(check.verdict({"champ": 100, "collector": 100}, live, VOCAB)["verdict"], "TRAINED")
        self.assertEqual(check.verdict({"champ": 100, "collector": 100}, live, VOCAB, min_rows=101)["verdict"],
                         "UNTRAINED")

    def test_stop_on_unknown_encoded_id(self):
        # The real encoder on a vocabulary without the boss: every Champ row encodes to UNKNOWN_ID.
        fixture = Fixture(self)
        vocab = FeatureVocab(("strike",), ("boss_unknown", "bronze_automaton", "collector", "hexaghost"))
        live = check.live_mapping(fixture.chunks(good_runs()), vocab)
        self.assertEqual(live["champ"]["ids"], {UNKNOWN_ID})
        with self.assertRaises(check.CheckStop) as caught:
            check.verdict(TRAINED_COUNTS_BY_BOSS, live, vocab)
        self.assertEqual(caught.exception.reason, "mapping")
        cases = {
            "another boss's id": {"champ": {"rows": 3, "ids": {VOCAB.boss_id("collector")}}},
            "two ids": {"champ": {"rows": 3, "ids": {VOCAB.boss_id("champ"), UNKNOWN_ID}}},
            "unknown id on another Act 2 boss": {"bronze_automaton": {"rows": 3, "ids": {UNKNOWN_ID}}},
        }
        for label, change in cases.items():
            with self.subTest(label):
                with self.assertRaises(check.CheckStop) as caught:
                    check.verdict(TRAINED_COUNTS_BY_BOSS,
                                  {**live_for(VOCAB, champ=3, collector=3, bronze_automaton=3), **change}, VOCAB)
                self.assertEqual(caught.exception.reason, "mapping")

    def test_stop_on_boss_unknown_id(self):
        unknown = VOCAB.boss_id("boss_unknown")
        self.assertNotEqual(unknown, UNKNOWN_ID)
        for boss in ("champ", "collector", "bronze_automaton"):
            with self.subTest(boss):
                live = {**live_for(VOCAB, champ=3, collector=3, bronze_automaton=3),
                        boss: {"rows": 3, "ids": {unknown}}}
                with self.assertRaises(check.CheckStop) as caught:
                    check.verdict(TRAINED_COUNTS_BY_BOSS, live, VOCAB)
                self.assertEqual(caught.exception.reason, "mapping")
        # The real encoder sends a hidden-boss record to the boss_unknown row; such a public assignment is outside the
        # Act 2 roster, so the live mapping already stops on it (fix round 2).
        self.assertEqual(VOCAB.boss_id("boss_hidden"), unknown)
        fixture = Fixture(self)
        hidden = run_spec({"1": "hexaghost", "2": "boss_hidden"}, [(2, "boss_hidden")])
        with self.assertRaises(check.CheckStop) as caught:
            check.live_mapping(fixture.chunks([*good_runs(), hidden]), VOCAB)
        self.assertEqual(caught.exception.reason, "mapping")

    def test_stop_on_zero_coverage(self):
        for missing in ("champ", "collector"):
            with self.subTest(missing):
                live = live_for(VOCAB, champ=3, collector=3, bronze_automaton=3)
                del live[missing]
                with self.assertRaises(check.CheckStop) as caught:
                    check.verdict(TRAINED_COUNTS_BY_BOSS, live, VOCAB)
                self.assertEqual(caught.exception.reason, "coverage")
        live = {**live_for(VOCAB, champ=3, bronze_automaton=3), "collector": {"rows": 0, "ids": set()}}
        with self.assertRaises(check.CheckStop):
            check.verdict(TRAINED_COUNTS_BY_BOSS, live, VOCAB)


TRAINED_COUNTS_BY_BOSS = {"champ": 2266, "collector": 2499, "bronze_automaton": 2433}


class DistanceTests(unittest.TestCase):
    def test_distances_are_l2_to_the_three_reference_rows(self):
        rows = weights()
        distances = check.boss_distances(rows, VOCAB)
        champ = VOCAB.boss_id("champ")
        self.assertAlmostEqual(distances["champ"]["unknown_id"], float(champ))
        self.assertAlmostEqual(distances["champ"]["boss_unknown"], float(champ - VOCAB.boss_id("boss_unknown")))
        self.assertAlmostEqual(distances["collector"]["bronze_automaton"],
                               float(VOCAB.boss_id("collector") - VOCAB.boss_id("bronze_automaton")))
        vocab = FeatureVocab(("strike",), ("boss_unknown", "champ", "collector"))
        self.assertIsNone(check.boss_distances(weights(vocab), vocab)["champ"]["bronze_automaton"])

    def test_stop_on_a_malformed_table(self):
        with self.assertRaises(check.CheckStop):
            check.boss_distances(weights()[:-1], VOCAB)
        rows = weights()
        rows[VOCAB.boss_id("champ")][0] = math.nan
        with self.assertRaises(check.CheckStop):
            check.boss_distances(rows, VOCAB)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Fixture(self)
        self.policy = self.fixture.root / "policy"
        self.policy.mkdir()
        self.reads = []

    def reader(self, vocab: FeatureVocab = VOCAB):
        def read(policy_dir, policy_sha256, *, expected_epoch):
            self.reads.append((Path(policy_dir), policy_sha256, expected_epoch))
            return vocab, weights(vocab)
        return read

    def argv(self, summary: Path, chunks, out: Path, *, policy_sha: str = POLICY_SHA) -> list[str]:
        return ["--policy", str(self.policy), "--policy-sha", policy_sha, "--round0-summary", str(summary),
                "--rollouts", *map(str, chunks), "--out", str(out)]

    def main(self, argv, **kwargs) -> tuple[int, str]:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code = check.main(argv, **kwargs)
        return code, stderr.getvalue()

    def test_cli_exit_zero_for_both_verdicts(self):
        chunks = self.fixture.chunks(good_runs()[:2], good_runs()[2:])
        for label, counts, expected in (
                ("trained", TRAINED_COUNTS, "TRAINED"),
                ("untrained", {**TRAINED_COUNTS, ("train", 2, "collector"): 12}, "UNTRAINED")):
            with self.subTest(label):
                root = self.fixture.root / label
                root.mkdir()
                (root / "expert").mkdir()
                summary, digest = write_round0(root, write_expert(root / "expert", counts))
                out = root / "check.json"
                code, _ = self.main(self.argv(summary, chunks, out), policy_reader=self.reader(),
                                    round0_sha256=digest)
                self.assertEqual(code, 0)
                document = json.loads(out.read_text())
                self.assertEqual(document["verdict"], expected)
                self.assertEqual(document["schema"], check.SCHEMA)
                self.assertEqual(document["policy"]["summary_sha256"], POLICY_SHA)
                self.assertEqual(document["round0"]["summary_sha256"], digest)
                self.assertEqual(document["round0"]["expert_dataset_sha256"], sha(root / "expert" / "expert.jsonl"))
                self.assertEqual(document["rules_epoch"], EPOCH)
                self.assertEqual(document["live"]["champ"], {"rows": 2, "ids": [VOCAB.boss_id("champ")]})
                self.assertEqual(len(document["rollouts"]), 2)
                self.assertIn("champ", document["diagnostics"]["l2_distances"])
                if expected == "UNTRAINED":
                    self.assertEqual(document["rows"], [{"boss": "collector", "id": VOCAB.boss_id("collector")}])
                else:
                    self.assertEqual(document["rows"], [])
        self.assertEqual(self.reads[0], (self.policy, POLICY_SHA, EPOCH))

        # STOP: a record that disagrees with its run's public assignment exits 6 and writes nothing.
        bad = [write_chunk(self.fixture.root / "bad" / "run", 0,
                           [*good_runs(), run_spec({"2": "champ"}, [(2, "collector")])])]
        summary = self.fixture.root / "trained" / "summary.json"
        digest = sha(summary)
        out = self.fixture.root / "stop.json"
        code, stderr = self.main(self.argv(summary, bad, out), policy_reader=self.reader(), round0_sha256=digest)
        self.assertEqual(code, 6)
        self.assertIn("STOP", stderr)
        self.assertIn("mapping", stderr)
        self.assertFalse(out.exists())

        # STOP: a round-0 summary that is not the anchor (the production default R0SHA).
        code, _ = self.main(self.argv(summary, chunks, out), policy_reader=self.reader())
        self.assertEqual(code, 6)
        self.assertFalse(out.exists())

    def test_cli_stop_on_policy_identity(self):
        """The real reader verifies the policy summary SHA before anything loads (no torch is reached)."""
        (self.policy / "summary.json").write_text(json.dumps({"architecture": "run-policy-arch-v4",
                                                               "rules_epoch": EPOCH}))
        summary, digest = self.fixture.round0(TRAINED_COUNTS)
        chunks = self.fixture.chunks(good_runs())
        out = self.fixture.root / "check.json"
        code, stderr = self.main(self.argv(summary, chunks, out), round0_sha256=digest)
        self.assertEqual(code, 6)
        self.assertIn("policy", stderr)
        self.assertFalse(out.exists())
        self.assertNotIn("torch", sys.modules)

    def test_cli_stop_on_a_reader_failure(self):
        summary, digest = self.fixture.round0(TRAINED_COUNTS)
        chunks = self.fixture.chunks(good_runs())

        def refuse(policy_dir, policy_sha256, *, expected_epoch):
            raise ValueError("summary SHA-256 does not match")

        out = self.fixture.root / "check.json"
        code, _ = self.main(self.argv(summary, chunks, out), policy_reader=refuse, round0_sha256=digest)
        self.assertEqual(code, 6)
        self.assertFalse(out.exists())

    def test_cli_input_errors_exit_two(self):
        summary, digest = self.fixture.round0(TRAINED_COUNTS)
        chunks = self.fixture.chunks(good_runs())
        out = self.fixture.root / "check.json"
        for label, argv in (
                ("short sha", self.argv(summary, chunks, out, policy_sha="ab" * 31)),
                ("upper-case sha", self.argv(summary, chunks, out, policy_sha="AB" * 32)),
                ("no parent", self.argv(summary, chunks, self.fixture.root / "absent" / "check.json"))):
            with self.subTest(label):
                code, _ = self.main(argv, policy_reader=self.reader(), round0_sha256=digest)
                self.assertEqual(code, 2)
        with self.assertRaises(SystemExit) as caught:  # argparse's own usage error
            self.main(self.argv(summary, chunks, out)[2:], policy_reader=self.reader(), round0_sha256=digest)
        self.assertEqual(caught.exception.code, 2)
        out.write_text("{}")
        code, _ = self.main(self.argv(summary, chunks, out), policy_reader=self.reader(), round0_sha256=digest)
        self.assertEqual(code, 2)
        self.assertEqual(out.read_text(), "{}")
        self.assertEqual(self.reads, [])

    def test_build_parser_parses_the_production_command(self):
        parser = check.build_parser()
        chunks = [f"/a/full-run/gym-1.2.9/stage2-r40/chunk-{i}/run" for i in range(16)]
        args = parser.parse_args(["--policy", "/a/epoch-import/gym-1.2.9/stage2-policy", "--policy-sha",
                                  check.PSHA, "--round0-summary", "/a/run-decisions/s2-round0/train/summary.json",
                                  "--rollouts", *chunks, "--out", "/a/run-search-checks/boss-check/j/check.json"])
        self.assertEqual(args.policy, Path("/a/epoch-import/gym-1.2.9/stage2-policy"))
        self.assertEqual(args.policy_sha, check.PSHA)
        self.assertEqual(args.rollouts, list(map(Path, chunks)))
        self.assertEqual(args.out, Path("/a/run-search-checks/boss-check/j/check.json"))
        # No abbreviations: the supervisor's protected --policy-scope must never be read as --policy.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--pol", "/p", "--policy-sha", check.PSHA, "--round0-summary", "/s",
                               "--rollouts", "/r", "--out", "/o"])

    def test_import_does_not_import_torch(self):
        code = ("import sys; import scripts.neural.boss_rows_check as m; m.build_parser(); "
                "assert 'torch' not in sys.modules and 'numpy' not in sys.modules, 'torch imported'")
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True,
                       env={"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": "/usr/bin:/bin"})

    def test_constants(self):
        self.assertEqual(check.R0SHA, "dbb87369bcf2c99e94a548f36989454330a5102c107cac69039bf3cf999c269e")
        self.assertEqual(check.PSHA, "fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39")


def edit_jsonl(path: Path, edit) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        edit(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class SeedGuard(dict):
    """A JSON object that fails the test if a seed field is read."""

    FORBIDDEN = ("seed", "run_seeds")

    def _check(self, key):
        if key in self.FORBIDDEN:
            raise AssertionError(f"the boss check read {key!r}")

    def __getitem__(self, key):
        self._check(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._check(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._check(key)
        return super().__contains__(key)


GUARDED_JSON = types.SimpleNamespace(loads=lambda text: json.loads(text, object_hook=SeedGuard))


class FixRound1Tests(unittest.TestCase):
    """Review fix round 1: no seeds, malformed evidence, the Act 2 roster, fault censors, one byte snapshot, output."""

    def setUp(self):
        self.fixture = Fixture(self)
        self.policy = self.fixture.root / "policy"
        self.policy.mkdir()
        self.summary, self.digest = self.fixture.round0(TRAINED_COUNTS)

    def reader(self, policy_dir, policy_sha256, *, expected_epoch):
        return VOCAB, weights()

    def main(self, chunks, out: Path) -> int:
        argv = ["--policy", str(self.policy), "--policy-sha", POLICY_SHA, "--round0-summary", str(self.summary),
                "--rollouts", *map(str, chunks), "--out", str(out)]
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            return check.main(argv, policy_reader=self.reader, round0_sha256=self.digest)

    # 1. No seeds.
    def test_seeds_are_never_read(self):
        chunks = self.fixture.chunks(good_runs()[:2], good_runs()[2:])
        with mock.patch.object(det, "json", GUARDED_JSON):
            live = check.live_mapping(chunks, VOCAB, policy_sha256=POLICY_SHA, expected_epoch=EPOCH)
            self.assertEqual(live["champ"]["rows"], 2)
            out = self.fixture.root / "check.json"
            self.assertEqual(self.main(chunks, out), 0)
            # The guard works: the shared reader's own seeded mode does read them.
            with self.assertRaisesRegex(AssertionError, "seed"):
                det.load_arm("rollout", chunks)
        self.assertEqual(json.loads(out.read_text())["verdict"], "TRAINED")
        # A seed field that disagrees with anything is irrelevant to the check.
        chunk = chunks[0]
        edit_jsonl(chunk / "runs.jsonl", lambda row: row.update(seed="not a seed"))
        summary = json.loads((chunk / "summary.json").read_text())
        summary["provenance"].pop("run_seeds")
        (chunk / "summary.json").write_text(json.dumps(summary))
        self.assertEqual(self.main(chunks, self.fixture.root / "again.json"), 0)

    # 2. Malformed evidence is a STOP (6) with nothing written.
    def test_malformed_evidence_is_a_stop(self):
        def summary_array(chunk):
            (chunk / "summary.json").write_text("[]")

        def stage2_string(chunk):
            summary = json.loads((chunk / "summary.json").read_text())
            summary["provenance"]["stage2"] = "stage2"
            (chunk / "summary.json").write_text(json.dumps(summary))

        def act_reached_string(chunk):
            edit_jsonl(chunk / "runs.jsonl", lambda row: row.update(act_reached="2"))

        def option_kind_list(chunk):
            edit_jsonl(chunk / "policy_decisions.jsonl",
                       lambda row: row["options"][0].update(kind=["card"]))

        def record_string(chunk):
            edit_jsonl(chunk / "policy_decisions.jsonl", lambda row: row.update(record="record"))

        def act_bosses_list(chunk):
            edit_jsonl(chunk / "runs.jsonl", lambda row: row.update(act_bosses=["champ"]))

        def censored_string(chunk):
            edit_jsonl(chunk / "runs.jsonl", lambda row: row.update(censored="no"))

        def row_array(chunk):
            (chunk / "runs.jsonl").write_text("[]\n" * 4)

        for edit in (summary_array, stage2_string, act_reached_string, option_kind_list, record_string,
                     act_bosses_list, censored_string, row_array):
            with self.subTest(edit.__name__):
                root = self.fixture.root / edit.__name__
                chunk = write_chunk(root / "run", 0, good_runs())
                edit(chunk)
                out = root / "check.json"
                self.assertEqual(self.main([chunk], out), 6)
                self.assertFalse(out.exists())

    # 3. The Act 2 roster.
    def test_stop_on_missing_automaton(self):
        runs = [run for run in good_runs() if run["act_bosses"].get("2") != "bronze_automaton"]
        live = check.live_mapping(self.fixture.chunks(runs), VOCAB)
        self.assertNotIn("bronze_automaton", live)
        with self.assertRaises(check.CheckStop) as caught:
            check.verdict(TRAINED_COUNTS_BY_BOSS, live, VOCAB)
        self.assertEqual(caught.exception.reason, "coverage")
        self.assertEqual(check.ACT2_BOSSES, ("champ", "bronze_automaton", "collector"))

    def test_stop_on_foreign_act2_assignment(self):
        foreign = run_spec({"1": "slime_boss", "2": "hexaghost"}, [(2, "hexaghost")])
        with self.assertRaises(check.CheckStop) as caught:
            check.live_mapping(self.fixture.chunks([*good_runs(), foreign]), VOCAB)
        self.assertEqual(caught.exception.reason, "mapping")
        # The verdict refuses a foreign boss in the live rows on its own, too.
        live = {**live_for(VOCAB, champ=3, collector=3, bronze_automaton=3), "hexaghost": {
            "rows": 1, "ids": {VOCAB.boss_id("hexaghost")}}}
        with self.assertRaises(check.CheckStop) as caught:
            check.verdict(TRAINED_COUNTS_BY_BOSS, live, VOCAB)
        self.assertEqual(caught.exception.reason, "mapping")

    def test_verdict_reports_roster_coverage(self):
        live = live_for(VOCAB, champ=3, collector=4, bronze_automaton=5)
        result = check.verdict(TRAINED_COUNTS_BY_BOSS, live, VOCAB)
        self.assertEqual(result["coverage"]["bronze_automaton"],
                         {"id": VOCAB.boss_id("bronze_automaton"), "live_rows": 5})
        self.assertEqual(set(result["checked"]), {"champ", "collector"})

    # 4. Fault censors.
    def test_stop_on_fault_censor(self):
        for reason in ("capacity", "issued_combat_cards"):
            with self.subTest(reason):
                root = self.fixture.root / reason
                faulted = run_spec({"1": "hexaghost", "2": "champ"}, [(2, "champ")], censor=reason)
                chunk = write_chunk(root / "run", 0, [*good_runs(), faulted])
                with self.assertRaises(check.CheckStop) as caught:
                    check.live_mapping([chunk], VOCAB)
                self.assertEqual(caught.exception.reason, "fault")
                out = root / "check.json"
                self.assertEqual(self.main([chunk], out), 6)
                self.assertFalse(out.exists())
        unknown = run_spec({"1": "hexaghost", "2": "champ"}, [(2, "champ")], censor="mystery")
        with self.assertRaises(check.CheckStop) as caught:
            check.live_mapping([write_chunk(self.fixture.root / "mystery" / "run", 0, [*good_runs(), unknown])], VOCAB)
        self.assertEqual(caught.exception.reason, "rollouts")
        # Ordinary cap censors and virtual Emerald rows still contribute public mapping evidence.
        capped = [run_spec({"1": "hexaghost", "2": "champ"}, [(2, "champ")], censor=reason)
                  for reason in ("turn_cap", "fight_cap", "run_cap")]
        emerald = run_spec({"1": "hexaghost", "2": "collector"},
                           [(1, "hexaghost"), (2, "collector"), (2, "collector")], virtual=1)
        live = check.live_mapping([write_chunk(self.fixture.root / "capped" / "run", 0,
                                               [*good_runs(), *capped, emerald])], VOCAB)
        self.assertEqual(live["champ"]["rows"], 2 + 3)
        self.assertEqual(live["collector"]["rows"], 1 + 2)  # the virtual row and its scored row

    # 5. One byte snapshot.
    def test_rollout_hashes_are_of_the_bytes_parsed(self):
        # Two versions of one chunk's runs.jsonl that differ only in run 0's public Act 2 assignment: the policy rows
        # record Champ, so the good version maps and the bad one is a mapping STOP.
        good = write_chunk(self.fixture.root / "good" / "run", 0, good_runs())
        good_runs_bytes = (good / "runs.jsonl").read_bytes()
        edit_jsonl(good / "runs.jsonl",
                   lambda row: row["act_bosses"].update({"2": "collector"}) if row["index"] == 0 else None)
        bad_runs_bytes = (good / "runs.jsonl").read_bytes()
        self.assertNotEqual(good_runs_bytes, bad_runs_bytes)
        original_open = Path.open

        def swap_after_first_open(target: Path, replacement: bytes):
            state = {"done": False}

            def opener(self, *args, **kwargs):
                handle = original_open(self, *args, **kwargs)
                if not state["done"] and Path(self) == target:
                    state["done"] = True  # replace the file (a new inode) once it has been opened
                    staged = target.with_name("runs.jsonl.next")
                    with original_open(staged, "wb") as stream:
                        stream.write(replacement)
                    os.replace(staged, target)
                return handle
            return opener

        # Hashed while mismatched, then swapped for good rows: the mismatched bytes are what is parsed (STOP).
        chunk = write_chunk(self.fixture.root / "first-bad" / "run", 0, good_runs())
        (chunk / "runs.jsonl").write_bytes(bad_runs_bytes)
        out = self.fixture.root / "first-bad.json"
        with mock.patch.object(Path, "open", swap_after_first_open(chunk / "runs.jsonl", good_runs_bytes)):
            code = self.main([chunk], out)
        self.assertEqual(code, 6)
        self.assertFalse(out.exists())

        # Good bytes first, then swapped: the verdict is from the good bytes and attests their hash.
        chunk = write_chunk(self.fixture.root / "first-good" / "run", 0, good_runs())
        out = self.fixture.root / "first-good.json"
        with mock.patch.object(Path, "open", swap_after_first_open(chunk / "runs.jsonl", bad_runs_bytes)):
            code = self.main([chunk], out)
        self.assertEqual(code, 0)
        attested = json.loads(out.read_text())["rollouts"][0]
        self.assertEqual(attested["runs_sha256"], hashlib.sha256(good_runs_bytes).hexdigest())
        self.assertNotEqual((chunk / "runs.jsonl").read_bytes(), good_runs_bytes)
        for name, file in (("summary", "summary.json"), ("fights", "fights.jsonl"),
                           ("policy_decisions", "policy_decisions.jsonl")):
            self.assertEqual(attested[f"{name}_sha256"], sha(chunk / file))

    # 6. Output errors.
    def test_output_errors_exit_two(self):
        chunks = self.fixture.chunks(good_runs())
        for error in (FileExistsError("appeared"), PermissionError("read-only")):
            with self.subTest(type(error).__name__), mock.patch.object(check, "_write_json_new", side_effect=error):
                self.assertEqual(self.main(chunks, self.fixture.root / "check.json"), 2)


class FixRound2Tests(unittest.TestCase):
    """Review fix round 2: numeric overflow is a STOP, every public Act 2 assignment is checked, output preflight."""

    def setUp(self):
        self.fixture = Fixture(self)
        self.policy = self.fixture.root / "policy"
        self.policy.mkdir()
        self.summary, self.digest = self.fixture.round0(TRAINED_COUNTS)

    def reader(self, policy_dir, policy_sha256, *, expected_epoch):
        return VOCAB, weights()

    def main(self, chunks, out: Path, *, reader=None) -> tuple[int, str]:
        argv = ["--policy", str(self.policy), "--policy-sha", POLICY_SHA, "--round0-summary", str(self.summary),
                "--rollouts", *map(str, chunks), "--out", str(out)]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code = check.main(argv, policy_reader=reader or self.reader, round0_sha256=self.digest)
        return code, stderr.getvalue()

    def test_numeric_overflow_is_a_stop(self):
        def hp_1e309(chunk):  # json.loads reads 1e309 as inf, and the record reader's int() overflows
            path = chunk / "policy_decisions.jsonl"
            path.write_text(path.read_text().replace('"hp": 50', '"hp": 1e309'))

        def huge_floor(chunk):  # an exact JSON integer that the encoder's floor / FLOOR_SCALE cannot convert
            edit_jsonl(chunk / "policy_decisions.jsonl", lambda row: row["record"].update(floor=10 ** 400))

        for edit in (hp_1e309, huge_floor):
            with self.subTest(edit.__name__):
                root = self.fixture.root / edit.__name__
                chunk = write_chunk(root / "run", 0, good_runs())
                edit(chunk)
                out = root / "check.json"
                code, stderr = self.main([chunk], out)
                self.assertEqual(code, 6)
                self.assertFalse(out.exists())
                self.assertIn("OverflowError", stderr)
                self.assertIn("run run-000", stderr)

    def test_any_evidence_error_is_a_named_stop(self):
        chunk = write_chunk(self.fixture.root / "run", 0, good_runs())
        out = self.fixture.root / "check.json"
        for stage, target in (("rollouts", "load_arm"), ("rollouts", "encode"), ("provenance", "read_rows"),
                              ("policy", "boss_distances")):
            with self.subTest(target), mock.patch.object(check, target, side_effect=ArithmeticError("boom")):
                code, stderr = self.main([chunk], out)
                self.assertEqual(code, 6)
                self.assertIn(f"STOP ({stage}", stderr)
                self.assertIn("ArithmeticError", stderr)
                self.assertFalse(out.exists())

        def broken(policy_dir, policy_sha256, *, expected_epoch):
            raise ArithmeticError("unloadable")

        code, stderr = self.main([chunk], out, reader=broken)
        self.assertEqual((code, "STOP (policy" in stderr), (6, True))

        def no_torch(policy_dir, policy_sha256, *, expected_epoch):
            raise ModuleNotFoundError("No module named 'torch'")

        # A missing torch is a runtime failure, not a verdict: it propagates (the job fails).
        with self.assertRaises(ModuleNotFoundError):
            self.main([chunk], out, reader=no_torch)
        self.assertFalse(out.exists())

    def test_stop_on_foreign_assignment_without_act2_rows(self):
        cases = {
            "foreign, capped before any Act 2 decision": run_spec(
                {"1": "slime_boss", "2": "hexaghost"}, [(1, "slime_boss")], act_reached=2, censor="turn_cap"),
            "foreign, never reached": run_spec({"1": "slime_boss", "2": "hexaghost"}, [(1, "slime_boss")]),
            "reached Act 2 with no assignment": run_spec({"1": "slime_boss"}, [(1, "slime_boss")], act_reached=2),
        }
        for label, run in cases.items():
            with self.subTest(label):
                root = self.fixture.root / label.replace(" ", "-").replace(",", "")
                chunk = write_chunk(root / "run", 0, [*good_runs(), run])  # all three roster bosses have rows
                with self.assertRaises(check.CheckStop) as caught:
                    check.live_mapping([chunk], VOCAB)
                self.assertEqual(caught.exception.reason, "mapping")
                out = root / "check.json"
                self.assertEqual(self.main([chunk], out)[0], 6)
                self.assertFalse(out.exists())

    def test_output_preflight_errors_exit_two(self):
        chunk = write_chunk(self.fixture.root / "run", 0, good_runs())
        out = self.fixture.root / "check.json"
        original = Path.stat

        def stat(path, *args, **kwargs):
            if Path(path) == out:
                raise PermissionError(13, "Permission denied", str(path))
            return original(path, *args, **kwargs)

        with mock.patch.object(Path, "stat", stat):
            code, stderr = self.main([chunk], out)
        self.assertEqual(code, 2)
        self.assertIn("--out", stderr)
        self.assertFalse(out.exists())


class BossWeightTorchTests(unittest.TestCase):
    """The one torch read: ``bosses.weight`` of a real run-policy model (runtime container only)."""

    def test_bosses_weight_is_the_embedding_table(self):
        try:
            import numpy  # noqa: F401
            import torch
        except ImportError:
            raise unittest.SkipTest("numpy and torch are only importable in the runtime container")
        from spire_learn.neural.run_policy import RunPolicy

        torch.manual_seed(0)
        model = RunPolicy(VOCAB.sizes, embed=EMBED, hidden=4, layers=1, value_outputs=3)
        table = check.bosses_weight(model)
        self.assertEqual(table, model.bosses.weight.detach().double().tolist())
        self.assertEqual(len(table), VOCAB.sizes["bosses"])
        self.assertEqual(table[1], [0.0] * EMBED)  # the padding row
        check.boss_distances(table, VOCAB)


if __name__ == "__main__":
    unittest.main()
