"""The full-run harness on the pinned Gym (``--full-run-native`` route; runtime container only).

- At real Run combat boundaries the bridged frame equals the root view of
  ``RunEnv.public_search(observation="compact")`` (every group, both masks and the action mask), and the
  root's legal set is the Run's legal indices.
- The curse list of the committed priority file matches the Gym's card metadata.
- A two-run smoke (``--smoke``: ordinals past the panel, never panel runs) with teacher ``current-v2``,
  and a one-run smoke with a fixture checkpoint player, write complete, consistent outputs.
- Boss-time search: a one-run S1 ``--smoke`` whose hallway fights go to ``--search-player teacher:current-v2``
  (``--search-kinds hallway``, capped at ``OTHER_CHARACTER_DECISION_CAP`` decisions); a repeat call is identical.
  Four uncapped hybrid smoke runs give the same rows with ``--parallel 1`` and ``--parallel 2`` (spawned workers).
- Stage-1 (Task 10): the log vocabularies are in the live Run descriptor; an 8-run Ironclad ``--panel smoke`` with the
  S1 student and the trained policy exercises policy, path rules and probe; one capped run per other character.
- Stage-1 state parity (final review I3, Ruling X): a few in-process stage-1 runs traced at every non-combat boundary;
  at each ``card_reward`` and ``boss_relic`` the reader's record matches the log convention built from the run's own
  public history (``test_live_reader_native.ParityTrace``, relics included), every strong option is one the log
  path emits, fixed relic pickup deltas match, and published shared counters follow their conventions.
  Set ``SPIRE_LEARN_PARITY_RUNS=FIRST:COUNT`` to sweep a different range of smoke-panel indices.
  The suite also runs a focused public Neow's Lament counter probe.
- Stage 3 recording (Task 2): two recorded stage2-train runs (round 63, S1, heuristic); every supported fight start
  loads as a Gym reachable recipe whose first view (HP, max HP, encounter, hand size, deck) is the run's own view there.

numpy, torch and the Gym are imported lazily, never at discovery.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TEACHERS = ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json"


def _modules():
    try:
        import numpy
    except ImportError:
        raise unittest.SkipTest("numpy is only importable in the runtime container")
    from scripts.neural import full_run_entry
    return numpy, full_run_entry


def _output_parent():
    runner = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if not runner:
        raise unittest.SkipTest("the full-run smoke writes under SPIRE_LEARN_RUNNER_OUTPUT (runtime container)")
    return Path(runner)


class RunRootTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np, cls.full = _modules()

    def test_run_root_legal_set_matches(self):
        np, full = self.np, self.full
        from spire_lab.gymnasium import RunEnv
        from spire_learn.neural import search_view
        from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET
        from spire_learn.neural.schema import parse_lifecycle
        from spire_learn.neural.views import STANDARD_COMBAT_V1

        _, revision, _, _ = full._check_gym(None)
        context = full.PlayContext(player_kind="teacher", teacher=None, checkpoint=None, mapping=None,
                                   priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision=revision)
        unsupported, _, _ = search_view._native_errors()
        compared = refused = 0
        for index in range(2):
            env = RunEnv(full.CHARACTER, full.ASCENSION, profile="standard", partition=full.PARTITION)
            try:
                bridge, view, heuristic, _, _ = full._resources(context, env)
                flags, rng = full.RoomFlags(), random.Random(index)
                observation, _ = env.reset(seed=full.run_seed(index, smoke=True))
                for step in range(600):
                    combat = env.combat_view()
                    lifecycle = parse_lifecycle(combat["info"], view=STANDARD_COMBAT_V1)
                    legal = [int(i) for i in np.flatnonzero(observation["action_mask"])]
                    if not lifecycle.active:
                        action = heuristic.choose(observation, legal, flags).action
                    else:
                        arrays, frame = bridge(combat["obs"])
                        self.assertEqual(view.legal(arrays), legal)
                        try:
                            search = env.public_search(step, observation="compact",
                                                       capacity_preset=STANDARD_COMPACT_PRESET,
                                                       limits={"max_live_branches": 1, "max_branches": 1,
                                                               "max_steps_per_branch": 1, "max_total_steps": 1})
                        except unsupported as error:
                            self.assertIn(search_view.refusal_class(error), search_view.ROOT_REFUSAL_CLASSES)
                            refused += 1
                        else:
                            try:
                                self.assertEqual(search.observation_spec()["fingerprint"], bridge.compact_fingerprint)
                                root, _ = search.branch(0).decision()
                            finally:
                                search.close()
                            self.assertEqual(set(root), set(arrays))
                            for key, array in arrays.items():
                                self.assertEqual((root[key].dtype, root[key].shape), (array.dtype, array.shape), key)
                                self.assertTrue(np.array_equal(root[key], array), f"{key} at step {step}")
                            self.assertEqual([int(i) for i in np.flatnonzero(root["action_mask"])], legal)
                            compared += 1
                        action = view.playout_choice(arrays, rng, "no-potions-v2")
                    observation, _, terminated, _, _ = env.step(action)
                    if terminated:
                        break
            finally:
                env.close()
        self.assertGreaterEqual(compared, 40, f"{compared} compared roots, {refused} refused")

    def test_real_run_root_refusal_is_a_counted_fallback(self):
        """A Neow boss swap to Runic Dome on a fixed off-panel seed refuses a real Run root within a few moves.

        The refusal is ``RunUnsupportedBoundaryError`` with the bare class text; ``RunSearchRoot`` keeps it a
        refusal and ``_decision`` plays the teacher's fallback on it.
        """
        np, full = self.np, self.full
        from spire_lab.gymnasium import RunEnv
        from spire_learn.neural import search_view
        from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET
        from spire_learn.neural.schema import parse_lifecycle
        from spire_learn.neural.views import STANDARD_COMBAT_V1

        _, revision, _, _ = full._check_gym(None)
        context = full.PlayContext(player_kind="teacher", teacher=None, checkpoint=None, mapping=None,
                                   priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision=revision)
        teacher, _, _ = full.entry._teacher(TEACHERS, "current-v2", None, allow_uncalibrated=True)
        unsupported, _, _ = search_view._native_errors()
        ordinal = full.RUN_PANEL_SEED_OFFSET + 1_000_000 + 102  # off the panel and past every smoke ordinal
        env = RunEnv(full.CHARACTER, full.ASCENSION, profile="standard", partition=full.PARTITION)
        try:
            bridge, view, heuristic, _, _ = full._resources(context, env)
            flags, rng = full.RoomFlags(), random.Random(102)
            observation, _ = env.reset(seed=full.environment_seed_for(full.PARTITION, replica=0, ordinal=ordinal))
            dome = heuristic.vocab["relic"].index("runic_dome")
            for step in range(200):
                combat = env.combat_view()
                lifecycle = parse_lifecycle(combat["info"], view=STANDARD_COMBAT_V1)
                legal = [int(i) for i in np.flatnonzero(observation["action_mask"])]
                if step == 0:
                    action = next(i for i in legal if heuristic._name("neow_reward", heuristic._cell(
                        observation, "offers", heuristic._cell(observation, "actions", i, "source_row"),
                        "neow_reward")) == "boss_swap")
                elif lifecycle.active:
                    relics = [int(observation["relics"][r][0]) for r in range(len(observation["relics_occupied"]))
                              if observation["relics_occupied"][r]]
                    self.assertIn(dome, relics)
                    arrays = bridge.arrays(combat["obs"])
                    root = full.RunSearchRoot(env)
                    try:
                        root.public_search(step, observation="compact", capacity_preset=STANDARD_COMPACT_PRESET,
                                           limits={"max_live_branches": 1, "max_branches": 1,
                                                   "max_steps_per_branch": 1, "max_total_steps": 1}).close()
                    except unsupported as error:
                        text = str(error)
                        self.assertIs(type(error), unsupported)
                        self.assertEqual(full.root_refusal(error), text)
                        self.assertEqual(search_view.refusal_class(error), text)
                        self.assertIn(text, search_view.ROOT_REFUSAL_CLASSES)
                        kind, move, *_ = full.entry._decision(root, arrays, legal, view, teacher, rng, step)
                        self.assertEqual(kind, text)
                        self.assertIn(move, legal)
                        print(json.dumps({"forced_refusal": text, "decision": step}))
                        return
                    action = view.playout_choice(arrays, rng, "no-potions-v2")
                else:
                    action = heuristic.choose(observation, legal, flags).action
                observation, _, terminated, _, _ = env.step(action)
                self.assertFalse(terminated)
        finally:
            env.close()
        self.fail("no Run root was refused within 200 decisions")

    def test_curse_list_matches_card_metadata(self):
        from spire_lab import _native
        from spire_learn.neural.noncombat_heuristic import CardPriority

        priority = CardPriority.load(ROOT / self.full.PRIORITY_PATH)
        cards = {card["id"]: card for card in _native.card_metadata()["cards"]}
        self.assertEqual(priority.curses, {name for name, card in cards.items() if card["type"] == "curse"})
        listed = set(priority.priority) | set(priority.avoid)
        self.assertEqual({name for name, card in cards.items() if card["color"] == "red"} - listed, set())
        for name in listed:
            self.assertIn(cards[name]["color"], ("red", "colorless"), name)


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np, cls.full = _modules()
        cls.parent = Path(tempfile.mkdtemp(prefix="full-run-smoke-", dir=_output_parent()))

    def _check_outputs(self, output, runs, combat_player):
        full = self.full
        rows = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
        fights = [json.loads(line) for line in (output / "fights.jsonl").read_text().splitlines()]
        summary = json.loads((output / "summary.json").read_text())
        report = json.loads((output / "report.json").read_text())
        self.assertEqual([row["index"] for row in rows], list(range(runs)))
        self.assertEqual(len(fights), sum(row["fights"] for row in rows))
        self.assertEqual(len(report["timings"]), runs)
        for row in rows:
            self.assertEqual(row["seed"], full.run_seed(row["index"], smoke=True))
            self.assertTrue(row["censored"] or row["terminal_reason"] in ("death", "act3_no_keys", "heart_victory"))
            self.assertGreaterEqual(row["floors_reached"], 1)
            self.assertEqual(row["decisions"], row["combat_decisions"] + row["noncombat_decisions"])
            self.assertEqual(sum(row["roots"].values()), row["combat_decisions"])
            self.assertEqual(row["fallback_total"], sum(row["fallbacks"].values()))
            if row["terminal_reason"] == "death":
                self.assertEqual(row["death"]["floor"], row["floors_reached"])
        for fight in fights:
            self.assertIn(fight["outcome"], ("victory", "death", "escaped", "censored"))
            for key in ("case_id", "steps", "hp_start", "max_hp_start", "potions_start", "potion_hp_spent",
                        "end_state", "cpu_seconds", "wall_seconds"):
                self.assertIn(key, fight)
        provenance = summary["provenance"]
        self.assertEqual(provenance["combat_player"], combat_player)
        self.assertTrue(provenance["smoke"])
        self.assertIsNone(provenance["panel"])
        self.assertEqual(provenance["noncombat_player"], "noncombat-heuristic-v1")
        self.assertEqual(provenance["priority"]["sha256"],
                         full.CardPriority.load(ROOT / full.PRIORITY_PATH).sha256)
        self.assertEqual((provenance["turn_cap"], provenance["fight_cap"], provenance["run_cap"]), (500, 1024, 10_000))
        self.assertTrue(provenance["priority_preregistered"])
        self.assertIn("parallel", provenance)
        self.assertEqual({provenance["thread_pin"][name] for name in full.label._THREAD_VARIABLES}, {"1"})
        self.assertEqual(summary["aggregates"]["runs"], runs)
        self.assertNotIn("cpu_seconds", json.dumps(summary["aggregates"]))
        return rows, summary

    def test_full_run_smoke_two_seeds(self):
        from spire_learn.neural.search_view import ROOT_REFUSAL_CLASSES

        output = self.parent / "teacher-current-v2"
        argv = ["--combat-player", "teacher:current-v2", "--teachers", str(TEACHERS), "--smoke", "--runs", "0:2",
                "--seed", "2026112701", "--parallel", "2", "--output", str(output)]
        self.assertEqual(self.full.main(argv), 0)
        rows, summary = self._check_outputs(output, 2, "teacher:current-v2")
        provenance = summary["provenance"]
        self.assertTrue(provenance["uncalibrated_allowed"])
        self.assertIs(provenance["calibrated"], False)
        self.assertEqual(provenance["teacher"], "current-v2")
        for row in rows:
            self.assertGreater(row["roots"].get("searched", 0), 0)
            self.assertTrue(set(row["refusal_classes"]) <= ROOT_REFUSAL_CLASSES)
        print(json.dumps({"smoke_runs": rows}, sort_keys=True))

    def test_checkpoint_player_run(self):
        full = self.full
        from spire_learn.neural.policy_player import standard_ff_identity
        from spire_learn.neural.schema import parse_combat_descriptor
        from tests.neural.test_policy_player import save_fixture_checkpoint

        _, revision, _, mapping = full._check_gym(None)
        schema = parse_combat_descriptor(full.compact_descriptor(), revision=revision)
        checkpoint = save_fixture_checkpoint(
            self.parent / "fixture-checkpoint", schema, full.label.MIXED_MODEL_CONFIG,
            standard_ff_identity(full.label.MIXED_MODEL_CONFIG, mapping))
        output = self.parent / "checkpoint"
        argv = ["--combat-player", f"checkpoint:{checkpoint}", "--smoke", "--runs", "0:1", "--seed", "3",
                "--output", str(output)]
        self.assertEqual(full.main(argv), 0)
        rows, summary = self._check_outputs(output, 1, "checkpoint")
        self.assertEqual(set(rows[0]["roots"]), {"policy"})
        self.assertEqual(summary["provenance"]["checkpoint"]["sha256"],
                         full.label.checkpoint_sha256(checkpoint)["sha256"])


    def test_student_player_run(self):
        full = self.full
        from spire_learn.neural.schema import parse_combat_descriptor
        from dataclasses import replace

        from spire_learn.neural.model_families import build_family_policy
        from tests.neural.test_transformer import save_student

        identity, model_config = full.student_model()
        _, revision, _, _ = full._check_gym(None)
        schema = parse_combat_descriptor(full.compact_descriptor(), revision=revision)
        train = self.parent / "student-train"
        train.mkdir()
        # A genuine distillation checkpoint (the trainer's layout): {model, distill} hashes, no PPO hash.
        # Evaluation compares the model hash only, so the fixture's distill hash is any valid digest.
        saved = replace(identity, config_hashes={**identity.config_hashes, "distill": "d" * 64})
        policy = build_family_policy(identity.model_id, schema, model_config, seed=5, device="cpu",
                                     objective_id=identity.objective_id, model_id=identity.model_id,
                                     features_id=identity.features_id)
        save_student(train / "checkpoint-best", policy, saved)
        (train / "summary.json").write_text(json.dumps({
            "schema": "spire-learn-distill-train-summary-v1", "status": "complete",
            "identity": {"model_id": identity.model_id, "features_id": identity.features_id,
                         "action_id": identity.action_id, "objective_id": identity.objective_id,
                         "config_hashes": dict(identity.config_hashes)},
            "chosen": {"checkpoint": "checkpoint-best", "step": 1}, "final": {"step": 1}}))
        output = self.parent / "student"
        argv = ["--combat-player", f"student:{train}", "--smoke", "--runs", "0:1", "--seed", "3",
                "--output", str(output)]
        self.assertEqual(full.main(argv), 0)
        rows, summary = self._check_outputs(output, 1, "student")
        self.assertEqual(set(rows[0]["roots"]), {"policy"})
        provenance = summary["provenance"]
        self.assertEqual(provenance["checkpoint"]["sha256"],
                         full.label.checkpoint_sha256(train / "checkpoint-best")["sha256"])
        self.assertEqual(provenance["student"]["checkpoint"], str(train / "checkpoint-best"))
        self.assertEqual(len(provenance["student"]["training_summary_sha256"]), 64)

    def test_search_player_plays_chosen_kinds(self):
        """S1 plays every fight but the hallway ones, which go to the search teacher; hallway fights come first,
        so a capped run reaches a searched fight quickly. A second identical call gives identical outputs."""
        full = self.full
        _require_inputs(self, S1_STUDENT)
        outputs = [self.parent / "search-hallway", self.parent / "search-hallway-again"]
        for output in outputs:
            argv = ["--combat-player", f"student:{ROOT / S1_STUDENT}", "--teachers", str(TEACHERS),
                    "--search-player", "teacher:current-v2", "--search-kinds", "hallway", "--smoke", "--runs", "0:1",
                    "--seed", "2026120204", "--parallel", "1", "--output", str(output)]
            with patch.object(full, "_TEST_DECISION_CAP", OTHER_CHARACTER_DECISION_CAP):  # in-process: parallel 1
                self.assertEqual(full.main(argv), 0)
        rows, summary = self._check_outputs(outputs[0], 1, "student")
        fights = _read_jsonl(outputs[0] / "fights.jsonl")
        for fight in fights:
            self.assertEqual(fight["kind"] == "hallway", fight["player"] == "search", fight["case_id"])
            if fight["player"] == "search":
                self.assertTrue(set(fight["roots"]) <= {"searched", "single_legal", "refused"}, fight["roots"])
            else:
                self.assertEqual(set(fight["roots"]) - {"policy"}, set(), fight["roots"])
        searched = sum(fight["player"] == "search" for fight in fights)
        self.assertGreater(searched, 0, "no fight was searched")
        self.assertTrue(any(fight["player"] == "search" and fight["roots"].get("searched", 0) >= 1 for fight in fights),
                        "no search-played fight searched a multi-action root")
        self.assertEqual(rows[0]["search_fights"], searched)
        provenance = summary["provenance"]
        self.assertEqual({key for key in provenance if key.startswith("search_")},
                         {"search_player", "search_kinds", "search_config_sha256", "search_teacher_config",
                          "search_teachers_sha256", "search_calibrated"})
        self.assertEqual((provenance["search_player"], provenance["search_kinds"]),
                         ("teacher:current-v2", ["hallway"]))
        self.assertEqual(provenance["search_teachers_sha256"], hashlib.sha256(TEACHERS.read_bytes()).hexdigest())
        # Fight rows carry per-fight CPU and wall seconds, so the repeat is compared byte for byte without them.
        self.assertEqual((outputs[0] / "runs.jsonl").read_bytes(), (outputs[1] / "runs.jsonl").read_bytes())
        untimed = [[{key: value for key, value in row.items() if key not in ("cpu_seconds", "wall_seconds")}
                    for row in _read_jsonl(output / "fights.jsonl")] for output in outputs]
        self.assertEqual(*(json.dumps(run_fights, sort_keys=True) for run_fights in untimed))
        print(json.dumps({"search_smoke": {"fights": len(fights), "searched": searched,
                                           "floors_reached": rows[0]["floors_reached"],
                                           "censored": rows[0]["censored"]}}, sort_keys=True))


    def test_search_player_parallel_parity(self):
        """Spawned workers play a hybrid chunk exactly as the serial worker does: the same off-panel smoke runs with
        --parallel 1 and --parallel 2 (no decision cap, so every run plays to its end) give byte-identical runs.jsonl
        and equal fight rows once the timing fields are dropped. Both players really play: some search-played fight
        searched a multi-action root and some S1-played fight made a policy decision. Indices 0-3, so a run that ends
        before any non-hallway fight cannot leave S1 unexercised."""
        full = self.full
        _require_inputs(self, S1_STUDENT)
        runs = 4
        outputs = {parallel: self.parent / f"search-parity-p{parallel}" for parallel in (1, 2)}
        for parallel, output in outputs.items():
            argv = ["--combat-player", f"student:{ROOT / S1_STUDENT}", "--teachers", str(TEACHERS),
                    "--search-player", "teacher:current-v2", "--search-kinds", "hallway", "--smoke", "--runs",
                    f"0:{runs}", "--seed", "2026120205", "--parallel", str(parallel), "--output", str(output)]
            self.assertEqual(full.main(argv), 0)
        rows, _ = self._check_outputs(outputs[2], runs, "student")
        self.assertEqual((outputs[1] / "runs.jsonl").read_bytes(), (outputs[2] / "runs.jsonl").read_bytes())
        untimed = {parallel: [{key: value for key, value in row.items() if key not in ("cpu_seconds", "wall_seconds")}
                              for row in _read_jsonl(output / "fights.jsonl")] for parallel, output in outputs.items()}
        self.assertEqual(untimed[1], untimed[2])
        fights = untimed[2]
        self.assertTrue(any(fight["player"] == "search" and fight["roots"].get("searched", 0) >= 1 for fight in fights),
                        "no search-played fight searched a multi-action root")
        self.assertTrue(any(fight["player"] == "combat" and fight["roots"].get("policy", 0) >= 1 for fight in fights),
                        "no S1-played fight made a policy decision")
        print(json.dumps({"search_parity": {
            "fights": len(fights), "by_player_kind": sorted({(f["player"], f["kind"]) for f in fights}),
            "searched_roots": sum(f["roots"].get("searched", 0) for f in fights),
            "refused_roots": sum(row["refused_roots"] for row in rows),
            "floors_reached": [row["floors_reached"] for row in rows]}}, sort_keys=True))

# The receipted Ruling-1 import of S1 (epoch_import.PINNED_IMPORTS["s1"]): the only S1 loadable in gym-1.2.9.
S1_STUDENT = "artifacts/development/neural-combat/epoch-import/gym-1.2.9/s1"
POLICY = "artifacts/development/neural-combat/run-decisions/seedcheck/v2-s20261201/train"
POLICY_SUMMARY_SHA256 = "3dd4092381b464baba43f8e08c29333419d91d57233999ff8252bf99a4c8bede"
ALIASES = ROOT / "configs/neural/standard/name-aliases.json"
EVENT_MAP = ROOT / "configs/neural/run-decisions/event-map.json"
STAGE1_RUNS = 8
OTHER_CHARACTER_DECISION_CAP = 2_000
KEY_NAMES = ("ruby", "sapphire", "emerald")


def _require_inputs(case, *relative):
    """Inside the container a missing S1 or policy input is a failure, never a skip (Ruling 15)."""
    for path in relative:
        case.assertTrue((ROOT / path).is_dir(), f"missing native input {path} under {ROOT} (Ruling 15: not a skip)")
        summary = ROOT / path / "summary.json"
        case.assertTrue(summary.is_file(), f"{path} has no summary.json")
        if path == POLICY:
            case.assertEqual(hashlib.sha256(summary.read_bytes()).hexdigest(), POLICY_SUMMARY_SHA256,
                             f"{summary} has a different SHA-256 from the adopted stage-1 baseline")


class NativeInputTests(unittest.TestCase):
    def test_adopted_policy_summary_is_pinned(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(sys.modules[__name__], "ROOT", Path(directory)):
            policy = Path(directory) / POLICY
            policy.mkdir(parents=True)
            (policy / "summary.json").write_bytes(b"summary")
            with patch.object(sys.modules[__name__], "POLICY_SUMMARY_SHA256", hashlib.sha256(b"summary").hexdigest()):
                _require_inputs(self, POLICY)
                (policy / "summary.json").write_bytes(b"changed")
                with self.assertRaisesRegex(AssertionError, "SHA-256"):
                    _require_inputs(self, POLICY)


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class VocabularyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np, cls.full = _modules()

    def test_log_ids_in_run_vocabularies(self):
        """Every alias target and event-map ID the log path can emit is a name in the live Run descriptor."""
        from spire_lab.gymnasium import RunEnv
        from spire_learn.neural.standard_names import load_aliases

        env = RunEnv("ironclad", 20, profile="standard", partition="selection")
        try:
            vocab = {name: set(values) for name, values in env.observation_spec()["vocabularies"].items()}
        finally:
            env.close()
        aliases = load_aliases(ALIASES)
        raw = json.loads(ALIASES.read_text(encoding="utf-8"))
        document = json.loads(EVENT_MAP.read_text(encoding="utf-8"))
        wanted = {
            "card": set(aliases.card_ids) | set(raw["cards"].values()),
            "relic": {target for pairs in raw["relics"].values() for target in pairs.values()},
            "potion": {target for pairs in raw["potions"].values() for target in pairs.values()},
            "event": {entry["gym_event"] for entry in document["events"].values()},
            "choice": set(),
        }
        for entry in document["events"].values():
            for rows in entry["stages"].values():
                wanted["choice"] |= {row["choice_kind"] for row in rows if "choice_kind" in row}
            for target in entry.get("choices", {}).values():
                if isinstance(target, dict) and "choice_kind" in target:
                    wanted["choice"].add(target["choice_kind"])
        missing = {name: sorted(ids - vocab.get(name, set())) for name, ids in wanted.items()}
        print(json.dumps({"vocab_check": {name: len(ids) for name, ids in wanted.items()},
                          "missing": {name: ids for name, ids in missing.items() if ids}}, sort_keys=True))
        self.assertEqual({name: ids for name, ids in missing.items() if ids}, {})
        for name, ids in wanted.items():
            self.assertTrue(ids, f"no {name} IDs were checked")


class Stage1SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np, cls.full = _modules()
        cls.parent = Path(tempfile.mkdtemp(prefix="full-run-stage1-", dir=_output_parent()))

    def _check_rows(self, output, runs, character, combat_player, noncombat):
        full = self.full
        rows = _read_jsonl(output / "runs.jsonl")
        fights = _read_jsonl(output / "fights.jsonl")
        summary = json.loads((output / "summary.json").read_text())
        report = json.loads((output / "report.json").read_text())
        self.assertEqual([row["index"] for row in rows], list(range(runs)))
        self.assertEqual(len(fights), sum(row["fights"] for row in rows))
        self.assertEqual(len(report["timings"]), runs)
        for row in rows:
            self.assertEqual(row["seed"], full.run_seed(row["index"], panel="smoke", character=character))
            self.assertTrue(row["censored"] or row["terminal_reason"] in ("death", "act3_no_keys", "heart_victory",
                                                                          "empty_deck"), row["terminal_reason"])
            self.assertGreaterEqual(row["floors_reached"], 1)
            self.assertIn(row["act_reached"], (1, 2, 3, 4))
            self.assertEqual(row["decisions"], row["combat_decisions"] + row["noncombat_decisions"])
            self.assertEqual(sum(row["roots"].values()), row["combat_decisions"])
            self.assertEqual(row["fallback_total"], sum(row["fallbacks"].values()))
            self.assertEqual(len(row["keys"]), 3)
            if row["terminal_reason"] == "death":
                self.assertEqual(row["death"]["floor"], row["floors_reached"])
            if row["act_reached"] == 4:
                self.assertNotEqual(row["terminal_reason"], "act3_no_keys")
                # act_reached also reads the terminal observation; a fight at act 4 is the output's only record of
                # Act 4 having been seen at a decision boundary (policy_decisions rows carry no act).
                self.assertTrue(any(f["act"] == 4 for f in fights if f["run_id"] == row["run_id"]),
                                f"{row['run_id']}: act_reached 4 with no Act 4 fight (terminal observation only?)")
        for fight in fights:
            self.assertIn(fight["outcome"], ("victory", "death", "escaped", "censored"))
            for key in ("case_id", "steps", "hp_start", "max_hp_start", "potions_start", "potion_hp_spent",
                        "end_state", "cpu_seconds", "wall_seconds"):
                self.assertIn(key, fight)
        provenance = summary["provenance"]
        self.assertEqual(provenance["combat_player"], combat_player)
        self.assertFalse(provenance["smoke"])
        self.assertEqual(provenance["panel"]["name"], "smoke")
        self.assertEqual(provenance["character"], character)
        self.assertEqual(provenance["noncombat_player"], noncombat)
        self.assertEqual(summary["aggregates"]["runs"], runs)
        return rows, summary

    def test_stage1_smoke_ironclad(self):
        full = self.full
        _require_inputs(self, S1_STUDENT, POLICY)
        output = self.parent / "stage1-ironclad"
        policy = str(ROOT / POLICY)
        argv = ["--panel", "smoke", "--character", "ironclad", "--combat-player", f"student:{ROOT / S1_STUDENT}",
                "--noncombat-player", f"stage1:{policy}", "--runs", f"0:{STAGE1_RUNS}", "--seed", "2026113002",
                "--parallel", str(STAGE1_RUNS), "--output", str(output)]
        self.assertEqual(full.main(argv), 0)
        rows, summary = self._check_rows(output, STAGE1_RUNS, "ironclad", "student",
                                         {"kind": "stage1", "policy": policy, "arm": "full", "keys": "on"})
        for row in rows:
            self.assertEqual(set(row["roots"]) - {"policy"}, set(), "a student run never searches or refuses a root")
            self.assertIn("stage1", row)
            # Fallbacks are the heuristic's alone: delegated rules carry the "heuristic:" prefix and no
            # stage-1-origin rule (policy, path rules, key rules) is ever counted as a fallback.
            self.assertTrue(all(rule.startswith("heuristic:") for rule in row["fallbacks"]), row["fallbacks"])
            for rule in row["stage1"]["rule_counts"]:
                if not rule.startswith("heuristic:"):
                    self.assertNotIn(rule, row["fallbacks"])
        policy_rows = _read_jsonl(output / "policy_decisions.jsonl")
        by_run = {row["run_id"]: row for row in rows}

        # Non-vacuous floor: the policy, the path rules and the probe were all actually exercised.
        card_rewards = sum(1 for row in policy_rows if row["type"] == "card_reward" and row["rule"].startswith("policy:"))
        path_rules = sum(1 for row in policy_rows if row["type"] == "map" and row["rule"].startswith("map:path-rules-v1"))
        probe_calls = sum(row["stage1"]["probe_calls"] for row in rows)
        self.assertGreater(card_rewards, 0, "no policy card_reward decision")
        self.assertGreater(path_rules, 0, "no map:path-rules-v1 decision")
        self.assertGreater(probe_calls, 0, "no elite-readiness probe call")

        # Key actions: what the outputs record. Each chosen key option must be a listed option (so it was a legal
        # action) and its flag must be set at the run's end (flags only ever turn on within a run).
        chosen_keys = {name: 0 for name in KEY_NAMES}
        for decision in policy_rows:
            option = decision["options"][decision["chosen"]]
            if option["kind"] != "key":
                continue
            self.assertIn(option["ident"], KEY_NAMES)
            chosen_keys[option["ident"]] += 1
            run_keys = by_run[decision["run"]]["keys"]
            self.assertTrue(run_keys[KEY_NAMES.index(option["ident"])],
                            f"{decision['run']} chose the {option['ident']} key but its flag is not set at the end")
        # The recorded override counts agree with the chosen key rows that came from an override.
        overrides = {name: sum(row["stage1"]["key_overrides"].get(name, 0) for row in rows) for name in KEY_NAMES}
        for name in KEY_NAMES:
            self.assertLessEqual(overrides[name], chosen_keys[name], name)

        evidence = {
            "schema": "spire-learn-stage1-smoke-evidence-v1", "runs": STAGE1_RUNS,
            "ruby_taken": sum(row["keys"][0] for row in rows), "sapphire_taken": sum(row["keys"][1] for row in rows),
            "emerald_taken": sum(row["keys"][2] for row in rows),
            "act4_entered": sum(row["act_reached"] == 4 for row in rows),
            "key_options_chosen": chosen_keys, "key_overrides": overrides,
            "card_reward_policy_decisions": card_rewards, "path_rules_map_decisions": path_rules,
            "probe_calls": probe_calls,
            "depth": [{"run_id": row["run_id"], "act_reached": row["act_reached"],
                       "floors_reached": row["floors_reached"], "terminal_reason": row["terminal_reason"],
                       "censored": row["censored"], "keys": row["keys"]} for row in rows]}
        text = json.dumps(evidence, indent=1, sort_keys=True) + "\n"
        (self.parent / "stage1-smoke-evidence.json").write_text(text, encoding="utf-8")
        print(text, file=sys.stderr)
        print(json.dumps({"stage1_smoke": evidence}, sort_keys=True))

    def test_other_characters_one_smoke_run(self):
        full = self.full
        results = {}
        for character in ("silent", "defect", "watcher"):
            output = self.parent / f"other-{character}"
            argv = ["--panel", "smoke", "--character", character, "--combat-player", "teacher:current-v2",
                    "--teachers", str(TEACHERS), "--runs", "0:1", "--seed", "2026113003", "--output", str(output)]
            with patch.object(full, "_TEST_DECISION_CAP", OTHER_CHARACTER_DECISION_CAP):  # in-process: parallel 1
                self.assertEqual(full.main(argv), 0)
            rows, _ = self._check_rows(output, 1, character, "teacher:current-v2", "noncombat-heuristic-v1")
            row = rows[0]
            if row["censored"]:  # capped, not lost
                self.assertEqual(row["censor_reason"], "run_cap")
                self.assertEqual(row["decisions"], OTHER_CHARACTER_DECISION_CAP)
                self.assertIsNone(row["death"])
            self.assertLessEqual(row["decisions"], OTHER_CHARACTER_DECISION_CAP)
            results[character] = {"terminal_reason": row["terminal_reason"], "capped": row["censored"],
                                  "decisions": row["decisions"], "floors_reached": row["floors_reached"],
                                  "act_reached": row["act_reached"]}
        (self.parent / "other-characters.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"other_characters": results}, sort_keys=True))


PARITY_RUNS = (8, 4)  # smoke-panel indices 8-11: disjoint from the 8-run smoke above


def _warn_uncovered_parity(setting, checks):
    if setting is not None:
        for family, count in checks.items():
            if count == 0:
                print(f"warning: SPIRE_LEARN_PARITY_RUNS covered zero {family} checks", file=sys.stderr)


def _parity_runs(override: str | None, panel_size: int) -> tuple[int, int]:
    if override is None:
        return PARITY_RUNS
    first, sep, count = override.partition(":")
    if not sep or not first.isdecimal() or not count.isdecimal():
        raise ValueError("SPIRE_LEARN_PARITY_RUNS must be FIRST:COUNT")
    start, length = int(first), int(count)
    if not length or start + length > panel_size:
        raise ValueError(f"SPIRE_LEARN_PARITY_RUNS must select a nonempty range within {panel_size} smoke runs")
    return start, length


def _lament_action(reader, observation, legal) -> int | None:
    if reader._room(observation) != "neow":
        return None
    for action in reader._actions(observation, legal):
        if action["choice"] == "neow_lament":
            return action["index"]
        if action["choice"] == "neow_blessing":
            reward = reader._cell(observation, "offers", action["row"], "neow_reward")
            if reader._name("neow_reward", reward) == "lament":
                return action["index"]
    return None


class Stage1ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np, cls.full = _modules()
        cls.parent = Path(tempfile.mkdtemp(prefix="full-run-stage1-parity-", dir=_output_parent()))

    def test_stage1_state_parity_with_the_log_convention(self):
        """In-process (``--parallel 1``) so the boundary hook sees every move of every run."""
        full = self.full
        _require_inputs(self, S1_STUDENT, POLICY)
        from spire_learn.neural.run_policy_features import SHARED_COUNTERS
        from spire_learn.neural.run_record import STRONG_TYPES
        from tests.integration.test_live_reader_native import ParityTrace, log_emittable, log_emittable_sets

        sets = log_emittable_sets("ironclad")
        traces, players, not_emittable = {}, [], []
        original = full.noncombat_move
        resource_fields = full.fight_resource_fields
        completed_fights = 0

        def count_finished_fights(*args):
            nonlocal completed_fights
            completed_fights += 1
            return resource_fields(*args)

        def traced(heuristic, observation, legal, flags, rules, fallbacks, player=None):
            nonlocal completed_fights
            reader = getattr(player, "reader", None)
            if reader is not None:
                decision = reader.decision_type(observation, legal)
                if decision in STRONG_TYPES:
                    for _, option in reader.options(observation, legal):
                        reason = log_emittable(decision, option, sets)
                        if reason is not None:
                            not_emittable.append({"decision": decision, "option": option.to_json(),
                                                  "reason": reason})
            action = original(heuristic, observation, legal, flags, rules, fallbacks, player)
            if reader is not None:
                if id(player) not in traces:
                    completed_fights = 0  # this player first appears at Neow, before combat
                    players.append(player)  # a fresh Stage1Player per run; kept alive so ids stay distinct
                    traces[id(player)] = ParityTrace(f"stage1-parity-{len(traces)}", relics_at_card_reward=True)
                traces[id(player)].add(reader, observation, legal, action, completed_fights=completed_fights)
            return action

        parity_setting = os.environ.get("SPIRE_LEARN_PARITY_RUNS")
        first, count = _parity_runs(parity_setting, full.panel_size("smoke"))
        card_reward_first = keys_off_only_option = 0
        with (patch.object(full, "noncombat_move", traced),
              patch.object(full, "fight_resource_fields", count_finished_fights)):
            for start in range(first, first + count, full.CHUNK_RUNS):
                length = min(full.CHUNK_RUNS, first + count - start)
                name = "stage1-parity" if length == count else f"stage1-parity-{start}"
                output = self.parent / name
                argv = ["--panel", "smoke", "--character", "ironclad",
                        "--combat-player", f"student:{ROOT / S1_STUDENT}",
                        "--noncombat-player", f"stage1:{ROOT / POLICY}", "--runs", f"{start}:{length}",
                        "--seed", "2026113004", "--parallel", "1", "--output", str(output)]
                self.assertEqual(full.main(argv), 0)
                stage1 = json.loads((output / "summary.json").read_text())["aggregates"]["stage1"]
                card_reward_first += stage1["card_reward_first"]
                keys_off_only_option += stage1["keys_off_only_option"]
        self.assertEqual(len(traces), count)
        for trace in traces.values():
            trace.check()
        ParityTrace.warn_uncovered_boss(traces.values())
        failures = [failure for trace in traces.values() for failure in trace.failures]
        coverage = {
            "relic_pickup": sum(trace.checked["relic_pickup"] for trace in traces.values()),
            "shared_counter_checks": {
                relic: sum(trace.shared_counter_checks[relic] for trace in traces.values())
                for relic in SHARED_COUNTERS
            },
        }
        _warn_uncovered_parity(parity_setting, {
            "relic_pickup": coverage["relic_pickup"],
            "shared_counter": sum(coverage["shared_counter_checks"].values()),
        })
        evidence = {"schema": "spire-learn-stage1-parity-evidence-v1", "runs": [first, count],
                    "card_reward_first": card_reward_first, "keys_off_only_option": keys_off_only_option,
                    "coverage": coverage,
                    "parity": {trace.run_id: trace.evidence() for trace in traces.values()},
                    "not_emittable": not_emittable}
        text = json.dumps(evidence, indent=1, sort_keys=True) + "\n"
        (self.parent / "stage1-parity-evidence.json").write_text(text, encoding="utf-8")
        print(json.dumps({
            "runs": evidence["runs"],
            "coverage": coverage,
            "stage1_parity": {name: trace["checked"] for name, trace in evidence["parity"].items()},
            "card_reward_first": evidence["card_reward_first"],
        }, sort_keys=True))
        self.assertEqual(not_emittable, [], f"{len(not_emittable)} live strong options the log never emits")
        self.assertEqual(failures, [], f"{len(failures)} stage-1 state parity failures")
        pickup_residuals = {trace.run_id: {key: count for key, count in trace.residuals.items()
                                          if key.startswith("after_card_reward:relic_pickup:")}
                            for trace in traces.values()}
        self.assertEqual(sum(sum(counts.values()) for counts in pickup_residuals.values()), 0, pickup_residuals)
        self.assertGreater(sum(trace.checked["card_reward"] for trace in traces.values()), 0,
                           "no card reward was checked for state parity")

    def test_native_neows_lament_counter(self):
        """Check the public Neow's Lament counter through three completed fights."""
        _require_inputs(self, S1_STUDENT, POLICY)
        from spire_lab.gymnasium import RunEnv
        from tests.integration.test_live_reader_native import COUNTER_CONVENTIONS, ParityTrace

        full = self.full
        _, revision, _, mapping = full._check_gym(None)
        student = full.resolve_student(str(ROOT / S1_STUDENT))
        context = full.PlayContext(
            player_kind="student", teacher=None, checkpoint=str(student["checkpoint"]), mapping=mapping,
            priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision=revision,
            student_template=str(ROOT / full.STUDENT_TEMPLATE), panel="smoke",
            noncombat=full.parse_noncombat_player(f"stage1:{ROOT / POLICY}"),
        )
        relic = "neows_lament"
        expected = dict(enumerate(COUNTER_CONVENTIONS[relic]["gym_values"]))
        last_fight = max(expected)
        # Skip the default Stage 1 smoke and parity ranges (0–11).
        attempted = range(12, min(36, full.panel_size("smoke")))
        original_move, resource_fields = full.noncombat_move, full.fight_resource_fields
        runs, skipped = {}, []

        class EndProbe(Exception):
            """Stop before acting on a boundary that ends this test-only probe."""

        def count_finished_fights(*args):
            nonlocal completed_fights
            completed_fights += 1
            return resource_fields(*args)

        def probe_move(heuristic, observation, legal, flags, rules, fallbacks, player=None):
            reader = player.reader
            if not trace.steps:
                action = _lament_action(reader, observation, legal)
                if action is None:
                    skipped.append(index)
                    raise EndProbe
                trace.add(reader, observation, legal, action, completed_fights=0)
                return action

            record = reader.record(observation)
            if relic not in record.relics:
                trace._fail(f"floor {record.floor}: Lament missing after choosing it at Neow")
                raise EndProbe

            observed[completed_fights] = dict(record.relic_counters).get(relic)
            if completed_fights >= last_fight:
                trace._shared_counter_values(record, completed_fights)
                raise EndProbe
            action = original_move(heuristic, observation, legal, flags, rules, fallbacks, player)
            trace.add(reader, observation, legal, action, completed_fights=completed_fights)
            return action

        with (patch.object(full, "noncombat_move", probe_move),
              patch.object(full, "fight_resource_fields", count_finished_fights)):
            for index in attempted:
                completed_fights, observed = 0, {}
                trace = ParityTrace(f"lament-smoke-{index:03d}", relics_at_card_reward=True)
                job = full.RunJob(index=index, seed=full.run_seed(index, panel="smoke"),
                                  run_id=trace.run_id, research_seed=2026113004,
                                  ordinal=full.run_ordinal(index, panel="smoke"))
                env = RunEnv(full.CHARACTER, full.ASCENSION, profile="standard", partition=full.panel_partition("smoke"))
                try:
                    full.play_run(env, job, context)
                except EndProbe:
                    pass
                finally:
                    env.close()
                if trace.steps:
                    runs[index] = {"counter_by_completed_fights": observed, "parity": trace.evidence()}
                if trace.failures or observed == expected:
                    break

        evidence = {"schema": "spire-learn-native-lament-parity-v1", "skipped_no_offer": skipped, "runs": runs}
        (self.parent / "lament-parity-evidence.json").write_text(
            json.dumps(evidence, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"lament_parity": evidence}, sort_keys=True))
        self.assertTrue(runs, f"no legal Lament offer among {len(attempted)} smoke indices starting at {attempted.start}")
        self.assertEqual(trace.failures, [], "live Neow's Lament counter parity failures")
        self.assertEqual(observed, expected, "no Lament run showed all four counter states through three completed fights")
        self.assertGreaterEqual(trace.shared_counter_checks[relic], 3, "too few live Lament counter comparisons")


def _start_facts(spec, obs):
    """HP, max HP, encounter, hand size and deck multiset of a Standard combat view (dense or compact)."""
    tensors = {tensor["key"]: tensor for tensor in spec["tensors"]}
    vocabularies = spec["vocabularies"]

    def column(key, field):
        return tensors[key]["fields"].index(field)

    player, context = obs["player"], obs["combat_context"]
    hand = vocabularies["zone"].index("hand")
    cards, occupied = obs["combat_cards"], obs["combat_cards_occupied"]
    deck, deck_occupied = obs["permanent_cards"], obs["permanent_cards_occupied"]
    return {
        "hp": int(player[column("player", "hp")]), "max_hp": int(player[column("player", "max_hp")]),
        "encounter": vocabularies["encounter"][int(context[column("combat_context", "encounter")])],
        "hand_size": sum(1 for row in range(len(occupied))
                         if occupied[row] and int(cards[row][column("combat_cards", "zone")]) == hand),
        "deck": sorted((vocabularies["card"][int(deck[row][column("permanent_cards", "card_kind")])],
                        int(deck[row][column("permanent_cards", "upgrades")]),
                        int(deck[row][column("permanent_cards", "misc")]))
                       for row in range(len(deck_occupied)) if deck_occupied[row]),
    }


class RecordedRecipeTests(unittest.TestCase):
    """Stage 3, Task 2: a recorded stage2-train run's supported fight starts load as Gym reachable recipes whose
    first view is the run's own view at that fight start."""

    RUNS = 2
    ROUND = 63

    @classmethod
    def setUpClass(cls):
        cls.np, cls.full = _modules()
        cls.parent = Path(tempfile.mkdtemp(prefix="full-run-recipes-", dir=_output_parent()))

    def test_recorded_fight_loads_as_recipe(self):
        _require_inputs(self, S1_STUDENT)
        from spire_lab.gymnasium import StandardCombatEnv
        from spire_learn.neural import run_recipes

        full = self.full
        views, specs = {}, {}  # run id -> {accepted actions: the first combat view after them}; run id -> descriptor
        original_play = full.play_run

        class Watched:
            """The harness's RunEnv, keeping the first combat view at each accepted-action count."""

            def __init__(self, env, seen):
                self.env, self.seen, self.steps = env, seen, 0

            def __getattr__(self, name):
                return getattr(self.env, name)

            def reset(self, **options):
                self.steps = 0
                return self.env.reset(**options)

            def step(self, action):
                result = self.env.step(action)
                self.steps += 1
                return result

            def combat_view(self, **options):
                view = self.env.combat_view(**options)
                if not options:
                    self.seen.setdefault(self.steps, view["obs"])
                return view

        def watched_play(env, job, context):
            specs[job.run_id] = env.combat_observation_spec()
            return original_play(Watched(env, views.setdefault(job.run_id, {})), job, context)

        output = self.parent / "stage2-train-recorded"
        argv = ["--combat-player", f"student:{ROOT / S1_STUDENT}", "--panel", "stage2-train",
                "--round", str(self.ROUND), "--runs", f"0:{self.RUNS}", "--seed", str(full.S2_TRAIN_SEED),
                "--record-replay", "--output", str(output)]
        with patch.object(full, "play_run", watched_play):
            self.assertEqual(full.main(argv), 0)

        summary = json.loads((output / "summary.json").read_text())
        starts = _read_jsonl(output / "fight_starts.jsonl")
        fights = _read_jsonl(output / "fights.jsonl")
        self.assertIs(summary["provenance"]["record_replay"], True)
        self.assertEqual([row["case_id"] for row in starts], [row["case_id"] for row in fights])
        self.assertEqual(sum(summary["aggregates"]["start_classes"].values()), len(starts))
        records = {path.stem: path.read_bytes() for path in (output / "records").iterdir()}
        self.assertEqual(sorted(records), [full.run_id(i, panel="stage2-train") for i in range(self.RUNS)])
        self.assertEqual(summary["provenance"]["records"],
                         {run: hashlib.sha256(record).hexdigest() for run, record in records.items()})

        supported = [row for row in starts if row["start_class"] == "supported"]
        self.assertTrue(supported, "no supported fight start in the recorded runs")
        compared = 0
        for row in starts:
            record = records[row["run_id"]]
            self.assertEqual(row["record_sha256"], hashlib.sha256(record).hexdigest())
            self.assertEqual(row["partition"], "train")
            self.assertIn(row["start_class"], run_recipes.START_CLASSES)
            if row["start_class"] != "supported":
                continue
            with self.subTest(case_id=row["case_id"]):
                self.assertEqual(run_recipes.classify_start(record, row["steps"], row["entry_id"], partition="train"),
                                 "supported")
                expected = _start_facts(specs[row["run_id"]], views[row["run_id"]][row["steps"]])
                self.assertEqual(expected["encounter"], row["encounter"])
                catalog = run_recipes.recipe_catalog(
                    [run_recipes.recipe_entry(row["entry_id"], row["record_sha256"], row["steps"])])
                env = StandardCombatEnv(catalog, records=[record], partition="train")
                try:
                    for seed in (11, 12):
                        observation, info = env.reset(seed=seed)
                        self.assertEqual(info.get("start_kind"), "reachable_recipe")
                        self.assertEqual(_start_facts(env.observation_spec(), observation), expected)
                finally:
                    env.close()
                compared += 1
        print(json.dumps({"recorded_recipes": {"starts": len(starts), "supported": compared,
                                               "start_classes": summary["aggregates"]["start_classes"],
                                               "record_bytes": summary["aggregates"]["record_bytes"]}},
                         sort_keys=True))


if __name__ == "__main__":
    unittest.main()
