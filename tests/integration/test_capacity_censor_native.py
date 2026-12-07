"""The Ruling 2 fault censor on the pinned Gym v1.2.9 (gated; runtime container only).

``--repin-129-censor`` (Task 4 Step 7): the capacity fixture of the Task 1 probe
(``tests/fixtures/repin-129/capacity-standalone.json``: 998 Strikes plus Transmutation, Transmutation alone in hand at
energy 26, ``jaw_worm``, HP 999, A20; the first card play overflows ``combat_cards`` 1,025 > 1,024):

- ``ScalarCensorTests``: the scalar ``StandardCombatEnv`` step, dense and compact Bounds, censors through
  ``censor.scalar_step_censor`` (rule T1-P1); a typed Capacity fault at reset (the legal entry on a compact env with
  ``combat_cards`` 512) never does; ``close()`` succeeds.
- ``VectorCensorTests``: ``StandardCombatVectorEnv(fault_policy="freeze")`` censors through its slot status.
- ``FightCensorTests``: ``search_teacher_entry.play_fight`` with a chooser that plays Transmutation, compact Bounds
  (``test_compact_bounds_fight_censored``) and dense (``test_dense_fight_censored``, probe (a)), gives ``censored``
  with ``censor_detail`` group ``combat_cards``, required 1,025, capacity 1,024.
- ``PanelCensorTests.test_panel_case_censored``: a one-case ``panel_eval`` through the real ``envs`` driver, collector
  and runner with the ``end-turn-last-v1`` reference policy (no checkpoint, so nothing is preflighted; F6(iii)); the
  catalog check expects the Gym's normalized position descriptor (``_normalized_position``).

``--repin-129-dense-run`` (conditional on probe (d)): ``DenseRunTests`` reads ``tests/fixtures/repin-129/dense-run.json``
(written by the fixture PR from ``capacity_probe_entry.py --case dense-run``), checks its S1 and policy digests against
``epoch_import.PINNED_IMPORTS`` and plays the ``s1`` arm's run through ``full_run_entry.run_chunk`` with the test-only
``_TEST_RUN_CAPACITIES``. ``test_harness_accepts_capacities`` (probe (e)) runs first; then ``test_run_capacity_censored``
(an open fight's step) and ``test_run_entering_combat_censored`` (the no-open-fight shape), each recorded and not.

numpy, torch and the Gym are imported lazily, never at discovery. Every skip fails the gated run.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/repin-129/capacity-standalone.json"
DENSE_RUN_FIXTURE = ROOT / "tests/fixtures/repin-129/dense-run.json"
TEMPLATE = ROOT / "configs/neural/gym-1.2.9/standard-standalone.toml"
EXPECTED = {"group": "combat_cards", "required": 1025, "capacity": 1024}
RESET_CAPACITY = 512  # compact combat_cards capacity below the fixture's 999 opening rows
POSITION_SCHEMA_ID = "spire-gym-combat-position-v1"  # spire-core combat/position.rs line 15


def _native():
    if os.environ.get("SPIRE_LEARN_RUN_NATIVE_INTEGRATION") != "1":
        raise unittest.SkipTest("native Gym checks run in the runtime container")
    try:
        import numpy
        from spire_lab import gymnasium
    except ImportError:
        raise unittest.SkipTest("numpy and spire_lab are only importable in the runtime container")
    return numpy, gymnasium


def _output_parent() -> Path:
    runner = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if not runner:
        raise unittest.SkipTest("the gated censor tests write under SPIRE_LEARN_RUNNER_OUTPUT")
    return Path(runner)


def _fixture() -> tuple[dict, dict]:
    """The fixture document and its entry (``capacity_probe_entry.standalone_entry``, pinned by SHA-256)."""
    from scripts.neural import capacity_probe_entry as probe

    document = json.loads(FIXTURE.read_text())
    entry = probe.standalone_entry()
    if hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest() != document["entry_sha256"]:
        raise AssertionError("the probe's standalone entry no longer matches the pinned fixture")
    return document, entry


def _catalog(entry):
    from scripts.neural import capacity_probe_entry as probe

    return {**probe.catalog(), "entries": [entry]}


def _normalized_position(raw: dict) -> dict:
    """The Gym's normalized catalog descriptor of a raw synthetic ``position`` (v1.2.9
    ``crates/spire-env/src/standard_positions.rs`` ``position_json``, lines 107-120, published by
    ``standard_combat.rs`` line 269): ``schema_id``; enemies by slot with explicit ``hp``/``block``/``powers``; every
    player field explicit (null when unlisted); and, when piles are given, all five piles with each card's
    ``upgrades``, ``misc`` and ``generated``, the unordered ``draw`` pile sorted by its compact JSON text (serde_json
    without ``preserve_order``: sorted keys). The raw position stays the native input."""
    def row(card):
        return {"card": card["card"], "upgrades": card.get("upgrades", 0), "misc": card.get("misc", 0),
                "generated": card.get("generated", False)}

    player = raw.get("player") or {}
    enemies = sorted(({"slot": enemy["slot"], "hp": enemy.get("hp"), "block": enemy.get("block"),
                       "powers": dict(sorted((enemy.get("powers") or {}).items()))}
                      for enemy in raw.get("enemies", [])), key=lambda enemy: enemy["slot"])
    piles = raw.get("piles")
    if piles is not None:
        draw = sorted((row(card) for card in piles.get("draw", [])),
                      key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        piles = {"hand": [row(card) for card in piles.get("hand", [])],
                 "draw_top": [row(card) for card in piles.get("draw_top", [])], "draw": draw,
                 "discard": [row(card) for card in piles.get("discard", [])],
                 "exhaust": [row(card) for card in piles.get("exhaust", [])]}
    return {"schema_id": POSITION_SCHEMA_ID, "enemies": enemies,
            "player": {"powers": dict(sorted((player.get("powers") or {}).items())), "block": player.get("block"),
                       "energy": player.get("energy"), "stance": player.get("stance"), "mantra": player.get("mantra"),
                       "orb_slots": player.get("orb_slots"), "orbs": player.get("orbs")},
            "piles": piles}


def _expects_gym_position(envs):
    """Patch ``envs._normalized_standard_entry`` so a positioned entry's expected catalog row carries the Gym's
    normalized position descriptor (Learn's verifier compares the whole entry and leaves ``position`` as given)."""
    original = envs._normalized_standard_entry

    def normalized(entry):
        result = original(entry)
        if "position" in result:
            result["position"] = _normalized_position(result["position"])
        return result

    return patch.object(envs, "_normalized_standard_entry", normalized)


def _play_card(spec, observation) -> int:
    from scripts.neural import capacity_probe_entry as probe

    return probe._play_card(spec, observation["action_mask"].tolist(), observation["actions"].tolist())


class ScalarCensorTests(unittest.TestCase):
    def test_standalone_steps_censor(self):
        _, gymnasium = _native()
        from scripts.neural import capacity_probe_entry as probe
        from spire_learn.neural import censor

        document, entry = _fixture()
        for layout, options in probe.LAYOUTS.items():
            with self.subTest(layout=layout):
                env = gymnasium.StandardCombatEnv(_catalog(entry), partition="train", **options)
                spec = env.observation_spec()
                observation, _ = env.reset(seed=document["probe"]["reset_seed"])
                with self.assertRaises(Exception) as raised:
                    env.step(_play_card(spec, observation))
                found = censor.scalar_step_censor(env, raised.exception)
                self.assertIsNotNone(found)
                self.assertEqual((found.reason, found.detail_dict()), ("capacity", EXPECTED))
                env.close()

    def test_reset_capacity_never_censors(self):
        """A typed Capacity fault at reset is an error, never a censor.

        The legal 999-card fixture entry (the Gym admits at most 999 combat cards at entry: spire-core
        ``run/training.rs`` ``STANDARD_COMBAT_MAX_DECK``, 198-199, checked at catalog admission by spire-env
        ``standard_combat.rs`` 249-253) on a compact Bounds env whose ``combat_cards`` capacity (512) is below its 999
        opening rows: reset publication fails, and ``combat_training.rs`` ``initialize_standard`` freezes with the
        ``Capacity`` cause (``publish(target).map_err(|e| self.freeze(e))``), which ``fault_cause()`` returns.
        """
        _, gymnasium = _native()
        from scripts.neural import capacity_probe_entry as probe
        from spire_learn.neural import censor

        document, entry = _fixture()
        env = gymnasium.StandardCombatEnv(_catalog(entry), partition="train",
                                          capacities={"combat_cards": RESET_CAPACITY},
                                          **probe.LAYOUTS["compact-bounds"])
        try:
            with self.assertRaises(Exception) as raised:
                env.reset(seed=document["probe"]["reset_seed"])
            self.assertTrue(censor.is_native_run_fault(raised.exception), type(raised.exception).__mro__)
            cause = censor.read_fault_cause(env)
            self.assertEqual(cause["kind"], "capacity")
            self.assertEqual((cause["capacity"]["group"], cause["capacity"]["capacity"]),
                             ("combat_cards", RESET_CAPACITY))
            self.assertGreater(cause["capacity"]["required"], RESET_CAPACITY)
            # The reset classifier refuses this typed Capacity fault; the same evidence from a step would censor, so
            # the refusal is the phase's.
            self.assertIsNone(censor.fault_censor(raised.exception, cause, phase="reset"))
            self.assertIsNotNone(censor.fault_censor(raised.exception, cause, phase="step"))
        finally:
            env.close()


class VectorCensorTests(unittest.TestCase):
    def test_vector_freeze_censors(self):
        numpy, gymnasium = _native()
        from scripts.neural import capacity_probe_entry as probe
        from spire_learn.neural import censor

        document, entry = _fixture()
        env = gymnasium.StandardCombatVectorEnv(_catalog(entry), 1, partition="train", fault_policy="freeze",
                                                **probe.LAYOUTS["compact-bounds"])
        spec = env.observation_spec()
        observation, _ = env.reset(seed=[document["probe"]["reset_seed"]], options={"entry_ids": [entry["id"]]})
        action = probe._play_card(spec, observation["action_mask"].tolist()[0], observation["actions"].tolist()[0])
        with self.assertRaises(Exception) as raised:
            env.step(numpy.asarray([action], dtype=numpy.int64))
        found = censor.single_slot_censor(raised.exception, env)
        self.assertEqual((found.reason, found.detail_dict()), ("capacity", EXPECTED))
        env.close()


class _ScalarFight:
    """``play_fight``'s env over one scalar ``StandardCombatEnv`` (dense, probe (a))."""

    def __init__(self, env, seed, entry_id):
        self.env, self.seed, self.entry_id = env, seed, entry_id

    def reset(self, case):
        return self.env.reset(seed=self.seed, options={"entry_id": self.entry_id})

    def step(self, action):
        return self.env.step(action)

    def fault_cause(self):
        return self.env.fault_cause()


class FightCensorTests(unittest.TestCase):
    def _play(self, env, descriptor, case):
        """``play_fight`` over ``env`` for ``case`` (its ``environment_seed`` and ``entry`` reach the reset)."""
        from scripts.neural import distill_label_entry as label
        from scripts.neural import search_teacher_entry as entry
        from spire_learn.neural.search_view import View

        view = View(descriptor)

        def plays_transmutation(observation, legal, teacher_result, rng):
            verbs = [int(observation["actions"][index][view.verb]) for index in legal]
            return next(index for index, verb in zip(legal, verbs) if verb != view.end_turn)

        # No teacher search is needed: the chooser plays Transmutation, the one card in hand.
        with patch.object(entry, "_decision", lambda env, observation, legal, *args, **kwargs:
                          entry.DecisionResult("single_legal", legal[0], None, None, 0, None)):
            return entry.play_fight(env, case, view, label._turn_column(descriptor), {"samples": 1},
                                    research_seed=1, chooser=plays_transmutation)

    def _assert_censored(self, fight, decisions):
        self.assertEqual((fight["outcome"], fight["censor_reason"], fight["censor_detail"]),
                         ("censored", "capacity", EXPECTED))
        self.assertEqual((fight["steps"], len(decisions)), (1, 1))

    def test_compact_bounds_fight_censored(self):
        _native()
        from scripts.neural import search_teacher_entry as entry

        document, fixture_entry = _fixture()
        case = {"case_id": document["case"]["case_id"], "entry": fixture_entry,
                "environment_seed": document["probe"]["reset_seed"]}
        with entry._fight_env(case, "train") as (env, descriptor):
            fight, decisions = self._play(env, descriptor, case)
        self._assert_censored(fight, decisions)

    def test_dense_fight_censored(self):
        _, gymnasium = _native()
        document, entry = _fixture()
        case = {"case_id": document["case"]["case_id"], "entry": entry,
                "environment_seed": document["probe"]["reset_seed"]}
        env = gymnasium.StandardCombatEnv(_catalog(entry), partition="train")
        try:
            fight, decisions = self._play(_ScalarFight(env, case["environment_seed"], entry["id"]),
                                          env.observation_spec(), case)
        finally:
            env.close()
        self._assert_censored(fight, decisions)


class PanelCensorTests(unittest.TestCase):
    def test_panel_case_censored(self):
        _native()
        from spire_learn.neural import envs, panel_eval, runner, stream_runner
        from spire_learn.neural.cases import NeuralCase, NeuralCases
        from spire_learn.neural.config import load_neural_config
        from spire_learn.neural.scenario_support import content_sha256, json_value

        document, entry = _fixture()
        parent = _output_parent()
        directory = Path(tempfile.mkdtemp(prefix="panel-censor-", dir=parent))
        # Learn case manifests do not accept a synthetic position: the manifest carries the entry without it and
        # the loaded config's case record is replaced by the positioned one. The raw position is the native input;
        # the catalog check expects the Gym's normalized descriptor of it (_expects_gym_position).
        plain = {key: value for key, value in entry.items() if key != "position"}
        case = {**document["case"], "entry": plain}
        manifest = {"schema": "spire-learn-neural-cases-v1", "split": "selection", "partition": "selection",
                    "cases": [case]}
        panel = {"schema": "spire-learn-standard-panel-v2", "manifest": manifest, "split": "selection",
                 "manifest_sha256": content_sha256(json_value(manifest)), "panel_sha256": "0" * 64,
                 "annotations": {case["case_id"]: {"level": 0, "act": 1, "room_kind": "monster", "tags": []}}}

        def load_config(path):
            config = load_neural_config(path)
            positioned = NeuralCase(case_id=case["case_id"], lineage_id=case["lineage_id"], mode=case["mode"],
                                    environment_seed=case["environment_seed"], cohort=case["cohort"],
                                    entry_id=entry["id"], entry=entry, profile_id=None,
                                    character=entry["character"], ascension=entry["ascension"])
            return replace(config, cases=NeuralCases(config.cases.path, "selection", "selection", (positioned,),
                                                     config.cases.sha256))

        reports = {}

        def evaluate(config, **kwargs):
            report = runner.evaluate_policy(config, **kwargs)
            reports[case["case_id"]] = report
            return report

        deps = {"load_recipe": lambda path: SimpleNamespace(gym_revision=None),
                "build_panel": lambda recipe: panel, "load_config": load_config,
                "preflight": lambda *args, **kwargs: None,
                "create_runtime": lambda config, **kwargs: runner.create_runtime(
                    config, purpose="evaluate", policy_kind="end-turn-last-v1", action_selection="deterministic"),
                "evaluate": evaluate, "summarize": stream_runner.summarize_standard_reports}
        settings = {"action_selection": "deterministic", "case_actions": 8, "case_seconds": 600}
        summary = {"checkpoints": [{"label": "final", "path": str(directory / "unused")}]}
        started = time.monotonic()
        budget = panel_eval.Budget(training=started + 3600, total=started + 3600)
        journal = panel_eval.Journal(directory / "journal.jsonl", time.monotonic, started)
        gate = panel_eval.GpuGate({}, {}, time.monotonic, journal, budget)
        with _expects_gym_position(envs):
            panel_eval.evaluate_panel(summary, deps, {"gym_revision": "unused", "evaluation": settings}, TEMPLATE,
                                      directory / "recipe", directory / "out", budget, gate, time.monotonic, journal,
                                      lambda: None, labels=["final"])
        evaluation = summary["evaluations"]["final"]
        row = evaluation["cases"][case["case_id"]]
        self.assertEqual((row["outcome"], row["censor_reason"], row["censor_detail"]),
                         ("incomplete", "capacity", EXPECTED), reports[case["case_id"]].summary)
        self.assertEqual(evaluation["status"], "complete")
        self.assertEqual(evaluation["summary"]["censored_by_detail"], {"capacity:combat_cards": 1})
        self.assertEqual(stream_runner.fault_censor_reason(reports[case["case_id"]]), "capacity")


# --- --repin-129-dense-run -------------------------------------------------------------------------------------------

def _dense_fixture() -> dict:
    from spire_learn.neural.epoch_import import PINNED_IMPORTS

    document = json.loads(DENSE_RUN_FIXTURE.read_text())
    pins = {"s1_target_checkpoint_sha256": PINNED_IMPORTS["s1"]["target_checkpoint_sha256"],
            "s1_target_summary_sha256": PINNED_IMPORTS["s1"]["target_summary_sha256"],
            "policy_target_summary_sha256": PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]}
    for key, value in pins.items():
        if document.get(key) != value:
            raise AssertionError(f"the dense-run fixture's {key} is not the pinned import's")
    return document


def _imports():
    from spire_learn.neural.epoch_import import IMPORT_ROOT

    base = ROOT / IMPORT_ROOT / "gym-1.2.9"
    return base / "s1", base / "stage2-policy"


def _chunk_args(full, fixture, *, record_replay):
    student, policy = _imports()
    sha = hashlib.sha256((policy / "summary.json").read_bytes()).hexdigest()
    return SimpleNamespace(
        panel=fixture["panel"], character=full.CHARACTER, round=None, smoke=False,
        runs=(fixture["run_index"], 1), seed=fixture["research_seed"], parallel=1,
        combat_player=("student", str(student)),
        noncombat_player=full.parse_noncombat_player(f"stage2:{policy},sha={sha}"),
        priority=(ROOT / full.PRIORITY_PATH).resolve(), teachers=None, record_replay=record_replay,
        search_player=None, search_kinds=None)


class DenseRunTests(unittest.TestCase):
    def setUp(self):
        _native()
        self.fixture = _dense_fixture()
        from scripts.neural import full_run_entry as full

        self.full = full
        if full.run_seed(self.fixture["run_index"], panel=self.fixture["panel"]) != self.fixture["run_seed"]:
            raise AssertionError("the fixture's run seed is not the panel's")

    def test_harness_accepts_capacities(self):
        """Probe (e): ``_check_gym`` and the bridge accept a RunEnv opened with ``capacities``."""
        full = self.full
        shape = self.fixture["shapes"]["fight"]
        _, live_revision, live, _ = full._check_gym(None)
        args = _chunk_args(full, self.fixture, record_replay=False)
        context = full.PlayContext(player_kind="student", teacher=None, checkpoint=None, mapping=None,
                                   priority_path=str(args.priority), gym_revision=live_revision,
                                   panel=self.fixture["panel"], rules_epoch=live.rules_epoch)
        with patch.object(full, "_TEST_RUN_CAPACITIES", {"combat_cards": shape["combat_cards"]}):
            env = full._open_run_env(context)
            try:
                env.reset(seed=self.fixture["run_seed"])
                full._CACHE.clear()
                # The bridge (env.combat_observation_spec() against the compact preset) and the heuristic, with
                # no combat player loaded (``teacher`` builds none here).
                bridge, view, heuristic, player, turn_column = full._resources(
                    replace(context, player_kind="teacher"), env)
                self.assertIsNotNone(bridge)
                self.assertIsNone(player)
                bridge.arrays(env.combat_view()["obs"])
            finally:
                env.close()
                full._CACHE.clear()

    def _play(self, shape_name, *, record_replay):
        full, shape = self.full, self.fixture["shapes"][shape_name]
        output = Path(tempfile.mkdtemp(prefix=f"dense-run-{shape_name}-", dir=_output_parent())) / "run"
        args = _chunk_args(full, self.fixture, record_replay=record_replay)
        full._CACHE.clear()
        try:
            with patch.object(full, "_TEST_RUN_CAPACITIES", {"combat_cards": shape["combat_cards"]}):
                summary = full.run_chunk(args, output)
        finally:
            full._CACHE.clear()
        rows = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
        fights = [json.loads(line) for line in (output / "fights.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        run = rows[0]
        self.assertEqual((run["censored"], run["censor_reason"]), (True, "capacity"))
        detail = run["censor_detail"]
        self.assertEqual((detail["group"], detail["capacity"]), ("combat_cards", shape["combat_cards"]))
        self.assertGreater(detail["required"], shape["combat_cards"])
        self.assertEqual(run["decisions"], shape["k"] + 1)
        self.assertEqual(summary["aggregates"]["censored_by_detail"], {"capacity:combat_cards": 1})
        if record_replay:
            starts = [json.loads(line) for line in (output / "fight_starts.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["start_class"] in ("supported", "unsupported_boundary", "incompatible_replay",
                                                       "censored") for row in starts))
        return run, fights

    def test_run_capacity_censored(self):
        for record_replay in (True, False):
            with self.subTest(record_replay=record_replay):
                run, fights = self._play("fight", record_replay=record_replay)
                self.assertIsNotNone(run["censor_fight"])
                self.assertEqual(fights[-1]["outcome"], "censored")
                self.assertEqual(fights[-1]["censor_detail"], run["censor_detail"])

    def test_run_entering_combat_censored(self):
        if "entering" not in self.fixture["shapes"]:
            self.fail("the dense-run fixture has no entering shape")
        for record_replay in (True, False):
            with self.subTest(record_replay=record_replay):
                run, fights = self._play("entering", record_replay=record_replay)
                self.assertIsNone(run["censor_fight"])
                self.assertTrue(all(row["outcome"] != "censored" for row in fights))


if __name__ == "__main__":
    unittest.main()
