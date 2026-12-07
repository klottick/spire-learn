"""The RS-256 recipe evaluator (stage 3, Task 5; the boss-wall probe's teacher mode; host, stdlib only).

The panel is a real ``run_cases.build_rs_panel`` build over fake ``selection-256`` chunks with Task 2's layout, at a
panel size patched down to 4 runs (one fight each, of public kinds boss, elite, hallway and boss); the Gym env, the
schema, the snapshot and the student are faked through ``recipe_eval_entry.run_eval``'s dependencies, so the panel
loading, play loop and summary are the real code. Teacher mode runs the real ``run_teacher_eval``, worker guard and
``search_teacher_entry.play_fight`` with the real teachers files; only ``_fight_env`` (the Gym) and ``_decision`` (the
search) are faked.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, patch

from scripts.neural import distill_label_entry as label
from scripts.neural import recipe_eval_entry as recipe_eval
from scripts.neural import search_teacher_entry as entry
from spire_learn.neural import run_cases
from spire_learn.neural.contracts import ModelConfig
from spire_learn.neural.search_value_blend import SearchRecord, ValueTelemetry
from spire_learn.neural.worker_faults import WorkerFault
from tests.unit import _search_fakes as fakes
from tests.unit.test_distill_label_runcases import RECORD_MARK, RUN_SEEDS, build_manifest, json_ints
from tests.unit.test_run_cases import scratch, sha, write_chunk
from tests.unit import test_search_teacher_entry as entry_tests
from tests.unit.test_search_teacher_entry import public

GYM = run_cases.RECIPE_GYM_REVISIONS[0]
EPOCH = run_cases.PINNED_CONTRACT.rules_epoch  # the pinned epoch: manifests' and the live Gym's
PANEL = 4
MAPPING = "spire-learn-standard-combat-compact-v1@fp+gym-1.2.4"
SCHEMA = SimpleNamespace(schema_id="spire-gym-standard-combat-compact-v1", schema_fingerprint="f" * 64,
                         descriptor_digest="d" * 64, gym_revision=GYM)
LIVE = SimpleNamespace(rules_epoch=EPOCH, standard_compact_fingerprints={"standard-combat-compact-v1": "fp"})
LEARNER = {"revision": "b" * 40, "dirty": False, "dirty_paths": [], "source": "git"}
# Each panel run's one fight: its public kind and act (panel index i is run i).
KINDS = (("boss", 1), ("elite", 2), ("hallway", 2), ("boss", 2))
TEACHERS_V2 = recipe_eval._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json"
TEACHERS_PROBE = recipe_eval._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-probe.json"
SEED = 2026120203


CARDS = ["padding", "bash", "defend_r", "strike_r", "true_grit"]
# Each panel index's deck as permanent_cards rows (card ids in CARDS), in a deliberately unsorted row order.
DECKS = ([3, 2, 3, 1, 2, 3], [4, 3, 3], [1, 2], [2, 4, 4, 3])


def spec():
    descriptor = fakes.descriptor()
    descriptor["tensors"][0]["columns"].append({"field": "turn"})
    descriptor["tensors"].append({"key": "permanent_cards", "columns": [
        {"field": "card_kind", "vocabulary": "card"}, {"field": "upgrades"}, {"field": "misc"}]})
    descriptor["vocabularies"]["card"] = list(CARDS)
    return {**descriptor, "fingerprint": "fp", "profile_id": "standard-combat-v1"}


def with_deck(observation, cards, *, capacity=8):
    """``observation`` with a public ``permanent_cards`` group holding ``cards`` (then empty rows)."""
    rows = [[card, 0, 0] for card in cards] + [[0, 0, 0]] * (capacity - len(cards))
    return {**observation, "permanent_cards": fakes.Arr(rows),
            "permanent_cards_known": fakes.Arr([[1, 1, 1]] * capacity),
            "permanent_cards_occupied": fakes.Arr([1] * len(cards) + [0] * (capacity - len(cards)))}


def deck_counts(index):
    counts = {}
    for card in DECKS[index]:
        counts[CARDS[card]] = counts.get(CARDS[card], 0) + 1
    return dict(sorted(counts.items()))


class Env:
    """One case's scripted fight, by panel index: 0 a victory, 1 a death, 2 an escape, 3 a public turn that never
    ends (censored by the turn cap). Records what it was loaded and reset with."""

    opened: list = []

    def __init__(self, job):
        self.job, self.actions, self.closed = job, [], False
        self.index = job["panel_index"]
        Env.opened.append(self)

    def observation_spec(self):
        return spec()

    def reset(self, *, seed, options):
        self.reset_with = (seed, options)
        return (with_deck(public(0, verbs=("play_card", "end_turn"), hp=60, potions=("fire_potion",)),
                          DECKS[self.index]), {"phase": "combat"})

    def step(self, action):
        self.actions.append(action)
        live = public(0 if self.index == 3 else len(self.actions), verbs=("play_card", "end_turn"), hp=60,
                      potions=("fire_potion",))
        if self.index == 3 or len(self.actions) < 3:
            return live, 0.0, False, False, {"phase": "combat"}
        reason = ("victory", "death", "escaped")[self.index]
        info = {"phase": "terminal", "terminal_reason": reason}
        if reason != "death":
            info["hp_after_cleanup"] = 41
        end = public(len(self.actions), hp=0 if reason == "death" else 41, cleanup=41)
        return end, {"victory": 1.0, "death": -1.0, "escaped": 0.0}[reason], True, False, info

    def close(self):
        self.closed = True


class Player:
    def __init__(self):
        self.frames = 0

    def act(self, frame, legal):
        self.frames += 1
        return max(legal)


def write_student(root: Path) -> dict:
    checkpoint = root / "student" / "checkpoint-best"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.pt").write_bytes(b"weights")
    return {"training_output": str(root / "student"), "training_summary_sha256": "e" * 64, "chosen_step": 7,
            "chosen_name": "checkpoint-best", "checkpoint": str(checkpoint), "tied_steps": None, "final_step": 7,
            "identity": {"model_id": "m"}}


def dependencies(root: Path, record: dict, **overrides) -> dict:
    template = root / "template.toml"
    template.write_text("# template\n")
    identity = SimpleNamespace(accepted_raw_mode_mappings={"standard-standalone": MAPPING})
    return {"live_contract": lambda: LIVE, "check_gym": lambda data, teacher: ({"revision": GYM}, GYM, LIVE, MAPPING),
            "resolve_student": lambda directory: record,
            "student_model": lambda: (identity, ModelConfig(16, 64, 10_000_000, 3)), "template": template,
            "open_env": Env, "parse_schema": lambda descriptor, revision: SCHEMA,
            "make_player": lambda checkpoint, schema, identity, config: Player(),
            "snapshot": lambda observation, schema: observation, "learner": lambda: dict(LEARNER), **overrides}


def panel_fights(index: int) -> list[dict]:
    kind, act = KINDS[index]
    return [{"kind": kind, "act": act}]


def build_panel(root: Path) -> Path:
    chunk = write_chunk(root, "selection", first=0, count=PANEL, panel="selection-256", round_index=None,
                        policy=run_cases.REPAIRED_POLICY_SHA256, student=run_cases.S1_TRAINING_SUMMARY_SHA256,
                        checkpoint=run_cases.S1_CHECKPOINT_SHA256, fights=panel_fights)
    run_cases.build_rs_panel([chunk], out=root / "rs")
    return root / "rs" / "manifest.json"


class TeacherFight(Env):
    """``Env``'s scripted fight behind ``play_fight``'s interface (``reset(case)``, ``reset_timing``), built as
    ``_fight_env`` builds it (the case, the split and the ``records=`` it loads)."""

    def __init__(self, case, split, records):
        super().__init__({"panel_index": int(case["case_id"].split("/")[1][len("run-"):]), "case_id": case["case_id"]})
        self.case, self.split, self.records, self.reset_timing = case, split, records, None

    def reset(self, case):
        observation, info = super().reset(seed=case["environment_seed"], options={"entry_id": case["entry"]["id"]})
        self.reset_timing = {"cpu_seconds": 0.0, "wall_seconds": 0.0}
        return observation, info


@contextmanager
def fight_env(case, split, *, records=None, env_class=TeacherFight, descriptor=None):
    env = env_class(case, split, records)
    try:
        yield env, descriptor or spec()
    finally:
        env.close()


REFUSAL = "a card read a hidden intent"  # a Gym root refusal class (search_view.ROOT_REFUSAL_CLASSES)


class Decisions:
    """A scripted ``search_teacher_entry._decision``: per case, every third decision is a refused root, the others
    are searched (64 simulations, one branch refusal, 0.25 CPU s). Records each decision's research seed; each searched
    decision logs a ``SearchRecord`` (payload ``case id:step``, ``telemetry`` when given) in ``search_log``."""

    def __init__(self, telemetry=None, before=None):
        self.seeds: dict = {}
        self.payloads: list = []
        self.telemetry, self.before = telemetry, before

    def __call__(self, env, observation, legal, view, teacher, rng, seed, *, search_log=None):
        if self.before is not None:
            self.before()
        self.teacher = teacher
        seeds = self.seeds.setdefault(env.case["case_id"], [])
        seeds.append(seed)
        if len(seeds) % 3 == 2:
            return entry.DecisionResult(REFUSAL, legal[0], None, None, 0, None)
        payload = f"{env.case['case_id']}:{len(seeds) - 1}".encode()
        self.payloads.append(payload)
        search_log.append(SearchRecord(payload, self.telemetry))
        return entry.DecisionResult("searched", max(legal), {str(action): [0.1, 32] for action in legal}, 0.25, 1, 64)


class PanelTestCase(unittest.TestCase):
    """The 4-run RS panel fixture and the student and teacher runners."""

    def setUp(self):
        Env.opened = []
        self.enterContext(patch.object(run_cases, "RS_PANEL_SIZE", PANEL))
        self.root = Path(self.enterContext(scratch()))
        self.manifest = build_panel(self.root)
        self.record = write_student(self.root)

    def run_eval(self, out="out", kinds=None, **overrides):
        return recipe_eval.run_eval(self.manifest, Path("/students/s"), self.root / out, kinds=kinds,
                                    dependencies=dependencies(self.root, self.record, **overrides))

    def run_teacher(self, out="teacher", *, teacher="current-v2", teachers=TEACHERS_V2, seed=SEED, kinds=None,
                    allow=True, decisions=None, env=TeacherFight, descriptor=None, gym_calls=None,
                    output_created=False):
        decisions = Decisions() if decisions is None else decisions

        def check_gym(data, config):
            if gym_calls is not None:
                gym_calls.append(config)
            return {"revision": GYM}, GYM, LIVE, MAPPING

        deps = {"live_contract": lambda: LIVE, "check_gym": check_gym, "learner": lambda: dict(LEARNER),
                "parse_schema": lambda descriptor, revision: SCHEMA}
        with patch.object(entry, "_fight_env", partial(fight_env, env_class=env, descriptor=descriptor)), \
                patch.object(entry, "_decision", decisions):
            return recipe_eval.run_teacher_eval(self.manifest, self.root / out, teacher=teacher, teachers=teachers,
                                                seed=seed, allow_uncalibrated=allow, kinds=kinds,
                                                dependencies=deps, output_created=output_created)

    def loaded_cases(self):
        return [case for shard in json.loads(self.manifest.read_text())["shards"]
                for case in run_cases.load_shard(self.manifest, shard["name"], role="rs-eval", expected_epoch=EPOCH)]

    def assert_no_privileged(self, out: str, extra_seeds=()):
        """No reset seed, record bytes, record seed, run seed or ``extra_seeds`` reaches the summary."""
        loaded = self.loaded_cases()
        data = (self.root / out / "summary.json").read_bytes()
        self.assertNotIn(RECORD_MARK, data)
        self.assertNotIn(b"424242", data)
        for case in loaded:
            self.assertNotIn(case.record, data)
        numbers = set(json_ints(json.loads(data)))
        self.assertFalse(numbers & {case.environment_seed for case in loaded})
        self.assertFalse(numbers & set(RUN_SEEDS))
        self.assertFalse(numbers & set(extra_seeds))


class RecipeEvalTests(PanelTestCase):
    def test_recipe_eval_summary(self):
        summary = self.run_eval()
        self.assertEqual(json.loads((self.root / "out" / "summary.json").read_text()), summary)
        self.assertEqual(summary["schema"], "spire-learn-recipe-eval-v1")
        self.assertEqual(summary["result"], "complete")
        self.assertEqual(summary["manifest_sha256"], sha(self.manifest.read_bytes()))
        self.assertEqual(summary["checkpoint_sha256"],
                         label.checkpoint_sha256(Path(self.record["checkpoint"]))["sha256"])
        self.assertEqual((summary["learner_revision"], summary["dirty"], summary["gym_revision"]),
                         (LEARNER["revision"], False, GYM))
        self.assertEqual(summary["counts"], {"cases": 4, "win": 1, "loss": 1, "escaped": 1, "incomplete": 1})

        # Every case once, in panel order, at its pinned reset seed with its own record.
        loaded = [case for shard in json.loads(self.manifest.read_text())["shards"]
                  for case in run_cases.load_shard(self.manifest, shard["name"], role="rs-eval", expected_epoch=EPOCH)]
        by_id = {case.case_id: case for case in loaded}
        self.assertEqual([env.index for env in Env.opened], list(range(PANEL)))
        for env in Env.opened:
            case = by_id[env.job["case_id"]]
            self.assertEqual(env.reset_with, (run_cases.rs_reset_seed(env.index), {"entry_id": case.entry_id}))
            self.assertEqual(env.job["record"], case.record)
            self.assertTrue(env.closed)
        rows = summary["cases"]
        self.assertEqual(set(rows), set(by_id))
        by_index = {row["panel_index"]: row for row in rows.values()}
        self.assertEqual([by_index[i]["outcome"] for i in range(PANEL)], ["win", "loss", "escaped", "incomplete"])
        self.assertEqual([by_index[i]["steps"] for i in range(PANEL)], [3, 3, 3, recipe_eval.TURN_CAP])
        self.assertEqual(by_index[3]["censor_reason"], "turn_cap")
        self.assertIsNone(by_index[3]["terminal_reason"])
        self.assertEqual((by_index[0]["hp_start"], by_index[0]["max_hp_start"], by_index[0]["hp_after_cleanup"],
                          by_index[0]["hp_end"]), (60, 80, 41, 41))
        self.assertEqual((by_index[1]["hp_end"], by_index[1]["hp_after_cleanup"]), (0, None))
        self.assertEqual(by_index[0]["potions_start"], 1)
        # Per-case CPU and wall timings for the load, the reset and the fight, as plain numbers (Ruling AC).
        self.assertEqual(set(summary["timings"]), set(rows))
        for timing in summary["timings"].values():
            self.assertEqual(set(timing), set(recipe_eval.TIMING_FIELDS))
            self.assertTrue(all(type(value) is float and value >= 0 for value in timing.values()))
            self.assertLessEqual(timing["reset_wall_seconds"], timing["fight_wall_seconds"])
        provenance = summary["provenance"]
        self.assertEqual((provenance["role"], provenance["action_selection"], provenance["partition"]),
                         ("rs-eval", "argmax", "selection"))
        self.assertEqual(provenance["student"]["training_summary_sha256"], "e" * 64)
        self.assertEqual(provenance["panel_identity"]["policy_summary_sha256"], run_cases.REPAIRED_POLICY_SHA256)
        self.assertEqual(provenance["observation"]["gym_revision"], GYM)

        # No reset seed, record bytes, record seed or run seed reaches the summary.
        data = (self.root / "out" / "summary.json").read_bytes()
        self.assertNotIn(RECORD_MARK, data)
        self.assertNotIn(b"424242", data)
        for case in loaded:
            self.assertNotIn(case.record, data)
        numbers = set(json_ints(summary))
        self.assertFalse(numbers & {case.environment_seed for case in loaded})
        self.assertFalse(numbers & set(RUN_SEEDS))

    def test_refusals(self):
        with scratch() as directory:  # a train manifest is never an RS-256 panel
            train = build_manifest(Path(directory))
            with self.assertRaises(run_cases.RunCasesError):
                recipe_eval.load_panel(train, expected_epoch=EPOCH)
        with patch.object(run_cases, "RS_PANEL_SIZE", PANEL + 1), \
                self.assertRaisesRegex(recipe_eval.RecipeEvalError, "exactly once"):
            recipe_eval.load_panel(self.manifest, expected_epoch=EPOCH)
        identity = SimpleNamespace(accepted_raw_mode_mappings={"standard-standalone": "another"})
        with self.assertRaisesRegex(recipe_eval.RecipeEvalError, "mapping"):
            self.run_eval("mapping", student_model=lambda: (identity, ModelConfig(16, 64, 10_000_000, 3)))
        self.assertFalse((self.root / "mapping").exists())

        class OtherView(Env):
            def observation_spec(self):
                return {**spec(), "fingerprint": "other"}

        with self.assertRaisesRegex(recipe_eval.RecipeEvalError, "compact preset"):
            self.run_eval("view", open_env=OtherView)

        # The evaluator's own invariant failures keep their (safe) text; the call stops and writes no summary.
        class Illegal(Player):
            def act(self, frame, legal):
                return 99

        with self.assertRaisesRegex(recipe_eval.PlayFault, "outside the legal set"):
            self.run_eval("illegal", make_player=lambda *args: Illegal())
        self.assertFalse((self.root / "illegal" / "summary.json").exists())

        def leaky(job):
            raise RuntimeError('replay failed near {"seed": 424242}')

        with self.assertRaises(label.RecordFault) as caught:
            self.run_eval("leak", open_env=leaky)
        self.assertNotIn("424242", str(caught.exception))
        self.assertIn("load failed", str(caught.exception))
        self.assertIn("rs256/run-000/", str(caught.exception))

    def test_record_backed_errors_are_withheld(self):
        """A fault is an error, never a loss: reset, step and close errors stop the call with their type and the case
        identity only (a record-backed env's messages may echo record content); no summary is written."""
        secret = 'diverged at record step {"seed": 424242, "steps": [3, 1]}'

        class Broken(Env):
            where = None

            def reset(self, **kwargs):
                if self.where == "reset":
                    raise RuntimeError(secret)
                return super().reset(**kwargs)

            def step(self, action):
                if self.where == "step" and self.index == 2:
                    raise RuntimeError(secret)
                return super().step(action)

            def close(self):
                super().close()
                if self.where == "close":
                    raise RuntimeError(secret)

        for where, operation, index in (("reset", "fight", 0), ("step", "fight", 2), ("close", "close", 0)):
            env = type(f"Broken{where}", (Broken,), {"where": where})
            with self.subTest(where=where), self.assertRaises(label.RecordFault) as caught:
                self.run_eval(f"broken-{where}", open_env=env)
            fault = caught.exception
            self.assertNotIn("424242", str(fault))
            self.assertTrue(fault.__suppress_context__)
            self.assertEqual(fault.operation, operation)
            self.assertIn(f"rs256/run-{index:03d}/", fault.case_id)
            self.assertEqual((fault.shard, fault.local), ("rs-000", index))
            self.assertTrue(fault.error_type.endswith("RuntimeError"))
            self.assertFalse((self.root / f"broken-{where}" / "summary.json").exists())

    def test_manifest_extras_never_reach_the_summary(self):
        data = json.loads(self.manifest.read_text())
        data["identity"]["run_seed"] = 777_777_777_777
        data["rules"]["reset_seed_value"] = 777_777_777_777
        self.manifest.write_text(json.dumps(data))
        summary = self.run_eval()
        self.assertNotIn(b"777777777777", (self.root / "out" / "summary.json").read_bytes())
        self.assertEqual(set(summary["provenance"]["panel_identity"]), set(label.RUN_CASES_IDENTITY))
        self.assertEqual(summary["manifest_sha256"], sha(self.manifest.read_bytes()))

    def test_panel_is_hashed_and_parsed_from_one_snapshot(self):
        from tests.unit.test_distill_label_runcases import snapshot_reads

        original = self.manifest.read_bytes()
        other = json.loads(original)
        other["identity"]["policy_sample"] = not other["identity"]["policy_sample"]
        patcher, reads = snapshot_reads(self, self.manifest, json.dumps(other).encode())
        with patcher:
            panel = recipe_eval.load_panel(self.manifest, expected_epoch=EPOCH)
        self.assertEqual(len(reads), 1)
        self.assertEqual(panel["sha256"], sha(original))
        self.assertEqual(panel["data"], json.loads(original))
        self.assertEqual(len(panel["jobs"]), PANEL)

    def test_cli_refuses_unsafe_arguments(self):
        good = str(self.root / "student")
        for argv, message in (
                (["--manifest", "m.json", "--student", "relative/dir", "--out",
                  "artifacts/development/neural-combat/recipe-eval/x"], "absolute"),
                (["--manifest", "m.json", "--student", good, "--out", "artifacts/elsewhere/x"],
                 "under artifacts/development/neural-combat/"),
                (["--manifest", "m.json", "--student", good, "--out",
                  "artifacts/development/neural-combat/recipe-eval/x"], "inside SPIRE_LEARN_RUNNER_OUTPUT")):
            with self.subTest(argv=argv), self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()) as err, \
                    patch.dict("os.environ", {"SPIRE_LEARN_RUNNER_OUTPUT": str(self.root)}):
                recipe_eval.main(argv)
            self.assertIn(message, err.getvalue())


class TeacherModeTests(PanelTestCase):
    """The search-teacher mode (the boss-wall probe): the summary fields, the kinds filter, the research seeds, the
    CLI and faults."""

    def test_teacher_summary(self):
        calls = []
        decisions = Decisions()
        summary = self.run_teacher(decisions=decisions, gym_calls=calls)
        self.assertEqual(json.loads((self.root / "teacher" / "summary.json").read_text()), summary)
        config, config_sha, calibrated = entry._teacher(TEACHERS_V2, "current-v2", None)
        self.assertEqual(calls, [config])  # the live Gym is checked against this teacher's playouts
        self.assertEqual(decisions.teacher, config)
        self.assertEqual((summary["schema"], summary["result"], summary["panel"], summary["player"]),
                         ("spire-learn-recipe-eval-v2", "complete", "RS-256", "teacher"))
        # The teacher's name, config SHA, the teachers file SHA and the seed replace the checkpoint SHA.
        self.assertNotIn("checkpoint_sha256", summary)
        self.assertEqual((summary["teacher"], summary["teacher_config_sha256"], summary["teachers_sha256"],
                          summary["seed"]), ("current-v2", config_sha, sha(TEACHERS_V2.read_bytes()), SEED))
        self.assertEqual(summary["manifest_sha256"], sha(self.manifest.read_bytes()))
        self.assertEqual((summary["learner_revision"], summary["dirty"], summary["gym_revision"]),
                         (LEARNER["revision"], False, GYM))
        self.assertEqual(summary["counts"], {"cases": 4, "win": 1, "loss": 1, "escaped": 1, "incomplete": 1})
        self.assertEqual((summary["kinds"], summary["panel_cases"]), (None, PANEL))
        self.assertEqual(summary["counts_by_kind"], {
            "boss": {"cases": 2, "win": 1, "loss": 0, "escaped": 0, "incomplete": 1},
            "elite": {"cases": 1, "win": 0, "loss": 1, "escaped": 0, "incomplete": 0},
            "hallway": {"cases": 1, "win": 0, "loss": 0, "escaped": 1, "incomplete": 0}})

        # Every case once, in panel order, on its own record at its pinned reset seed, in the selection partition.
        by_id = {case.case_id: case for case in self.loaded_cases()}
        self.assertEqual([env.index for env in Env.opened], list(range(PANEL)))
        for env in Env.opened:
            case = by_id[env.job["case_id"]]
            self.assertEqual(env.reset_with, (run_cases.rs_reset_seed(env.index), {"entry_id": case.entry_id}))
            self.assertEqual((env.records, env.split), ([case.record], "selection"))
            self.assertTrue(env.closed)
        rows = summary["cases"]
        by_index = {row["panel_index"]: row for row in rows.values()}
        self.assertEqual([by_index[i]["outcome"] for i in range(PANEL)], ["win", "loss", "escaped", "incomplete"])
        self.assertEqual([(by_index[i]["kind"], by_index[i]["act"]) for i in range(PANEL)], list(KINDS))
        self.assertEqual([by_index[i]["steps"] for i in range(PANEL)], [3, 3, 3, recipe_eval.TURN_CAP])
        self.assertEqual((by_index[3]["censor_reason"], by_index[3]["terminal_reason"]), ("turn_cap", None))
        win = by_index[0]
        self.assertEqual((win["hp_start"], win["max_hp_start"], win["hp_after_cleanup"], win["hp_end"],
                          win["potions_start"]), (60, 80, 41, 41, 1))
        self.assertEqual((by_index[1]["hp_end"], by_index[1]["hp_after_cleanup"]), (0, None))
        # Decision counts: of 3 decisions, 2 searched and 1 refused (64 simulations and 1 branch refusal per search).
        self.assertEqual({key: win[key] for key in ("searched_decisions", "single_legal_decisions",
                                                    "refused_decisions", "refusals", "simulations",
                                                    "branch_refusals")},
                         {"searched_decisions": 2, "single_legal_decisions": 0, "refused_decisions": 1,
                          "refusals": {REFUSAL: 1}, "simulations": 128, "branch_refusals": 2})
        capped = by_index[3]
        self.assertEqual((capped["searched_decisions"], capped["refused_decisions"]), (333, 167))
        # The student's fields plus the searched decisions' CPU, per case, as plain numbers.
        student_fields = set(recipe_eval.TIMING_FIELDS)
        for case_id, timing in summary["timings"].items():
            self.assertEqual(set(timing), student_fields | {"search_cpu_seconds"})
            self.assertTrue(all(type(value) is float and value >= 0 for value in timing.values()))
            self.assertEqual(timing["search_cpu_seconds"], 0.25 * rows[case_id]["searched_decisions"])
        timing = summary["timing"]
        self.assertEqual(timing["searched_decisions"], 2 * 3 + 333)
        # The deck at the pinned reset, as card-id counts (never row order), for every case.
        self.assertEqual([by_index[i]["deck_cards"] for i in range(PANEL)], [deck_counts(i) for i in range(PANEL)])
        self.assertEqual(by_index[0]["deck_cards"], {"bash": 1, "defend_r": 2, "strike_r": 3})
        self.assertEqual(list(by_index[0]["deck_cards"]), sorted(by_index[0]["deck_cards"]))
        # CPU, each phase once: the case workers' load + fight (serial here, so inside the driver's process time).
        self.assertNotIn("cpu_seconds", timing)
        worker = sum(row["load_cpu_seconds"] + row["fight_cpu_seconds"] for row in summary["timings"].values())
        self.assertAlmostEqual(timing["worker_cpu_seconds"], worker)
        self.assertGreaterEqual(timing["driver_cpu_seconds"], 0)
        self.assertAlmostEqual(timing["total_cpu_seconds"], timing["driver_cpu_seconds"] + timing["worker_cpu_seconds"])
        self.assertEqual(timing["search_cpu_seconds_per_searched_decision"], 0.25)
        self.assertEqual(timing["total_search_cpu_seconds"], 0.25 * 339)
        provenance = summary["provenance"]
        self.assertEqual((provenance["role"], provenance["action_selection"], provenance["partition"],
                          provenance["parallel"], provenance["seed"]),
                         ("rs-eval", "search-teacher", "selection", 1, SEED))
        self.assertEqual(provenance["teacher"]["config"], entry._teacher_config(config))
        self.assertEqual((provenance["teacher"]["calibrated"], provenance["teacher"]["uncalibrated_allowed"],
                          provenance["teacher"]["playout_backend"]), (False, True, "native"))
        self.assertNotIn("student", provenance)
        self.assertEqual(provenance["panel_identity"]["policy_summary_sha256"], run_cases.REPAIRED_POLICY_SHA256)
        self.assertEqual(provenance["observation"]["gym_revision"], GYM)
        seeds = [seed for case_seeds in decisions.seeds.values() for seed in case_seeds]
        fights = [label.research_seed(SEED, 0, local) for local in range(PANEL)]
        self.assert_no_privileged("teacher", extra_seeds=seeds + fights)

    def test_probe_teachers_run(self):
        for name in ("onemove-10x-v2", "tree-10x-v2"):
            with self.subTest(teacher=name):
                decisions = Decisions()
                summary = self.run_teacher(f"probe-{name}", teacher=name, teachers=TEACHERS_PROBE,
                                           kinds=("boss", "elite"), decisions=decisions)
                config, config_sha, _ = entry._teacher(TEACHERS_PROBE, name, None)
                self.assertEqual(decisions.teacher, config)
                self.assertEqual((summary["teacher"], summary["teacher_config_sha256"], summary["teachers_sha256"]),
                                 (name, config_sha, sha(TEACHERS_PROBE.read_bytes())))
        with self.assertRaisesRegex(recipe_eval.RecipeEvalError, "uncalibrated"):
            self.run_teacher("uncalibrated", allow=False)
        self.assertFalse((self.root / "uncalibrated").exists())

    def test_kinds_filter(self):
        summary = self.run_teacher(kinds=("elite", "boss"))
        self.assertEqual([env.index for env in Env.opened], [0, 1, 3])
        self.assertEqual((summary["kinds"], summary["panel_cases"], summary["counts"]["cases"]),
                         (["boss", "elite"], PANEL, 3))
        self.assertEqual({row["kind"] for row in summary["cases"].values()}, {"boss", "elite"})
        self.assertEqual(set(summary["counts_by_kind"]), {"boss", "elite"})

        # The student path takes the same filter; a filtered student summary is v2 (never G5's RS-256 input).
        Env.opened = []
        student = self.run_eval("student-filtered", kinds=["boss"])
        self.assertEqual([env.index for env in Env.opened], [0, 3])
        self.assertEqual((student["schema"], student["player"], student["kinds"], student["counts"]["cases"]),
                         ("spire-learn-recipe-eval-v2", "student", ["boss"], 2))
        self.assertIn("checkpoint_sha256", student)
        self.assertEqual({(row["kind"], row["act"]) for row in student["cases"].values()}, {("boss", 1), ("boss", 2)})
        self.assertEqual({row["panel_index"]: row["deck_cards"] for row in student["cases"].values()},
                         {0: deck_counts(0), 3: deck_counts(3)})
        self.assertNotIn("cpu_seconds", student["timing"])
        self.assertAlmostEqual(student["timing"]["total_cpu_seconds"],
                               student["timing"]["driver_cpu_seconds"] + student["timing"]["worker_cpu_seconds"])
        # Unfiltered, the student summary stays v1 exactly (no filter fields, no kind per case).
        plain = self.run_eval("student-plain")
        self.assertEqual(plain["schema"], "spire-learn-recipe-eval-v1")
        self.assertFalse({"player", "kinds", "panel_cases", "counts_by_kind"} & set(plain))
        self.assertFalse(any("kind" in row or "deck_cards" in row for row in plain["cases"].values()))
        self.assertIn("cpu_seconds", plain["timing"])  # v1 timing semantics unchanged
        self.assertFalse({"driver_cpu_seconds", "worker_cpu_seconds", "total_cpu_seconds"} & set(plain["timing"]))

        for kinds, message in ((("event",), "no RS-256 case"), (("boss", "nope"), "kinds must be"),
                               (("boss", "boss"), "kinds must be"), ((), "kinds must be")):
            with self.subTest(kinds=kinds), self.assertRaisesRegex(recipe_eval.RecipeEvalError, message):
                recipe_eval.load_panel(self.manifest, kinds, expected_epoch=EPOCH)

    def test_v1_student_needs_no_kind_annotation(self):
        """A panel whose verified annotations carry only what the base evaluator needs (case id and panel index, no
        kind or act) still gives the unfiltered student its v1 summary; teacher mode and --kinds refuse it."""
        data = json.loads(self.manifest.read_text())
        for block in data["shards"]:
            path = self.manifest.parent / "shards" / block["name"] / "annotations.json"
            notes = {entry_id: {key: note[key] for key in ("case_id", "panel_index")}
                     for entry_id, note in json.loads(path.read_text()).items()}
            path.write_text(json.dumps(notes))
            block["annotations_sha256"] = sha(path.read_bytes())
        self.manifest.write_text(json.dumps(data))
        summary = self.run_eval("v1-minimal")
        self.assertEqual((summary["schema"], summary["counts"]["cases"]), ("spire-learn-recipe-eval-v1", PANEL))
        self.assertEqual(summary["manifest_sha256"], sha(self.manifest.read_bytes()))
        with self.assertRaisesRegex(recipe_eval.RecipeEvalError, "no public kind"):
            self.run_eval("v1-filtered", kinds=["boss"])
        with self.assertRaisesRegex(recipe_eval.RecipeEvalError, "no public kind"):
            self.run_teacher("teacher-minimal")
        self.assertFalse((self.root / "teacher-minimal").exists())

    def test_deck_reader(self):
        reader = recipe_eval.DeckReader(spec())
        observation = with_deck(public(0), [3, 1, 3, 2])
        self.assertEqual(reader(observation), {"bash": 1, "defend_r": 1, "strike_r": 2})
        self.assertEqual(reader(with_deck(public(0), [2, 3, 3, 1])), reader(observation))  # order-free
        unknown = {**observation, "permanent_cards_known": fakes.Arr([[0, 1, 1]] + [[1, 1, 1]] * 7)}
        for bad, message in ((with_deck(public(0), [0, 3]), "row 0 has no public card kind"),
                             (with_deck(public(0), [9]), "row 0 has no public card kind"),
                             (unknown, "row 0 has no public card kind"),
                             (with_deck(public(0), []), "empty permanent deck")):
            with self.subTest(message=message), self.assertRaisesRegex(recipe_eval.PlayFault, message):
                reader(bad)
        no_vocabulary = {key: value for key, value in spec()["vocabularies"].items() if key != "card"}
        for descriptor in ({**fakes.descriptor(), "fingerprint": "fp"}, {**spec(), "vocabularies": no_vocabulary}):
            with self.assertRaises(recipe_eval.RecipeEvalError):
                recipe_eval.DeckReader(descriptor)

    def test_deck_is_read_at_the_reset(self):
        """The deck comes from the reset observation as returned, not from a later (possibly reused) buffer."""
        class ChangingDeck(TeacherFight):
            def step(self, action):
                observation, *rest = super().step(action)
                return (with_deck(observation, [4, 4, 4, 4, 4]), *rest)

        summary = self.run_teacher("changing", env=ChangingDeck)
        for row in summary["cases"].values():
            self.assertEqual(row["deck_cards"], deck_counts(row["panel_index"]))

    def test_teachers_file_is_parsed_and_hashed_from_one_snapshot(self):
        from tests.unit.test_distill_label_runcases import snapshot_reads

        copy = self.root / "teachers.json"
        original = TEACHERS_PROBE.read_bytes()
        copy.write_bytes(original)
        other = json.loads(original)
        other["teachers"]["tree-10x-v2"]["config"]["simulations_per_action"] = 33
        decisions = Decisions()
        patcher, reads = snapshot_reads(self, copy, json.dumps(other).encode())
        with patcher:
            summary = self.run_teacher("snapshot", teacher="tree-10x-v2", teachers=copy, decisions=decisions)
        self.assertEqual(len(reads), 1)
        self.assertEqual(summary["teachers_sha256"], sha(original))
        self.assertEqual(decisions.teacher.simulations_per_action, 220)
        self.assertEqual(summary["teacher_config_sha256"], entry._teacher(TEACHERS_PROBE, "tree-10x-v2", None)[1])

    def test_kinds_come_from_the_verified_annotations(self):
        block = json.loads(self.manifest.read_text())["shards"][0]
        path = self.manifest.parent / "shards" / block["name"] / "annotations.json"
        notes = json.loads(path.read_text())
        for note in notes.values():
            note["kind"] = "boss"
        path.write_text(json.dumps(notes))
        with self.assertRaises(run_cases.RunCasesError):
            recipe_eval.load_panel(self.manifest, ("boss",), expected_epoch=EPOCH)

    def test_research_seeds_follow_the_labeller(self):
        first, second, other = Decisions(), Decisions(), Decisions()
        self.run_teacher("a", decisions=first)
        self.run_teacher("b", decisions=second, kinds=("boss",))
        self.run_teacher("c", decisions=other, seed=SEED + 1)
        blocks = {block["name"]: block["index"] for block in json.loads(self.manifest.read_text())["shards"]}
        jobs = {job["case_id"]: job
                for job in recipe_eval.load_panel(self.manifest, annotate=True, expected_epoch=EPOCH)["jobs"]}
        for case_id, seeds in first.seeds.items():
            job = jobs[case_id]
            fight = label.research_seed(SEED, blocks[job["shard"]], job["local"])
            self.assertEqual(fight, label.derive_seed(SEED, job["shard_index"], job["local"]))
            # Decision k's seed is play_fight's (fight seed * FIGHT_CAP + k) mod 2**64, as the labeller's.
            self.assertEqual(seeds, [(fight * recipe_eval.FIGHT_CAP + step) % (1 << 64)
                                     for step in range(len(seeds))])
            self.assertNotEqual(other.seeds[case_id][0], seeds[0])
        # A case's seeds do not depend on the filter; distinct cases get distinct seeds.
        self.assertEqual(set(second.seeds), {case_id for case_id, job in jobs.items() if job["kind"] == "boss"})
        for case_id, seeds in second.seeds.items():
            self.assertEqual(seeds, first.seeds[case_id])
        self.assertEqual(len({seeds[0] for seeds in first.seeds.values()}), PANEL)
        # The plays agree case for case (timings aside).
        a = json.loads((self.root / "a" / "summary.json").read_text())
        b = json.loads((self.root / "b" / "summary.json").read_text())
        for case_id, row in b["cases"].items():
            self.assertEqual(row, a["cases"][case_id])

    def test_teacher_faults_are_errors(self):
        """A fault is an error, never a loss: a Gym error keeps only its type, operation and case (a run record was
        held); the evaluator's own refusals keep their text; the call stops and writes no summary."""
        secret = 'diverged at record step {"seed": 424242, "steps": [3, 1]}'

        @contextmanager
        def leaky_load(case, split, *, records=None):
            raise RuntimeError(secret)
            yield

        class BrokenStep(TeacherFight):
            def step(self, action):
                if self.index == 2:
                    raise RuntimeError(secret)
                return super().step(action)

        with patch.object(entry, "_fight_env", leaky_load), self.assertRaises(WorkerFault) as caught:
            recipe_eval.run_teacher_eval(self.manifest, self.root / "leak", teacher="current-v2",
                                         teachers=TEACHERS_V2, seed=SEED, allow_uncalibrated=True, dependencies={
                                             "live_contract": lambda: LIVE,
                                             "check_gym": lambda data, config: ({"revision": GYM}, GYM, LIVE, MAPPING),
                                             "learner": lambda: dict(LEARNER),
                                             "parse_schema": lambda descriptor, revision: SCHEMA})
        fault = caught.exception
        self.assertNotIn("424242", str(fault))
        self.assertEqual((fault.operation, fault.shard, fault.local), ("load", "rs-000", 0))
        self.assertIn("rs256/run-000/", fault.case_id)
        self.assertTrue(fault.error_type.endswith("RuntimeError"))
        self.assertIn("withheld", fault.traceback_text)
        self.assertFalse((self.root / "leak" / "summary.json").exists())

        with self.assertRaises(WorkerFault) as caught:
            self.run_teacher("broken-step", env=BrokenStep)
        fault = caught.exception
        self.assertNotIn("424242", str(fault))
        self.assertEqual((fault.operation, fault.local), ("fight", 2))
        self.assertFalse((self.root / "broken-step" / "summary.json").exists())

        with self.assertRaises(WorkerFault) as caught:
            self.run_teacher("view", descriptor={**spec(), "fingerprint": "other"})
        self.assertIn("compact preset", caught.exception.error_message)
        self.assertTrue(caught.exception.error_type.endswith("RecipeEvalError"))
        self.assertFalse((self.root / "view" / "summary.json").exists())

    def test_cli_players_are_exclusive(self):
        out = str(self.root / "cli")
        student = str(self.root / "student")
        teacher = ["--teacher", "current-v2", "--teachers", str(TEACHERS_V2), "--seed", str(SEED)]
        refusals = (
            (["--student", student, *teacher], "not allowed with"),
            ([], "one of the arguments --student --teacher is required"),
            (["--student", student, "--seed", "1"], "go with --teacher"),
            (["--student", student, "--parallel", "2"], "go with --teacher"),
            (["--student", student, "--allow-uncalibrated"], "go with --teacher"),
            (["--teacher", "current-v2", "--seed", "1"], "needs --teachers and --seed"),
            (["--teacher", "current-v2", "--teachers", str(TEACHERS_V2)], "needs --teachers and --seed"),
            (["--teacher", "current-v2", "--teachers", str(TEACHERS_V2), "--seed", "-1"], "unsigned 64-bit"),
            ([*teacher, "--kinds", "boss,nope"], "kinds must be"),
            ([*teacher, "--parallel", "0"], "must be positive"))
        with patch.object(recipe_eval, "OUTPUT_ROOT", self.root), patch.dict("os.environ",
                                                                            {"SPIRE_LEARN_RUNNER_OUTPUT": ""}):
            for argv, message in refusals:
                with self.subTest(argv=argv), self.assertRaises(SystemExit), \
                        patch("sys.stderr", io.StringIO()) as err:
                    recipe_eval.main(["--manifest", str(self.manifest), *argv, "--out", out])
                self.assertIn(message, err.getvalue())
            done = {"result": "complete", "counts": {}}
            with patch.object(recipe_eval, "run_teacher_eval", return_value=done) as run, \
                    patch("sys.stdout", io.StringIO()):
                self.assertEqual(recipe_eval.main(["--manifest", str(self.manifest), *teacher, "--allow-uncalibrated",
                                                   "--kinds", "elite,boss", "--parallel", "3", "--out", out]), 0)
            self.assertEqual(run.call_args.kwargs, {"teacher": "current-v2", "teachers": TEACHERS_V2.resolve(),
                                                    "seed": SEED, "allow_uncalibrated": True, "parallel": 3,
                                                    "kinds": ("boss", "elite"), "memory": ANY,
                                                    "output_created": False})
            with patch.object(recipe_eval, "run_eval", return_value=done) as run, patch("sys.stdout", io.StringIO()):
                self.assertEqual(recipe_eval.main(["--manifest", str(self.manifest), "--student", student,
                                                   "--out", out]), 0)
            self.assertEqual(run.call_args.kwargs, {"kinds": None, "output_created": False})



TEACHERS_VALUE = recipe_eval._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-value.json"
# The teacher-mode summary's fields before the value-blend probe (Task 2 adds fields, never changes these).
TEACHER_SUMMARY_KEYS = {"schema", "result", "panel", "player", "manifest_sha256", "teacher", "teacher_config_sha256",
                        "teachers_sha256", "seed", "learner_revision", "dirty", "gym_revision", "counts", "kinds",
                        "panel_cases", "counts_by_kind", "cases", "timings", "timing", "provenance",
                        # Gym v1.2.9 re-pin, Task 4 (Ruling 2): every summary tallies its censors.
                        "censored_by_reason", "censored_by_detail",
                        # Task 5: branch-refused roots, apart from the Gym's refusal classes.
                        "branch_censor_refusals"}
TELEMETRY = ValueTelemetry(created=64, scored_by_net=58, terminal=5, approximated=7, value_refused=1,
                           playout_simulations=0, value_rows=64, gap_sums=(0.25, 0.0, 0.0, 0.0),
                           gap_counts=(2, 0, 0, 0))


def recipe_job(item) -> dict:
    """``_guarded_teacher_job``'s shape in a spawned worker: whether this worker's initializer ran first."""
    import os

    job, _ = item
    return {"case_id": job, "pid": os.getpid(), "initialised": entry_tests._WORKER_STATE.get("initialised")}


class TeacherEvidenceTests(PanelTestCase):
    """The value-blend summary, the payload digest, the worker initializer, exclusive output and memory evidence."""

    def loaded(self):
        return Mock(return_value=SimpleNamespace(load_timing={"cpu_seconds": 1.5, "wall_seconds": 2.5}))

    def test_value_blend_summary_fields(self):
        from spire_learn.neural.run_cases import S1_CHECKPOINT_SHA256

        loads = self.loaded()
        decisions = Decisions(TELEMETRY, before=lambda: self.assertEqual(loads.call_count, 1))
        with patch.object(entry, "value_fn_for", loads), patch.dict(entry._WORKER_LOADS, clear=True):
            summary = self.run_teacher("value", teacher="value-s1-l100", teachers=TEACHERS_VALUE, decisions=decisions)
        config, config_sha, _ = entry._teacher(TEACHERS_VALUE, "value-s1-l100", None)
        loads.assert_called_once_with(config)  # once, eagerly, before the first decision
        self.assertEqual(decisions.teacher, config)
        self.assertEqual((summary["teacher_config_sha256"], summary["provenance"]["teacher"]["config"]),
                         (config_sha, config.as_json()))
        total = sum([TELEMETRY] * 339, ValueTelemetry())
        self.assertEqual(summary["value_blend"], {
            "student": entry_tests.S1_DIR, "checkpoint_sha256": S1_CHECKPOINT_SHA256,
            "training_summary_sha256": entry_tests.S1_SUMMARY_SHA, "lambda": 1.0, "samples": 0, "value_samples": 32,
            "telemetry": total.as_dict(), "searched_decisions": 339, "search_cpu_seconds_per_searched_decision": 0.25,
            "model_loads": [{"cpu_seconds": 1.5, "wall_seconds": 2.5, "reused": False}], "workers": 1})
        self.assertEqual(summary["timing"]["search_cpu_seconds_per_searched_decision"], 0.25)
        self.assertEqual(set(summary), TEACHER_SUMMARY_KEYS | {"search_payload_sha256", "memory_evidence",
                                                               "value_blend"})
        # The worker's model load is never charged to a case: the fight timings are play_fight's alone.
        self.assertTrue(all(timing["search_cpu_seconds"] == 0.25 * summary["cases"][case]["searched_decisions"]
                            for case, timing in summary["timings"].items()))

    def test_payload_digest_present_and_additive(self):
        decisions = Decisions()
        summary = self.run_teacher(decisions=decisions)
        self.assertEqual(set(summary), TEACHER_SUMMARY_KEYS | {"search_payload_sha256", "memory_evidence"})
        # Every searched decision's payload, in panel (case) then decision order, newline-terminated.
        self.assertEqual(len(decisions.payloads), 339)
        self.assertEqual(summary["search_payload_sha256"],
                         sha(b"".join(payload + b"\n" for payload in decisions.payloads)))
        self.assertEqual(decisions.payloads[:2], [b"rs256/run-000/fight-000:0", b"rs256/run-000/fight-000:2"])
        filtered = self.run_teacher("filtered", kinds=("boss",), decisions=Decisions())
        self.assertNotEqual(filtered["search_payload_sha256"], summary["search_payload_sha256"])
        self.assertNotIn("value_blend", summary)

    def test_worker_results_carry_records_and_loads(self):
        """Spawned workers run the initializer before any case; serially the driver is the one worker."""
        teacher = entry._teacher(TEACHERS_VALUE, "value-s1-l050", None)[0]
        items = [(f"case-{index}", None) for index in range(4)]
        with patch.object(entry, "init_search_worker", entry_tests.fake_init), \
                patch.object(recipe_eval, "_guarded_teacher_job", recipe_job):
            spawned = list(recipe_eval._teacher_results(items, 2, teacher=teacher))
            entry_tests._WORKER_STATE.clear()
            serial = list(recipe_eval._teacher_results(items[:2], 1, teacher=teacher))
        import os

        self.assertEqual([result["case_id"] for result in spawned], [item for item, _ in items])
        for result in spawned:
            self.assertNotEqual(result["pid"], os.getpid())
            self.assertEqual(result["initialised"], [result["pid"], 0.5])
        self.assertEqual([result["initialised"] for result in serial], [[os.getpid(), 0.5]] * 2)
        # A case result carries its search records and the worker's model load through the real job.
        loads = self.loaded()
        with patch.object(entry, "value_fn_for", loads), patch.dict(entry._WORKER_LOADS, clear=True), \
                patch.object(entry, "_fight_env", partial(fight_env, env_class=TeacherFight)), \
                patch.object(entry, "_decision", Decisions(TELEMETRY)):
            entry.init_search_worker(teacher)
            panel = recipe_eval.load_panel(self.manifest, annotate=True, expected_epoch=EPOCH)
            job = recipe_eval.teacher_jobs(panel["jobs"][:1], SEED)[0]
            context = recipe_eval.TeacherContext(teacher=teacher, expected_view="fp", split="selection")
            result = recipe_eval._guarded_teacher_job((job, context))
        self.assertEqual(result["model_load"], {"pid": os.getpid(), "cpu_seconds": 1.5, "wall_seconds": 2.5,
                                                "reused": False})
        self.assertEqual([record.payload for record in result["search_records"]],
                         [b"rs256/run-000/fight-000:0", b"rs256/run-000/fight-000:2"])
        # A failed load stops the case with its own text (never a broken pool, never withheld as a record fault).
        loads.side_effect = ValueError("the student checkpoint differs from its pinned sha256")
        with patch.object(entry, "value_fn_for", loads), patch.dict(entry._WORKER_LOADS, clear=True), \
                patch.dict(entry._VALUE_FNS, clear=True):
            entry.init_search_worker(teacher)
            with self.assertRaises(WorkerFault) as caught:
                recipe_eval._guarded_teacher_job((job, context))
        self.assertIn("pinned sha256", caught.exception.error_message)

    def test_memory_evidence_and_resource_failure(self):
        from concurrent.futures.process import BrokenProcessPool

        from spire_learn.neural import run_evidence

        for item in entry_tests.fake_cgroup(self.root):
            self.enterContext(item)
        group = self.root / "cgroup" / "runner.scope"
        memory = run_evidence.MemoryEvidence.start()
        snapshot = {"cgroup": "/runner.scope", "memory_peak_bytes": 123456, "oom_kill_increase": 0}
        self.assertEqual(memory.snapshot(), snapshot)  # a pre-existing positive oom_kill is the baseline
        (group / "memory.events").write_text("low 0\nhigh 0\nmax 9\noom 6\noom_kill 5\noom_group_kill 0\n")
        (group / "memory.peak").write_text("999999\n")
        self.assertEqual(memory.snapshot(), {"cgroup": "/runner.scope", "memory_peak_bytes": 999999,
                                             "oom_kill_increase": 3})
        # Unreadable counters are nulls, never guesses.
        (group / "memory.peak").unlink()
        (group / "memory.events").write_text("oom 6\n")
        self.assertEqual(memory.snapshot(), {"cgroup": "/runner.scope", "memory_peak_bytes": None,
                                             "oom_kill_increase": None})
        for text in ("12:memory:/legacy\n", "0::/../escape\n"):  # cgroup v1 only, or a path leaving the tree
            with self.subTest(cgroup=text):
                (self.root / "proc" / "cgroup").write_text(text)
                self.assertEqual(run_evidence.MemoryEvidence.start().snapshot(),
                                 {"cgroup": None, "memory_peak_bytes": None, "oom_kill_increase": None})
        entry_tests.fake_cgroup(self.root)  # restore the tree
        # Summaries carry the snapshot.
        summary = self.run_teacher("with-memory")
        self.assertEqual(summary["memory_evidence"], snapshot)

        # A broken worker pool propagates out of the evaluation with no summary.
        def broken(items, parallel, *, teacher=None):
            raise BrokenProcessPool("A process in the process pool was terminated abruptly")
            yield  # pragma: no cover

        with patch.object(recipe_eval, "_teacher_results", broken), self.assertRaises(BrokenProcessPool):
            self.run_teacher("broken")
        self.assertFalse((self.root / "broken" / "summary.json").exists())

        # main writes resource-failure.json (the evidence and the exception) and exits non-zero.
        out = self.root / "cli"
        seen = []

        def run(manifest, out, **kwargs):
            seen.append(kwargs["memory"])
            out.mkdir()
            raise BrokenProcessPool("A process in the process pool was terminated abruptly")

        argv = ["--manifest", str(self.manifest), "--teacher", "current-v2", "--teachers", str(TEACHERS_V2),
                "--seed", str(SEED), "--allow-uncalibrated", "--out", str(out)]
        with patch.object(recipe_eval, "OUTPUT_ROOT", self.root), \
                patch.dict("os.environ", {"SPIRE_LEARN_RUNNER_OUTPUT": ""}), \
                patch.object(recipe_eval, "run_teacher_eval", run), patch("sys.stderr", io.StringIO()) as err:
            self.assertNotEqual(recipe_eval.main(argv), 0)
        self.assertIsInstance(seen[0], run_evidence.MemoryEvidence)
        self.assertEqual(json.loads((out / "resource-failure.json").read_text()), {
            **snapshot, "error_type": "concurrent.futures.process.BrokenProcessPool",
            "error": "A process in the process pool was terminated abruptly"})
        self.assertIn("resource-failure.json", err.getvalue())
        self.assertFalse((out / "summary.json").exists())

    def test_exclusive_output(self):
        import time

        out = self.root / "exclusive"
        seen = []
        done = {"result": "complete", "counts": {}}

        def run(manifest, out, **kwargs):
            seen.append((sorted(path.name for path in out.iterdir()) if out.exists() else None,
                         kwargs["output_created"]))
            return done

        argv = ["--manifest", str(self.manifest), "--teacher", "current-v2", "--teachers", str(TEACHERS_V2),
                "--seed", str(SEED), "--allow-uncalibrated", "--out", str(out)]
        with patch.object(recipe_eval, "OUTPUT_ROOT", self.root), \
                patch.dict("os.environ", {"SPIRE_LEARN_RUNNER_OUTPUT": ""}), \
                patch.object(recipe_eval, "run_teacher_eval", run), patch("sys.stdout", io.StringIO()):
            # Without the flag nothing changes: the evaluation creates its own --out, with no launch record.
            self.assertEqual(recipe_eval.main(argv), 0)
            self.assertEqual(seen, [(None, False)])
            before = time.time_ns()
            self.assertEqual(recipe_eval.main([*argv, "--exclusive-output"]), 0)
            self.assertEqual(seen[1], (["launch.json"], True))  # written before any result
            launch = json.loads((out / "launch.json").read_text())
            self.assertEqual(launch, {"entry": "scripts/neural/recipe_eval_entry.py",
                                      "argv": [*argv, "--exclusive-output"], "inode": out.stat().st_ino,
                                      "start_time_ns": launch["start_time_ns"]})
            self.assertGreaterEqual(launch["start_time_ns"], before)
            for target in (out, self.root / "missing" / "exclusive"):
                with self.subTest(target=target), self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                    recipe_eval.main([*argv[:-1], str(target), "--exclusive-output"])
            self.assertEqual(json.loads((out / "launch.json").read_text()), launch)
            self.assertFalse((self.root / "missing").exists())
            self.assertEqual(len(seen), 2)
            # Student mode takes the flag too.
            student = self.root / "exclusive-student"
            with patch.object(recipe_eval, "run_eval", lambda manifest, student, out, **kwargs: run(manifest, out,
                                                                                                    **kwargs)):
                self.assertEqual(recipe_eval.main(["--manifest", str(self.manifest), "--student", str(self.root),
                                                   "--out", str(student), "--exclusive-output"]), 0)
            self.assertEqual(seen[2], (["launch.json"], True))
        # The real evaluation writes into the directory the flag created.
        summary = self.run_teacher("exclusive", output_created=True)
        self.assertEqual(json.loads((out / "summary.json").read_text()), summary)
        self.assertEqual(json.loads((out / "launch.json").read_text()), launch)
        with self.assertRaises(FileNotFoundError):
            self.run_teacher("never-created", output_created=True)
        # A directory without the flag's launch.json is not the flag's directory.
        (self.root / "no-launch").mkdir()
        with self.assertRaisesRegex(FileNotFoundError, "launch.json"):
            self.run_teacher("no-launch", output_created=True)
        self.assertEqual(list((self.root / "no-launch").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
