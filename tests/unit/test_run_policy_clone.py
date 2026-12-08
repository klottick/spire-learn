"""Host-only checks for the round-0 datasets."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.neural.test_run_policy import make_row

EPOCH = "gym-1.2.4"  # these chunks' recorded epoch and the loads' expected one (historical round-0 work)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def clone_row(run="run0", **changes):
    return {
        "run": run, "decision": 1, "type": "emerald_reward", "partition": "train", "round": 0,
        "clone": True, "rule": "heuristic:rewards:leave", "policy_summary_sha256": "a" * 64,
        "record": make_row(0).state.to_json(), "return_before": 4,
        "options": [{"kind": "key", "ident": "emerald"}, {"kind": "skip", "ident": "skip", "extra2": [0.5]}],
        "chosen": 1, **changes,
    }


def write_chunk(path, rows, policy=(), *, censored=(), epoch=EPOCH, reasons=None):
    """A completed round-0 chunk recorded in rules epoch ``epoch`` (none when None); ``reasons`` maps a censored run
    to its ``censor_reason``."""
    path.mkdir()
    write_rows(path / "clone_decisions.jsonl", rows)
    write_rows(path / "policy_decisions.jsonl", policy)
    run_ids = sorted({row["run"] for row in (*rows, *policy)})
    write_rows(path / "runs.jsonl", [
        {"run_id": run, "episode_return": 10, "reward_events": {"progress": 10}, "censored": run in censored,
         **({"censor_reason": (reasons or {}).get(run, "fight_cap")} if run in censored else {})}
        for run in run_ids
    ])
    provenance = {
        "partition": "train", "panel": {"name": "stage2-train", "round": 0},
        "character": "ironclad", "noncombat_player": {"kind": "stage1", "arm": "full", "keys": "on"},
        "stage1": {"policy_summary_sha256": (*rows, *policy)[0]["policy_summary_sha256"]},
        "gym_build": "synthetic",
    }
    if epoch is not None:
        provenance["rules_epoch"] = epoch
    (path / "summary.json").write_text(json.dumps({
        "schema": "spire-learn-full-run-v1", "aggregates": {"runs": len(run_ids)}, "provenance": provenance,
    }), encoding="utf-8")
    return path


class CloneTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "chunk"

    def test_clone_refuses_non_train(self):
        from spire_learn.neural.run_policy import build_clone_rows

        for stream in ("clone_decisions", "policy_decisions"):
            with self.subTest(stream=stream), tempfile.TemporaryDirectory() as directory:
                row = clone_row(partition="selection")
                chunk = write_chunk(Path(directory) / "chunk", [row] if stream == "clone_decisions" else [],
                                    [row] if stream == "policy_decisions" else [])
                with self.assertRaisesRegex(ValueError, "train"):
                    build_clone_rows([chunk], expected_epoch=EPOCH)

    def test_clone_drops_single_option_rows_counted(self):
        from spire_learn.neural.run_policy import build_clone_rows

        row = clone_row()
        single = clone_row(decision=2, options=row["options"][:1], chosen=0)
        policy = {**row, "decision": 3, "type": "card_reward", "rule": "policy:card_reward", "clone": False}
        duplicate = {**policy, "decision": 1}
        rows = build_clone_rows([write_chunk(self.path, [row, single], [policy, duplicate])], expected_epoch=EPOCH)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.dropped_single_option, {"emerald_reward": 1})
        self.assertEqual([(item.decision, item.return_to_go) for item in rows.value_rows], [(1, 6), (2, 6), (3, 6)])

    def test_clone_label_is_rule_choice(self):
        from spire_learn.neural.run_policy import build_clone_rows

        [row] = build_clone_rows([write_chunk(self.path, [clone_row()])], expected_epoch=EPOCH)
        self.assertEqual(row.chosen, 1)
        self.assertEqual(row.options[row.chosen].ident, "skip")
        self.assertIsNone(row.options[row.chosen].action)
        self.assertEqual(row.options[row.chosen].extra2, (0.5,))

    def test_round0_config_pins_and_refuses_unknown_keys(self):
        from spire_learn.neural.run_policy import load_round0_config, load_run_policy_config

        shipped = Path(__file__).resolve().parents[2] / "configs/neural/run-decisions/run-policy-ironclad-s2-round0.toml"
        config = load_round0_config(shipped)
        self.assertEqual(
            (config.clone_weight, config.expert_weight, config.return_weight, config.clone_holdout_share, config.seed),
            (1.0, 1.0, 0.5, 0.1, 20261202),
        )
        with self.assertRaisesRegex(ValueError, "unknown config keys"):
            load_run_policy_config(shipped)
        self.path.write_text("typo = 123\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown config keys"):
            load_round0_config(self.path)

    def test_entry_records_completed_chunk_provenance(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from scripts.neural import run_policy_clone_entry as entry
        from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT
        from spire_learn.neural.run_policy import ADOPTED_V3_SHA

        chunk = write_chunk(self.path, [clone_row(policy_summary_sha256=ADOPTED_V3_SHA)])
        provenance = json.loads((chunk / "summary.json").read_bytes())["provenance"]
        config = chunk.parent / "config.toml"
        config.write_text("", encoding="utf-8")
        output = chunk.parent / "output"
        report = {"status": "complete", "chosen": {}, "clone_counts": {}, "clone_census": {}}
        # gym-1.2.9 holds clone training (test_epoch_guards); these are gym-1.2.4 chunks, so pin that epoch here.
        with patch.object(entry, "train_round0", return_value=report) as train, \
                patch.object(entry, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT), \
                patch.object(entry, "_learner_state", return_value={"dirty": False}), redirect_stdout(StringIO()):
            self.assertEqual(entry.main([
                "--config", str(config), "--clone-runs", str(chunk), "--expert", "expert", "--adopted", "adopted",
                "--adopted-sha", ADOPTED_V3_SHA, "--output", str(output),
            ]), 0)
        self.assertEqual(train.call_args.args[1].chunks[0]["provenance"], provenance)
        self.assertEqual(train.call_args.kwargs["provenance"]["learner"], {"dirty": False})
        self.assertEqual(train.call_args.kwargs["adopted_sha"], ADOPTED_V3_SHA)
        self.assertEqual(train.call_args.kwargs["expected_epoch"], EPOCH)  # a host tool: the pinned epoch

    def test_censored_runs_keep_clone_labels_but_exclude_returns(self):
        from spire_learn.neural.run_policy import build_clone_rows

        censor = clone_row("censored")
        duplicate = {**censor, "clone": False}
        policy_only = {**duplicate, "decision": 2}
        chunk = write_chunk(self.path, [censor, clone_row("complete")], [duplicate, policy_only],
                            censored={"censored"})
        rows = build_clone_rows([chunk], expected_epoch=EPOCH)
        self.assertEqual([row.run for row in rows], ["censored", "complete"])
        self.assertEqual([row.run for row in rows.value_rows], ["complete"])
        self.assertEqual(rows.return_censored_runs, 1)
        self.assertEqual(rows.return_censored_rows, 2)

    def test_return_training_excludes_holdout_runs(self):
        from spire_learn.neural.run_policy import Round0Config, build_clone_rows, round0_holdout

        config = Round0Config()
        runs = {False: [], True: []}
        for i in range(100):
            run = f"run{i}"
            runs[round0_holdout(run, config)].append(run)
        train, holdout, policy_only = runs[False][0], *runs[True][:2]
        policy = clone_row(policy_only, type="card_reward", rule="policy:card_reward", clone=False)
        rows = build_clone_rows([write_chunk(self.path, [clone_row(train), clone_row(holdout)], [policy])],
                                expected_epoch=EPOCH)
        self.assertEqual([row.run for row in rows.return_training_rows(config)], [train])

    def test_refuses_missing_chunk_summary(self):
        from spire_learn.neural.run_policy import RunPolicyError, build_clone_rows

        chunk = write_chunk(self.path, [clone_row()])
        (chunk / "summary.json").unlink()
        with self.assertRaisesRegex(RunPolicyError, "summary.json"):
            build_clone_rows([chunk], expected_epoch=EPOCH)

    def test_refuses_wrong_panel_or_incomplete_chunk(self):
        from spire_learn.neural.run_policy import RunPolicyError, build_clone_rows

        chunk = write_chunk(self.path, [clone_row()])
        path = chunk / "summary.json"
        original = path.read_bytes()
        for section, key, value in (("provenance", "panel", {"name": "selection-256", "round": 0}),
                                    ("aggregates", "runs", 2)):
            with self.subTest(section=section):
                summary = json.loads(original)
                summary[section][key] = value
                path.write_text(json.dumps(summary), encoding="utf-8")
                with self.assertRaisesRegex(RunPolicyError, "completed round-0|run count"):
                    build_clone_rows([chunk], expected_epoch=EPOCH)

    def test_legacy_map_options_are_ignored_for_return_targets(self):
        from spire_learn.neural.run_policy import build_clone_rows

        policy = clone_row(decision=2, type="map", rule="map:path-rules-v1", return_before=7,
                           options=[{"kind": "map_node", "ident": "monster", "extra": [2, 3, None]}],
                           chosen=0, clone=False)
        rows = build_clone_rows([write_chunk(self.path, [clone_row()], [policy])], expected_epoch=EPOCH)
        self.assertEqual(len(rows), 1)
        self.assertEqual([(row.decision, row.return_to_go) for row in rows.value_rows], [(1, 6), (2, 3)])

    def test_clone_refuses_null_option_extra(self):
        from spire_learn.neural.run_policy import RunPolicyError, build_clone_rows

        row = clone_row(type="map", options=[
            {"kind": "map_node", "ident": "monster", "extra": [2, 3, None]},
            {"kind": "map_node", "ident": "event", "extra": [3, 3, 0]},
        ])
        with self.assertRaisesRegex(RunPolicyError, "clone_decisions.*option"):
            build_clone_rows([write_chunk(self.path, [row])], expected_epoch=EPOCH)

    def test_value_row_requires_only_return_fields(self):
        from spire_learn.neural.run_policy import build_clone_rows

        fields = ("run", "decision", "record", "return_before", "partition", "round", "policy_summary_sha256")
        policy = {key: value for key, value in clone_row(decision=2).items() if key in fields}
        rows = build_clone_rows([write_chunk(self.path, [clone_row()], [policy])], expected_epoch=EPOCH)
        self.assertEqual([(row.decision, row.return_to_go) for row in rows.value_rows], [(1, 6), (2, 6)])

    def test_trainer_entries_report_tracebacks(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from scripts.neural import run_policy_clone_entry, run_policy_pg_entry
        from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT
        from tests.support import lift_training_holds

        for entry, extra in (
            (run_policy_clone_entry, ["--clone-runs", "chunk", "--expert", "expert", "--adopted", "adopted",
                                      "--adopted-sha", "unused"]),
            (run_policy_pg_entry, ["--rollouts", "chunk", "--parent", "parent", "--reference", "reference",
                                   "--round", "1", "--combat-checkpoint", "0" * 64]),
        ):
            # The training holds (test_training_holds) would refuse first; lift these two trainers' holds to reach
            # the missing config. The PG entry's --rollouts route is the legacy (gym-1.2.4) one.
            with self.subTest(entry=entry.__name__), redirect_stderr(StringIO()) as stderr, \
                    patch.object(run_policy_pg_entry, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT), \
                    lift_training_holds("pg", "round0_clone"):
                code = entry.main(["--config", str(self.path / "missing.toml"), "--output", "output", *extra])
                self.assertEqual(code, 1)
                self.assertIn("Traceback (most recent call last):", stderr.getvalue())
                self.assertIn("FileNotFoundError", stderr.getvalue())

    def test_value_row_refuses_invalid_return_fields(self):
        from spire_learn.neural.run_policy import RunPolicyError, build_clone_rows

        for field, value in (("decision", True), ("decision", -1), ("round", False),
                             ("policy_summary_sha256", "b" * 64), ("return_before", "4"),
                             ("return_before", float("inf")), ("record", {})):
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as directory:
                policy = clone_row(decision=2)
                policy[field] = value
                chunk = write_chunk(Path(directory) / "chunk", [clone_row()], [policy])
                with self.assertRaises(RunPolicyError):
                    build_clone_rows([chunk], expected_epoch=EPOCH)


class Round0CoverageTests(unittest.TestCase):
    def check_coverage(self, waive):
        from spire_learn.neural.run_policy import ADOPTED_V3_SHA, CloneRows, train_round0
        from spire_learn.neural.run_record import CLONE_TYPES

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "round0.toml"
            config.write_text("waive_zero_types = " + json.dumps(list(CLONE_TYPES) if waive else []))
            rows = CloneRows(rules_epoch="gym-1.2.4")
            rows.parent_shas.add(ADOPTED_V3_SHA)
            train_round0(config, rows, root, root, root / "output", expected_epoch="gym-1.2.4")

    def test_round0_refuses_zero_row_type(self):
        from spire_learn.neural.run_policy import RunPolicyError

        with self.assertRaisesRegex(RunPolicyError, "zero clone-train rows.*emerald_reward"):
            self.check_coverage(False)

    def test_round0_waive_zero_types(self):
        with self.assertRaisesRegex(FileNotFoundError, "ironclad.jsonl"):
            self.check_coverage(True)
