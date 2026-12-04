"""The capacity probe (Gym v1.2.9 re-pin, Task 4 Step 1 cases (a)-(c)) over fake Gym envs; never imports the Gym."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.neural import capacity_probe_entry as probe

CAPACITY = {"group": "combat_cards", "required": 1025, "capacity": 1024}
SPEC = {"tensors": [{"key": "actions", "fields": ["target", "verb"]}],
        "vocabularies": {"verb": ["end_turn", "play_card", "use_potion"]}}


class Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class RunFaultError(RuntimeError):
    pass


class BatchFaultError(RunFaultError):
    pass


def observation(batched: bool) -> dict:
    rows = {"combat_cards_occupied": [1] * 999 + [0] * 25, "action_mask": [1, 0, 1],
            "actions": [[0, 0], [0, 1], [0, 1]]}  # slot 1 is an illegal play_card, slot 2 the legal one
    return {key: Array([value] if batched else value) for key, value in rows.items()}


class FakeGym:
    """``spire_lab`` with a scalar and a vector Standard combat env that fault on the first card play."""

    def __init__(self, *, close_error: BaseException | None = None):
        self.constructed, self.steps, self.closed = [], [], []
        gym = self

        class StandardCombatEnv:
            def __init__(self, catalog, **kwargs):
                gym.constructed.append(("StandardCombatEnv", catalog, kwargs))
                self.frozen = False

            def observation_spec(self):
                return SPEC

            def reset(self, *, seed=None, options=None):
                assert (seed, options) == (probe.RESET_SEED, None)
                return observation(False), {}

            def step(self, action):
                gym.steps.append(("scalar", action))
                if self.frozen:
                    raise RunFaultError("Run is faulted")
                self.frozen = True
                error = RunFaultError("post-step combat encoding failed")
                raise error

            def fault_cause(self):
                return {"kind": "Capacity", "message": "Run capacity exceeded", "capacity": dict(CAPACITY)}

            def close(self):
                gym.closed.append("StandardCombatEnv")
                if close_error is not None:
                    raise close_error

        class StandardCombatVectorEnv:
            def __init__(self, catalog, num_envs, **kwargs):
                gym.constructed.append(("StandardCombatVectorEnv", catalog, {"num_envs": num_envs, **kwargs}))

            def observation_spec(self):
                return SPEC

            def reset(self, *, seed=None, options=None):
                assert (seed, options) == ([probe.RESET_SEED], {"entry_ids": [probe.ENTRY_ID]})
                return observation(True), {}

            def step(self, actions):
                gym.steps.append(("vector", actions))
                error = BatchFaultError("post-step combat encoding failed")
                error.operation, error.policy = "step", "freeze"
                error.slots = ({"slot": 0, "stage": "encode", "committed": True, "capacity": dict(CAPACITY)},)
                raise error

            def fault_cause(self, slot):
                assert slot == 0
                return {"kind": "Capacity", "message": "Run capacity exceeded", "capacity": dict(CAPACITY)}

            def close(self):
                gym.closed.append("StandardCombatVectorEnv")

        package = ModuleType("spire_lab")
        package._native = SimpleNamespace(build_info=lambda: {"revision": "7130cd1", "dirty": False})
        package.gymnasium = ModuleType("spire_lab.gymnasium")
        package.gymnasium.StandardCombatEnv = StandardCombatEnv
        package.gymnasium.StandardCombatVectorEnv = StandardCombatVectorEnv
        numpy = SimpleNamespace(int64="int64", asarray=lambda values, dtype=None: ("array", dtype, list(values)))
        self.modules = {"spire_lab": package, "spire_lab._native": package._native,
                        "spire_lab.gymnasium": package.gymnasium, "numpy": numpy}


class CapacityProbeTests(unittest.TestCase):
    def run_probe(self, gym: FakeGym, argv=()) -> tuple[int, Path]:
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.dict(sys.modules, gym.modules), patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": str(output)}), \
                contextlib.redirect_stdout(io.StringIO()):
            code = probe.main(list(argv))
        return code, output

    def test_fixture_is_the_planned_capacity_entry(self):
        entry = probe.standalone_entry()
        deck = [row["card"] for row in entry["deck"]]
        self.assertEqual((deck.count("strike"), deck.count("transmutation"), len(deck)), (998, 1, 999))
        self.assertTrue(all(row == {"card": row["card"], "upgrades": 0, "misc": 0} for row in entry["deck"]))
        self.assertEqual((entry["character"], entry["ascension"], entry["encounter"], entry["hp"], entry["max_hp"]),
                         ("ironclad", 20, "jaw_worm", 999, 999))
        self.assertEqual(entry["position"]["player"], {"energy": 26})
        self.assertEqual([row["card"] for row in entry["position"]["piles"]["hand"]], ["transmutation"])
        self.assertEqual([row["card"] for row in entry["position"]["piles"]["draw"]], ["strike"] * 998)
        self.assertEqual((entry["relics"], entry["potions"]), ([], [None, None]))
        self.assertEqual(probe.catalog()["entries"], [entry])
        # 999 rows at reset plus 26 created cards overflow the 1,024 combat_cards rows of both layouts.
        self.assertGreater(len(deck) + probe.ENERGY, 1024)

    def test_probe_records_cases_a_to_c(self):
        gym = FakeGym()
        code, output = self.run_probe(gym)
        self.assertEqual(code, 0)
        document = json.loads((output / "probe.json").read_text())
        self.assertEqual(document["schema"], "spire-learn-capacity-probe-v1")
        self.assertEqual(document["gym_build"], {"revision": "7130cd1", "dirty": False})
        self.assertEqual(sorted(document["cases"]), ["standalone-compact-bounds", "standalone-dense",
                                                     "vector-freeze-compact-bounds", "vector-freeze-dense"])
        self.assertEqual([(kind, kwargs) for kind, _, kwargs in gym.constructed], [
            ("StandardCombatEnv", {"partition": "train"}),
            ("StandardCombatEnv", {"partition": "train", "observation": "compact",
                                   "capacity_preset": "standard-combat-compact-v1"}),
            ("StandardCombatVectorEnv", {"num_envs": 1, "partition": "train", "fault_policy": "freeze"}),
            ("StandardCombatVectorEnv", {"num_envs": 1, "partition": "train", "fault_policy": "freeze",
                                         "observation": "compact", "capacity_preset": "standard-combat-compact-v1"}),
        ])
        self.assertTrue(all(catalog == probe.catalog() for _, catalog, _ in gym.constructed))
        # Only the legal play_card is played: once per vector env; twice per scalar env (the second is refused).
        self.assertEqual(gym.steps, [("scalar", 2), ("scalar", 2), ("scalar", 2), ("scalar", 2),
                                     ("vector", ("array", "int64", [2])), ("vector", ("array", "int64", [2]))])
        self.assertEqual(gym.closed, ["StandardCombatEnv"] * 2 + ["StandardCombatVectorEnv"] * 2)
        scalar = document["cases"]["standalone-compact-bounds"]
        self.assertEqual((scalar["reset_rows"], scalar["action"]), (999, 2))
        self.assertEqual(scalar["step"], {"raised": True, "exception_type": "RunFaultError",
                                          "exception_mro": ["RuntimeError", "Exception", "BaseException"],
                                          "message": "post-step combat encoding failed"})
        self.assertEqual(scalar["fault_cause"]["value"]["capacity"], CAPACITY)
        self.assertEqual(scalar["second_step"]["message"], "Run is faulted")
        self.assertEqual(scalar["close"], {"raised": False})
        vector = document["cases"]["vector-freeze-dense"]
        self.assertEqual(vector["step"]["exception_type"], "BatchFaultError")
        self.assertEqual((vector["step"]["operation"], vector["step"]["policy"]), ("step", "freeze"))
        self.assertEqual(vector["step"]["slots"], [{"slot": 0, "stage": "encode", "committed": True,
                                                    "capacity": CAPACITY}])
        self.assertEqual(vector["fault_cause"], {"raised": False, "value": {
            "kind": "Capacity", "message": "Run capacity exceeded", "capacity": CAPACITY}})
        self.assertNotIn("second_step", vector)
        self.assertEqual(vector["close"], {"raised": False})

    def test_a_close_failure_is_recorded(self):
        code, output = self.run_probe(FakeGym(close_error=RunFaultError("close failed")))
        self.assertEqual(code, 0)
        cases = json.loads((output / "probe.json").read_text())["cases"]
        self.assertEqual(cases["standalone-dense"]["close"]["message"], "close failed")

    def test_refuses_other_cases_and_an_existing_probe(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            probe.main(["--case", "dense-run"])  # Task 4 adds that mode
        gym = FakeGym()
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (output / "probe.json").write_text("{}")
        with patch.dict(sys.modules, gym.modules), \
                patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": str(output)}), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(FileExistsError):
            probe.main([])
        self.assertEqual((output / "probe.json").read_text(), "{}")


if __name__ == "__main__":
    unittest.main()
