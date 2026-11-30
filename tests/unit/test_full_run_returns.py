"""Capture Gym rewards and public policy rows at the pre-step boundary."""

import unittest
from unittest.mock import Mock, patch

from scripts.neural import full_run_entry as full
from spire_learn.neural.noncombat_heuristic import CardPriority, Choice, NoncombatHeuristic
from spire_learn.neural.run_record import RunObservationReader, RunStateRecord
from tests.unit.test_full_run_entry import (
    Boundary, DESCRIPTOR, ROOT, FakeBridge, FakePlayer, FakeView, ScriptedRun, _lifecycle,
)


class RewardRun(ScriptedRun):
    def step(self, action):
        index = self.at
        obs, _, terminated, truncated, info = super().step(action)
        rewards = [1, 0, 5, -1]
        events = [[{"kind": "new_floor", "amount": 1}], [],
                  [{"kind": "new_floor", "amount": 1}, {"kind": "first_key", "amount": 5},
                   {"kind": "death", "amount": -1}],
                  [{"kind": "new_floor", "amount": 1}, {"kind": "empty_deck", "amount": -2}]]
        return obs, float(rewards[index]), terminated, truncated, {**info, "reward_events": events[index]}


class FakeStage1:
    last = None

    def choose(self, observation, legal, flags):
        self.last = None
        if self.env.at in (1, 3):
            record = RunStateRecord("ironclad", 20, 1, self.env.at, 50, 80, 99, (), (), (), (False,) * 3)
            self.last = {"type": "card_reward", "record": record.to_json()}
        return Choice(legal[0], "test")

    def summary(self):
        return {}


class RunReturnTests(unittest.TestCase):
    def play(self):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        boundary = Boundary("rewards", floor=2)
        boundary.choose("proceed")
        env = RewardRun([(boundary.obs, {"obs": None, "info": _lifecycle(active=False, entered=0, settled=0)})] * 4,
                        (Boundary("map", floor=2).obs, "death"))
        player = FakeStage1()
        player.env = env
        context = full.PlayContext("checkpoint", None, "fake", None, "fake", "fake",
                                   noncombat=full.NoncombatSpec(kind="stage1"), panel="selection-256")
        with patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)), \
                patch.object(full, "noncombat_player", return_value=player):
            return full.play_run(env, full.RunJob(0, 1, "run-000", 1), context)

    def test_episode_return_sums_steps(self):
        run = self.play()["run"]
        self.assertEqual(run["episode_return"], 5.0)
        self.assertEqual(run["reward_events"], {"new_floor": 3.0, "first_key": 5.0, "death": -1.0,
                                               "empty_deck": -2.0})

    def test_return_before_per_decision(self):
        rows = self.play()["policy_decisions"]
        self.assertEqual([(row["decision"], row["return_before"]) for row in rows], [(1, 1.0), (3, 6.0)])
        for row in rows:
            self.assertEqual(RunStateRecord.from_json(row["record"]).floor, row["decision"])
            self.assertEqual(row["partition"], "selection")
            self.assertIsNone(row["round"])
            self.assertIsNone(row["logp"])
            self.assertIsNone(row["policy_summary_sha256"])
            self.assertIs(row["sampled"], False)

    def test_stage2_train_heuristic_records_public_decision(self):
        before = Boundary("rewards", floor=4)
        before.choose("proceed")
        reward = Boundary("card_reward", floor=5)
        reward.set("context", None, character=DESCRIPTOR["vocabularies"]["character"].index("ironclad"), ascension=20)
        reward.choose("skip")
        reward.choose("card", card_kind="bash")
        lifecycle = {"obs": None, "info": _lifecycle(active=False, entered=0, settled=0)}
        env = RewardRun([(boundary.obs, lifecycle) for boundary in (before, reward, before, before)],
                        (before.obs, "death"))
        env.observation_spec = Mock(return_value=DESCRIPTOR)
        reader = RunObservationReader(DESCRIPTOR)
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        context = full.PlayContext("checkpoint", None, "fake", None, "fake", "fake",
                                   panel="stage2-train", round_index=3)
        with patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)):
            rows = full.play_run(env, full.RunJob(0, 1, "run-000", 2026120201), context)["policy_decisions"]
        row, = rows
        self.assertEqual((row["partition"], row["round"], row["return_before"]), ("train", 3, 1.0))
        self.assertEqual(RunStateRecord.from_json(row["record"]), reader.record(reward.obs))
        self.assertIsNone(row["scores"])
        self.assertEqual(row["chosen"], 1)
        self.assertEqual(row["options"][row["chosen"]]["ident"], "bash")

    def play_with_first_step_info(self, replacement):
        step = RewardRun.step

        def replace_first_info(env, action):
            index = env.at
            observation, reward, terminated, truncated, info = step(env, action)
            if index == 0:
                info = replacement
            return observation, reward, terminated, truncated, info

        with patch.object(RewardRun, "step", replace_first_info):
            return self.play()

    def test_missing_or_null_reward_events_fault(self):
        for info in ({}, {"reward_events": None}):
            with self.subTest(info=info), self.assertRaisesRegex(full.RunFault, "reward_events"):
                self.play_with_first_step_info(info)

    def test_reward_event_missing_key_fault(self):
        for event in ({"kind": "new_floor"}, {"amount": 1}):
            with self.subTest(event=event), self.assertRaisesRegex(full.RunFault, "kind or amount"):
                self.play_with_first_step_info({"reward_events": [event]})

    def test_reward_event_total_mismatch_fault(self):
        with self.assertRaisesRegex(full.RunFault, "reward_events.*episode_return"):
            self.play_with_first_step_info({"reward_events": [{"kind": "new_floor", "amount": 1.00000001}]})
        self.assertEqual(self.play_with_first_step_info({
            "reward_events": [{"kind": "new_floor", "amount": 1.0000000005}],
        })["run"]["episode_return"], 5.0)
