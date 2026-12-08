"""Capture Gym rewards and public policy rows at the pre-step boundary."""

import unittest
from unittest.mock import Mock, patch

from scripts.neural import full_run_entry as full
from spire_learn.neural.noncombat_heuristic import CardPriority, Choice, NoncombatHeuristic
from spire_learn.neural.run_record import RunObservationReader, RunStateRecord
from tests.unit.test_full_run_entry import (
    Boundary, DESCRIPTOR, ROOT, FakeBridge, FakePlayer, FakeView, ScriptedRun, _combat_frame, _exit, _lifecycle,
)
from tests.unit.test_noncombat_heuristic import VOCAB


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


# --- public win counters (RUN-SEARCH M1 Task 8, spec §3 "Counters") --------------------------------------------------

def _story_fight(node, *, act, floor):
    """A combat Run observation (legal 0 and 1) on a public map node of kind ``node``."""
    boundary = Boundary("combat", act=act, floor=floor)
    for index in (0, 1):
        boundary.obs["action_mask"][index] = 1
    boundary.obs["current_node"][0], boundary.obs["current_node_known"][0] = 0, 1
    boundary.set("map_nodes", 0, kind=VOCAB["map_kind"].index(node))
    return boundary.obs


def _story_room(*, act, floor):
    boundary = Boundary("rewards", act=act, floor=floor)
    boundary.choose("proceed")
    return boundary.obs


def story(events, *, act=1, terminal="death"):
    """A scripted run: ``"room"`` is one non-combat decision; ``(node, outcome)`` is a one-decision fight on a map node
    of kind ``node`` that exits with ``outcome``. Fights with no room between them are adjacent (the next combat's
    first view settles the previous one). A run that ends in a fight settles it at the terminal step."""
    boundaries, visit, last_exit, floor = [], 0, None, 1
    for event in events:
        floor += 1
        if event == "room":
            boundaries.append((_story_room(act=act, floor=floor), {"obs": _combat_frame(45, 80), "info": _lifecycle(
                active=False, entered=visit, settled=visit, last_exit=last_exit)}))
            continue
        node, outcome = event
        boundaries.append((_story_fight(node, act=act, floor=floor), {"obs": _combat_frame(50, 80), "info": _lifecycle(
            active=True, visit=visit, entered=visit + 1, settled=visit, last_exit=last_exit)}))
        last_exit = {**_exit(visit, 45), "outcome": outcome}
        visit += 1
    settled = {"obs": _combat_frame(45, 80), "info": _lifecycle(active=False, entered=visit, settled=visit,
                                                                last_exit=last_exit)}
    return StoryRun(boundaries, (_story_room(act=act, floor=floor + 1), terminal), settled)


class StoryRun(ScriptedRun):
    """A ``ScriptedRun`` whose combat view after the terminal step is the settled exit of the last fight."""

    def __init__(self, boundaries, terminal, settled):
        super().__init__(boundaries, terminal)
        self.settled, self.done = settled, False

    def combat_view(self):
        return self.settled if self.done else super().combat_view()

    def step(self, action):
        outcome = super().step(action)
        self.done = outcome[2]
        return outcome


class RowEveryRoom:
    """A stage-1 stand-in that writes a policy row at every non-combat decision."""

    last = None

    def choose(self, observation, legal, flags):
        record = RunStateRecord("ironclad", 20, 1, 3, 50, 80, 99, (), (), (), (False,) * 3)
        self.last = {"type": "card_reward", "record": record.to_json()}
        return Choice(legal[0], "test")

    def summary(self):
        return {}


class VirtualEveryRoom(RowEveryRoom):
    """A stage-2 stand-in: an Emerald skip (virtual row) before every scored non-combat row."""

    last_virtual = None

    def choose(self, observation, legal, flags):
        super().choose(observation, legal, flags)
        self.last = {**self.last, "rule": "policy:card_reward", "virtual": False}
        self.last_virtual = {"type": "emerald_reward", "rule": "policy:emerald_reward", "virtual": True,
                             "options": [{"kind": "skip", "ident": "skip"}], "chosen": 0}
        return Choice(legal[0], "policy:card_reward")


def play_story(env, *, stage="stage1", player=None, cap=None):
    heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
    player = player or (RowEveryRoom() if stage == "stage1" else VirtualEveryRoom())
    context = full.PlayContext("checkpoint", None, "fake", None, "fake", "fake",
                               noncombat=full.NoncombatSpec(kind=stage), panel="selection-256")
    with patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)), \
            patch.object(full, "noncombat_player", return_value=player), \
            patch.object(full, "_TEST_DECISION_CAP", cap):
        return full.play_run(env, full.RunJob(0, 1, "run-000", 1), context)


def counters(rows):
    return [(row["elites_won_before"], row["bosses_won_before"]) for row in rows]


def totals(run):
    return run["elites_won"], run["bosses_won"]


class WinCounterTests(unittest.TestCase):
    """Every decision row records the elite and boss wins settled before it; the run row records the totals and each
    eligible win's ``settled_before`` (the ``decisions`` count when its fight was finished)."""

    def test_counters_follow_settled_wins(self):
        result = play_story(story([("monster", "victory"), "room", ("elite", "victory"), "room",
                                   ("elite", "escaped"), "room", ("boss", "victory"), "room"]))
        run, rows = result["run"], result["policy_decisions"]
        self.assertEqual([row["decision"] for row in rows], [1, 3, 5, 7])
        self.assertEqual(counters(rows), [(0, 0), (1, 0), (1, 0), (1, 1)])
        self.assertEqual(totals(run), (1, 1))
        self.assertEqual(run["bonus_fights"], [{"case_id": "run-000/fight-001", "kind": "elite", "settled_before": 3},
                                               {"case_id": "run-000/fight-003", "kind": "boss", "settled_before": 7}])
        self.assertEqual([(row["kind"], row["outcome"]) for row in result["fights"]],
                         [("hallway", "victory"), ("elite", "victory"), ("elite", "escaped"), ("boss", "victory")])

    def test_adjacent_act3_bosses_jump_two(self):
        result = play_story(story(["room", ("boss", "victory"), ("boss", "victory"), "room"], act=3))
        run, rows = result["run"], result["policy_decisions"]
        self.assertEqual(counters(rows), [(0, 0), (0, 2)])
        self.assertEqual(run["bonus_fights"], [{"case_id": "run-000/fight-000", "kind": "boss", "settled_before": 2},
                                               {"case_id": "run-000/fight-001", "kind": "boss", "settled_before": 3}])
        self.assertEqual(totals(run), (0, 2))

    def test_heart_and_shield_spear(self):
        """Act 4: Shield and Spear is an elite node (+2), the Heart a boss node (+10)."""
        result = play_story(story(["room", ("elite", "victory"), "room", ("boss", "victory")], act=4,
                                  terminal="heart_victory"))
        run, rows = result["run"], result["policy_decisions"]
        self.assertEqual(run["terminal_reason"], "heart_victory")
        self.assertEqual(counters(rows), [(0, 0), (1, 0)])
        self.assertEqual(totals(run), (1, 1))
        self.assertEqual([fight["kind"] for fight in result["fights"]], ["elite", "boss"])

    def test_terminal_win_counted(self):
        result = play_story(story(["room", ("elite", "victory"), "room", ("boss", "victory")], act=3,
                                  terminal="act3_no_keys"))
        run = result["run"]
        self.assertEqual(run["decisions"], 4)
        self.assertEqual(run["bonus_fights"][-1], {"case_id": "run-000/fight-001", "kind": "boss",
                                                   "settled_before": 4})
        self.assertEqual(run["bonus_fights"][-1]["settled_before"], run["decisions"])
        self.assertEqual(totals(run), (1, 1))

    def test_virtual_rows_carry_counters(self):
        result = play_story(story([("elite", "victory"), "room", ("boss", "victory"), "room"]), stage="stage2")
        rows = result["policy_decisions"]
        self.assertEqual([(row["decision"], row.get("virtual")) for row in rows],
                         [(1, True), (1, False), (3, True), (3, False)])
        self.assertEqual(counters(rows), [(1, 0), (1, 0), (1, 1), (1, 1)])
        self.assertEqual(totals(result["run"]), (1, 1))

    def test_escaped_and_censored_not_counted(self):
        escaped = play_story(story(["room", ("elite", "escaped"), "room", ("boss", "escaped"), "room"]))
        self.assertEqual(counters(escaped["policy_decisions"]), [(0, 0), (0, 0), (0, 0)])
        self.assertEqual((totals(escaped["run"]), escaped["run"]["bonus_fights"]), ((0, 0), []))
        # The run cap falls at the boundary after the boss fight's decision, before the fight is finished: the fight is
        # censored (its victory exit is never read) and earns nothing.
        censored = play_story(story(["room", ("elite", "victory"), "room", ("boss", "victory"), "room"]), cap=4)
        run = censored["run"]
        self.assertEqual((run["censored"], run["censor_reason"]), (True, "run_cap"))
        self.assertEqual([fight["outcome"] for fight in censored["fights"]], ["victory", "censored"])
        self.assertEqual(counters(censored["policy_decisions"]), [(0, 0), (1, 0)])
        self.assertEqual(totals(run), (1, 0))
        self.assertEqual([fight["kind"] for fight in run["bonus_fights"]], ["elite"])

    def test_counters_are_shared_with_the_reconciliation(self):
        """The gameplay rows pass the one shared check (``win_counters.check_win_counters``) that the loader and
        admit-batch run."""
        from spire_learn.neural import win_counters

        for events, kwargs in (
                ([("monster", "victory"), "room", ("elite", "victory"), "room", ("boss", "victory"), "room"], {}),
                (["room", ("boss", "victory"), ("boss", "victory"), "room"], {"act": 3}),
                (["room", ("elite", "victory"), "room", ("boss", "victory")], {"act": 4, "terminal": "heart_victory"})):
            with self.subTest(events=events):
                result = play_story(story(events, **kwargs), stage="stage2")
                run = result["run"]
                self.assertEqual(win_counters.check_win_counters(run, result["policy_decisions"], result["fights"]),
                                 totals(run))
