"""Stage 2 record compatibility on synthetic data."""

import ast
from copy import deepcopy
import inspect
import unittest

from spire_learn.neural import noncombat_heuristic as heuristic, path_rules, run_policy, run_record, stage1_player
from spire_learn.neural import run_policy_features as features
from spire_learn.neural.run_record import Option
from tests.unit import test_run_record as old_fixture


class Stage2RunRecordTests(unittest.TestCase):
    def test_option_extra2_roundtrip(self):
        old = {"kind": "event_option", "ident": "big_fish", "upgrades": 0, "extra": [0, 1]}
        self.assertEqual(Option.from_json(old).to_json(), old)
        option = Option("event_option", "big_fish", extra=(0, 1), extra2=(0.25, 1.5))
        self.assertEqual(option.to_json(), {**old, "extra2": [0.25, 1.5]})
        self.assertEqual(Option.from_json(option.to_json()), option)


class Boundary(old_fixture.Boundary):
    vocab = deepcopy(old_fixture.VOCAB)
    fields = deepcopy(old_fixture.FIELDS)
    vocab["room"] += ["boss_relic_child", "boss_treasure", "proceed_without_relic", "act3_ending", "heart_victory"]
    vocab["row_group"] += ["potions"]
    vocab["verb"] += ["use_potion", "discard_potion"]
    vocab["choice"] += ["lift", "toke", "dig", "confirm_skip", "cancel_skip", "act3_continue", "joust_result"]
    vocab["selection_operation"] += ["empty_cage", "event_transform", "select_permanent"]
    vocab["neow_drawback"] = ["none", "random_curse"]
    vocab["choice_status"] = ["padding", "offered", "claimed", "skipped", "disabled"]
    fields["offers"] += ["price", "potion_kind", "status", "neow_drawback", "amount", "param0"]
    fields["selection_counts"] += ["required", "selected_count"]
    descriptor = {"tensors": [{"key": key, "fields": value} for key, value in fields.items()],
                  "vocabularies": vocab}

    def __init__(self, room, event="padding"):
        original = old_fixture.base()
        self.obs = original.obs
        self.n_actions = 0
        for key in self.fields:
            width = len(self.fields[key]) - len(old_fixture.FIELDS[key])
            for name in (key, f"{key}_known"):
                rows = self.obs[name] if key in old_fixture.ARRAYS else [self.obs[name]]
                for row in rows:
                    row.extend([0] * width)
        self.set("context", room_kind=self.id("room", room), event_kind=self.id("event", event))

    def id(self, vocab, name):
        return self.vocab[vocab].index(name)

    def set(self, key, row=None, **values):
        data, known = self.obs[key], self.obs[f"{key}_known"]
        if row is not None:
            self.obs[f"{key}_occupied"][row] = 1
            data, known = data[row], known[row]
        for name, value in values.items():
            column = self.fields[key].index(name)
            data[column] = value
            known[column] = 1

    def action(self, verb, group="none", source_row=0):
        index = self.n_actions
        self.n_actions += 1
        self.set("actions", index, verb=self.id("verb", verb),
                 source_group=self.id("row_group", group), source_row=source_row)
        return index

    def offer(self, row, choice, **values):
        self.set("offers", row, choice_kind=self.id("choice", choice), **values)
        return self.action("choose", "offers", row)

    def pick(self, row, card):
        self.set("selection", row, eligible=1, selected=0, source_row=card,
                 source_group=self.id("row_group", "permanent_cards"))
        return self.action("select", "selection", row)

    def read(self, legal=None):
        reader = run_record.RunObservationReader(self.descriptor)
        return reader.decision(self.obs, range(self.n_actions) if legal is None else legal)


def map_boundary():
    b = Boundary("map")
    for row, (kind, x) in enumerate((("question", 2), ("elite", 3), ("boss", 0))):
        b.set("map_nodes", row, kind=b.id("map_kind", kind), x=x, visited=0, revealed=int(row == 0),
              burning=int(row == 1), resolved_room=b.id("map_kind", "shop"))
    for row in range(2):
        b.set("map_edges", row, source_row=row, target_row=2)
        b.action("move", "map_nodes", row)
    return b


class Stage2ReaderTests(unittest.TestCase):
    def test_options_biject_non_potion_non_reopen_legal_actions(self):
        for room, expected, choices in (
            ("shop", "shop", ("card", "relic", "potion", "purge", "leave")),
            ("neow", "neow", ("neow_blessing", "neow_blessing")),
            ("rewards", "potion_reward", ("potion", "potion", "proceed")),
            ("rewards", "emerald_reward", ("emerald", "proceed")),
            ("campfire", "campfire", ("rest", "smith", "lift", "toke", "dig", "recall")),
            ("treasure", "sapphire", ("relic", "sapphire", "proceed")),
            ("boss_relic_choice", "boss_relic", ("relic", "skip")),
            ("card_reward", "card_reward", ("card", "skip", "singing_bowl")),
        ):
            with self.subTest(expected=expected):
                b = Boundary(room)
                for row, choice in enumerate(choices):
                    b.offer(row, choice, card_kind=1, relic_kind=2, potion_kind=1 + row % 2,
                            neow_reward=1 + row % 2, neow_drawback=row % 2, price=60)
                decision = b.read()
                self.assertEqual(decision.type, expected)
                actions = {"emerald_reward": [0, None], "sapphire": [0, 1]}
                self.assertEqual([option.action for option in decision.options],
                                 actions.get(expected, list(range(len(choices)))))
                if expected == "neow":
                    self.assertEqual([o.ident for o in decision.options], ["HUNDRED_GOLD:NONE", "THREE_ENEMY_KILL:CURSE"])
                if expected == "campfire":
                    self.assertEqual([o.kind for o in decision.options], ["rest_action"] * 5 + ["key"])

    def test_sapphire_defers_potion_and_proceed(self):
        b = Boundary("rewards")
        relic = b.offer(0, "relic", relic_kind=2)
        key = b.offer(1, "sapphire")
        b.offer(2, "potion", potion_kind=1)
        b.offer(3, "proceed")
        decision = b.read()
        self.assertEqual(decision.type, "sapphire")
        self.assertEqual([option.action for option in decision.options], [relic, key])

    def test_mechanical_named(self):
        for room, name, choices, index in (
            ("rewards", "gold", ("proceed", "card_reward", "gold"), 2),
            ("rewards", "open_card_reward", ("proceed", "card_reward"), 1),
            ("rewards", "card_before_relic", ("relic", "proceed", "card_reward"), 2),
            ("rewards", "relic", ("potion", "proceed", "relic"), 2),
            ("boss_treasure", "open_chest", ("proceed", "open_chest"), 1),
            ("rewards", "proceed", ("proceed",), 0),
            ("heart_victory", "single", ("proceed",), 0),
            ("act3_ending", "act4_continue", ("act3_continue",), 0),
            ("proceed_without_relic", "confirm_boss_relic_skip", ("cancel_skip", "confirm_skip"), 1),
        ):
            with self.subTest(name=name):
                b = Boundary(room)
                b.set("context", ruby=1, sapphire=1, emerald=1, act=3)
                for row, choice in enumerate(choices):
                    b.offer(row, choice, amount=4)
                b.action("discard_potion", "potions", 0)
                result = b.read()
                self.assertEqual(result, run_record.Mechanical(name))
                self.assertEqual(result.action, index)

    def test_single_precedes_typed(self):
        map_room = map_boundary()
        discard = map_room.action("discard_potion", "potions", 0)
        cases = [(map_room, [1, discard], 1)]
        for room, choice in (
            ("shop", "leave"), ("campfire", "rest"), ("boss_relic_choice", "skip"),
            ("rewards", "sapphire"), ("rewards", "emerald"), ("rewards", "potion"),
        ):
            boundary = Boundary(room)
            action = boundary.offer(0, choice)
            cases.append((boundary, [action], action))
        boundary = Boundary("campfire")
        boundary.set("selection_counts", operation=boundary.id("selection_operation", "smith"))
        action = boundary.pick(0, 0)
        cases.append((boundary, [action], action))

        for boundary, legal, expected in cases:
            with self.subTest(actions=boundary.n_actions, legal=legal, room=boundary.obs["context"]):
                result = boundary.read(legal)
                self.assertEqual(result, run_record.Mechanical("single"))
                self.assertEqual(result.action, expected)

    def test_unknown_boundary_raises(self):
        b = Boundary("padding")
        b.offer(0, "leave")
        b.offer(1, "skip")
        with self.assertRaises(run_record.Stage2Error):
            b.read()

    def test_potion_verbs_excluded(self):
        b = map_boundary()
        b.action("discard_potion", "potions", 0)
        b.action("use_potion", "potions", 0)
        result = b.read()
        self.assertEqual(result.type, "map")
        self.assertEqual([o.action for o in result.options], [0, 1])
        self.assertEqual(result.options[1].extra2, (0.5, 0, 0, 0.1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0.1))

    def test_map_features_ignore_unvisited_resolved_room(self):
        b = map_boundary()
        before = b.read()
        b.set("map_nodes", 1, resolved_room=b.id("map_kind", "monster"))
        self.assertEqual(b.read(), before)
        burning = b.fields["map_nodes"].index("burning")
        b.obs["map_nodes_known"][1][burning] = 0
        before = b.read()
        b.obs["map_nodes"][1][burning] = 0
        self.assertEqual(b.read(), before)

    def test_shop_unaffordable_rows_excluded(self):
        b = Boundary("shop")
        b.offer(0, "card", price=500, card_kind=1)
        buy = b.offer(1, "card", price=60, card_kind=2, upgrades=1)
        leave = b.offer(2, "leave")
        decision = b.read([buy, leave])
        self.assertEqual([o.ident for o in decision.options], ["defend", "leave"])
        self.assertEqual(decision.options[0].extra2, (60 / 300, 60 / 123))

    def test_later_stage_event_ident(self):
        b = Boundary("event", "joust")
        b.offer(0, "joust_continue")
        b.offer(1, "leave")
        self.assertEqual([(o.ident, o.extra, o.extra2) for o in b.read().options],
                         [("joust:joust_continue", (), (0.25,)), ("joust:leave", (-1,), (0.0,))])
        b = Boundary("event", "big_fish")
        b.set("player", hp=20)
        for row in range(2):
            b.offer(row, "event_option", event_stage=2, event_option=row, param0=5 + row)
        descriptor = {**b.descriptor, "semantics": {"param_semantics": [
            {"event": "big_fish", "stage": 2, "option": row, "index": 0, "meaning": "hp_lost"}
            for row in range(2)
        ]}}
        reader = heuristic.NoncombatHeuristic(descriptor, heuristic.CardPriority(
            "test", "ironclad", (), (), frozenset(), frozenset(), "", {}))
        self.assertEqual(reader.choose(b.obs, [0, 1]).rule, "event:least-loss")
        self.assertEqual([o.ident for o in b.read().options], ["big_fish:0", "big_fish:1"])

    def test_event_stage_extra(self):
        b = Boundary("event", "big_fish")
        b.offer(0, "event_option", event_stage=0, event_option=2)
        b.offer(1, "event_option", event_stage=0, event_option=3)
        o = b.read().options[0]
        self.assertEqual((o.ident, o.extra, o.extra2), ("big_fish", (0, 2), (0.0,)))

    def test_smith_target_excludes_cancel(self):
        b = Boundary("campfire")
        b.set("selection_counts", operation=b.id("selection_operation", "smith"), required=1, selected_count=0)
        picks = [b.pick(0, 0), b.pick(1, 1)]
        b.action("cancel")
        result = b.read()
        self.assertEqual(result.type, "smith_target")
        self.assertEqual([(o.action, o.kind) for o in result.options], [(i, "deck_card") for i in picks])

    def test_deck_select_excludes_cancel(self):
        b = Boundary("shop")
        b.set("selection_counts", operation=b.id("selection_operation", "shop_purge"), required=1, selected_count=0)
        picks = [b.pick(0, 0), b.pick(1, 1)]
        cancel = b.action("cancel")
        confirm = b.action("confirm")
        for legal, expected in (([*picks, cancel], picks), ([*picks, cancel, confirm], [*picks, confirm])):
            with self.subTest(legal=legal):
                result = b.read(legal)
                self.assertEqual(result.type, "deck_select")
                self.assertEqual([o.action for o in result.options], expected)
                self.assertEqual([o.kind for o in result.options],
                                 ["deck_card", "deck_card"] + (["confirm"] if confirm in legal else []))

    def test_cancel_only_is_single(self):
        b = Boundary("campfire")
        b.set("selection_counts", operation=b.id("selection_operation", "smith"), required=1, selected_count=0)
        pick = b.pick(0, 0)
        b.action("cancel")
        result = b.read()
        self.assertEqual(result, run_record.Mechanical("single"))
        self.assertEqual(result.action, pick)

    def test_no_action_after_excluding_cancel(self):
        for room, verb, choice in (("shop", "cancel", None),
                                   ("proceed_without_relic", "choose", "cancel_skip")):
            with self.subTest(room=room):
                b = Boundary(room)
                if choice is None:
                    b.action(verb)
                else:
                    b.offer(0, choice)
                with self.assertRaises(run_record.Stage2Error):
                    b.read()

    def test_boss_relic_child_is_deck_select(self):
        b = Boundary("boss_relic_child")
        b.set("selection_counts", operation=b.id("selection_operation", "empty_cage"), required=2, selected_count=0)
        b.pick(0, 0)
        b.pick(1, 1)
        b.action("confirm")
        result = b.read()
        self.assertEqual(result.type, "deck_select")
        self.assertEqual([o.action for o in result.options], [0, 1, 2])
        self.assertEqual(result.options[0].extra2, (1, 0, 0, 0, 0, 2 / 3))

    def test_full_inventory_discard_then_claim(self):
        b = Boundary("rewards")
        b.set("potions", 1, potion_kind=2)
        take = b.offer(0, "potion", potion_kind=1, status=b.id("choice_status", "disabled"))
        skip = b.offer(1, "proceed")
        discard = b.action("discard_potion", "potions", 1)
        use = b.action("use_potion", "potions", 0)
        decision = b.read([skip, discard, use])
        self.assertEqual(decision.type, "potion_reward")
        self.assertEqual([(o.action, o.ident, o.extra2) for o in decision.options],
                         [(skip, "skip", (0.0,)), (discard, "discard:block_potion", (0.0,))])
        b.obs["potions_occupied"][1] = 0
        b.set("offers", 0, status=b.id("choice_status", "offered"))
        decision = b.read([take, skip])
        self.assertEqual([(o.action, o.ident, o.extra2) for o in decision.options],
                         [(take, "fire_potion", (0.2,)), (skip, "skip", (0.2,))])

    def test_encode_v3_rows_unchanged(self):
        b = Boundary("event", "big_fish")
        b.offer(0, "event_option", event_stage=0, event_option=2)
        state = run_record.RunObservationReader(b.descriptor).record(b.obs)
        option = Option.from_json({"kind": "event_option", "ident": "big_fish", "extra": [0, 2]})
        vocab = features.FeatureVocab(["big_fish"])
        encoded = features.encode(vocab, state, [option], "event")["option_extra"][0]
        self.assertEqual(encoded, [0, 0.5, 0, 1, 1, 0] + [0] * 16)
        new = features.encode(vocab, state, [Option("map_node", "boss", extra2=(0.25,))], "map")
        self.assertEqual(new["option_extra"][0], [0] * 6 + [0.25] + [0] * 15)
        self.assertNotEqual(new["type_id"], features.UNKNOWN_ID)
        self.assertEqual(features.ALL_TYPES, features.V3_TYPES + run_record.STAGE2_TYPES)
        legacy = run_policy.V3FeatureVocab.from_json({
            "schema": features.VOCAB_SCHEMA, "names": ["big_fish"],
            "kinds": list(features.V3_OPTION_KINDS), "types": list(features.V3_TYPES),
            "bosses": [run_record.BOSS_UNKNOWN],
        })
        batch = run_policy.collate_v3([run_policy.encode(legacy, state, [option], "event"),
                                    run_policy.encode(legacy, state, [], "event")])
        self.assertEqual(batch["option_extra"], [[[0, 0.5, 0, 1, 1, 0]], [[0] * 6]])

    def test_neow_potion_child_leave(self):
        b = Boundary("rewards")
        b.set("context", floor=0)
        take = b.offer(0, "potion", potion_kind=1)
        leave = b.offer(1, "leave")
        self.assertEqual([(o.action, o.ident) for o in b.read().options], [(take, "fire_potion"), (leave, "skip")])
        self.assertEqual(b.read([leave]), run_record.Mechanical("proceed"))

    def test_every_rule_label_routed(self):
        def offers(room, *choices, event="padding"):
            boundary = Boundary(room, event)
            for row, choice in enumerate(choices):
                boundary.offer(row, choice, card_kind=1, relic_kind=2, potion_kind=1,
                               neow_reward=1, neow_drawback=0, price=60)
            return boundary

        def selection(room, operation, verb):
            boundary = Boundary(room)
            boundary.set("selection_counts", operation=boundary.id("selection_operation", operation),
                         required=1, selected_count=0)
            if verb == "select":
                boundary.pick(0, 0)
            else:
                boundary.action(verb)
            return boundary

        # These are the heuristic's Choice labels. Prefixes below are emitted by Stage1Player._delegate.
        event = offers("event", "shrine_upgrade", "leave", event="upgrade_shrine")
        card = offers("card_reward", "card", "skip")
        campfire = offers("campfire", "rest", "smith", "lift", "recall")
        sapphire = offers("treasure", "relic", "sapphire", "proceed")
        routes = {
            "transition": ("single", offers("heart_victory", "proceed")),
            "card_reward:card": ("card_reward", card),
            "map": ("map", map_boundary()),
            "campfire:rest": ("campfire", campfire),
            "campfire:smith": ("campfire", campfire),
            "campfire:only-other": ("campfire", offers("campfire", "lift", "dig")),
            "shop:purge": ("shop", offers("shop", "purge", "leave")),
            "shop:buy": ("shop", offers("shop", "card", "leave")),
            "shop:leave": ("single", offers("shop", "leave")),
            "neow": ("single", offers("neow", "neow_blessing")),
            "boss_relic": ("boss_relic", offers("boss_relic_choice", "relic", "skip")),
            "event:first": ("event", event),
            "event:least-loss": ("event", event),
            "event:least-loss-lethal": ("event", event),
            "selection:confirm": ("single", selection("boss_relic_child", "empty_cage", "confirm")),
            "selection:remove": ("single", selection("shop", "shop_purge", "select")),
            "selection:upgrade": ("single", selection("campfire", "smith", "select")),
        }
        rewards = {
            "gold": "gold", "card_reward": "open_card_reward", "relic": "relic",
            "potion": "potion_reward", "open_chest": "open_chest", "proceed": "proceed",
        }
        self.assertEqual(set(rewards), set(heuristic.REWARD_ORDER))
        for choice, target in rewards.items():
            choices = ("proceed",) if choice == "proceed" else (choice, "proceed")
            routes[f"rewards:{choice}"] = target, offers("rewards", *choices)
        for choice in heuristic.CARD_REWARD_PASS:
            routes[f"card_reward:{choice}"] = "single", offers("card_reward", choice)
        # The boss warning uses the transition fallback. HP-cost Neow offers can use the room fallback.
        fallback_routes = {
            "fallback:proceed_without_relic": ("confirm_boss_relic_skip",
                                              offers("proceed_without_relic", "confirm_skip", "cancel_skip")),
            "fallback:neow": ("single", offers("neow", "neow_blessing")),
            "fallback:rewards": ("proceed", offers("rewards", "leave")),
            "fallback:selection:select_permanent": (
                "single", selection("event", "select_permanent", "select")),
        }

        def rule_expressions(owner, function, position):
            source = ast.parse(inspect.getsource(owner))
            return {
                ast.unparse(call.args[position]) for call in ast.walk(source)
                if isinstance(call, ast.Call)
                and (isinstance(call.func, ast.Name) and call.func.id == function
                     or isinstance(call.func, ast.Attribute) and call.func.attr == function)
            }

        emitted = rule_expressions(heuristic.NoncombatHeuristic, "Choice", 1)
        dynamic = {
            "f'fallback:{where}'", "f'selection:{family}'", "f'rewards:{choice}'", "f'card_reward:{choice}'",
            "'event:least-loss-lethal' if lethal else 'event:least-loss'",
        }
        literals = {
            repr(label) for label in routes
            if label not in {"event:least-loss", "event:least-loss-lethal", "selection:remove", "selection:upgrade"}
            and not label.startswith("rewards:")
            and not (label.startswith("card_reward:") and label != "card_reward:card")
        }
        # The legacy heuristic can cancel. Stage 2 rejects that boundary.
        self.assertEqual(emitted, literals | dynamic | {repr("selection:only-cancel")})
        self.assertEqual({family for family in heuristic.SELECTION_RULES.values()} - {"fallback", "combat"},
                         {"remove", "upgrade"})

        self.assertEqual(rule_expressions(path_rules.PathRules, "Choice", 1),
                         {"RULE", "RULE_KEY_DROPPED if dropped else RULE"})
        self.assertEqual(rule_expressions(stage1_player.Stage1Player, "Choice", 1),
                         {"RULE_CARD_FIRST", "f'heuristic:{choice.rule}'", "rule"})
        self.assertEqual(rule_expressions(stage1_player.Stage1Player, "_done", 5),
                         {"RULE_EMERALD", "choice.rule", "RULE_FORCED", "RULE_ONLY_OPTION",
                          "f'policy:{decision}'", "f'key-override:{decision}'"})

        labels = {f"{prefix}{label}": route for label, route in routes.items()
                  for prefix in ("", "heuristic:", "delegated:")}
        labels.update({f"{prefix}{label}": route for label, route in fallback_routes.items()
                       for prefix in ("", "heuristic:")})
        labels.update({
            path_rules.RULE: ("map", map_boundary()),
            path_rules.RULE_KEY_DROPPED: ("map", map_boundary()),
            stage1_player.RULE_EMERALD: ("emerald_reward", offers("rewards", "emerald", "proceed")),
            stage1_player.RULE_CARD_FIRST: ("card_before_relic", offers("rewards", "card_reward", "relic", "proceed")),
            stage1_player.RULE_FORCED: ("single", offers("campfire", "recall")),
            stage1_player.RULE_ONLY_OPTION: ("sapphire", sapphire),
        })
        overrides = {"campfire": campfire, "sapphire": sapphire}
        self.assertEqual(set(overrides), set(stage1_player.KEY_DECISIONS))
        labels.update({f"key-override:{kind}": (kind, boundary) for kind, boundary in overrides.items()})
        for label, (target, boundary) in labels.items():
            with self.subTest(label=label):
                decision = boundary.read()
                result = decision.name if isinstance(decision, run_record.Mechanical) else decision.type
                self.assertEqual(result, target)
