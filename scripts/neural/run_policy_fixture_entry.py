#!/usr/bin/env python3.12
"""Capture arch-v3 scores on synthetic public run states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural.run_policy_train_entry import _check_output
from spire_learn.neural.run_policy_features import FeatureVocab
from spire_learn.neural.run_record import Decision, Option, RunStateRecord, V3_TYPES

FIXTURE_SCHEMA = "spire-learn-run-policy-score-fixture-v1"


def build_rows(vocab: FeatureVocab) -> list[Decision]:
    """Build five synthetic cases per v3 decision type using the adopted vocabulary."""
    cards = ("bash", "strike", "defend", "anger", "cleave")
    required = (*cards, "burning_blood", "anchor", "omamori", "coffee_dripper",
                "sozu", "fire_potion", "rest", "smith", "skip", "sapphire", "big_fish")
    missing = [name for name in required if not vocab.name_id(name)]
    if missing:
        raise ValueError(f"policy vocabulary lacks fixture names: {', '.join(missing)}")

    unknown_card = "<fixture-card>"
    unknown_relic = "<fixture-relic>"
    unknown_event = "<fixture-event>"
    if any(vocab.name_id(name) for name in (unknown_card, unknown_relic, unknown_event)):
        raise ValueError("policy vocabulary includes a reserved fixture name")

    rows = []
    for index in range(5):
        card = cards[index]
        other_card = cards[(index + 1) % len(cards)]
        relic = ("anchor", "omamori")[index % 2]
        event = unknown_event if index == 4 else "big_fish"
        option_lists = {
            "card_reward": (Option("card", card, index % 2),
                            Option("card", unknown_card if index == 4 else other_card),
                            Option("skip", "skip")),
            "boss_relic": (Option("relic", "coffee_dripper"), Option("relic", "sozu"),
                           Option("skip", "skip")),
            "campfire": (Option("rest_action", "rest"), Option("rest_action", "smith")),
            "smith_target": (Option("deck_card", card), Option("deck_card", other_card)),
            "event": (Option("event_option", "big_fish", extra=(0, index % 3)),
                      Option("event_option", event, extra=(0, (index + 1) % 3))),
            "sapphire": (Option("key", "sapphire"),
                         Option("relic", unknown_relic if index == 4 else relic)),
        }
        act = 1 + index % 2
        for decision_type in V3_TYPES:
            floor = {"boss_relic": 17, "sapphire": 9}.get(decision_type, 3 + index * 2)
            record = RunStateRecord(
                character="ironclad", ascension=20, act=act, floor=floor + (act - 1) * 17,
                hp=12 + 13 * index, max_hp=75 + index, gold=31 + 47 * index,
                deck=((card, 0, 0), (other_card, 0, 0), ("defend", index % 2, 0)),
                relics=("burning_blood", relic) if decision_type != "sapphire" else ("burning_blood",),
                potions=(None, "fire_potion" if index % 2 else None),
                keys=(index >= 2, False, index >= 3),
                relic_counters=(("omamori", index % 3),)
                if relic == "omamori" and decision_type != "sapphire" else (),
                boss=("guardian", "champ")[act - 1],
            )
            rows.append(Decision(decision_type, record, option_lists[decision_type]))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        from spire_learn.neural.gym_contracts import PINNED_CONTRACT
        from spire_learn.neural.run_policy import SUMMARY, load_run_policy, sha256_file

        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output must be a new directory")
        _check_output(args.output)

        summary_hash = sha256_file(args.policy / SUMMARY)
        model = load_run_policy(args.policy, expected_epoch=PINNED_CONTRACT.rules_epoch)  # a host tool
        fixture = {
            "schema": FIXTURE_SCHEMA,
            "policy_summary_sha256": summary_hash,
            "rows": [
                {"record": row.record.to_json(),
                 "options": [option.to_json() for option in row.options],
                 "decision_type": row.type,
                 "logits": model.scores(row.record, row.options, row.type)}
                for row in build_rows(model.vocab)
            ],
        }
        document = json.dumps(fixture, sort_keys=True, indent=2, allow_nan=False) + "\n"
        args.output.mkdir(parents=True, exist_ok=False)
        with (args.output / "fixture.json").open("x", encoding="utf-8") as handle:
            handle.write(document)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
