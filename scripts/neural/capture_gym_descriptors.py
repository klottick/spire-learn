"""Capture authenticated public Gym descriptors as test fixtures; no gameplay.

Run inside the offline runtime container with the verified release overlay on
``sys.path``. Constructs environments, reads their public specs, verifies each
descriptor fingerprint against its Gym domain, writes canonical JSON and
closes every environment. ``reset`` and ``step`` are patched to fail.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

# Gym fingerprint domains (spire-env combat_policy.rs, run_schema_standard.rs).
DOMAINS = {
    "common": b"spire-gym/combat-policy-view/v1\0",
    "standard-combat": b"spire-gym/combat-view/standard/v1\0",
    "standard-run": b"spire-gym/run-schema/standard/v1\0",
    # Gym v1.2.0 opt-in compact Standard combat view (standard-run-api.md, M39b).
    "standard-combat-compact": b"spire-gym/combat-view/standard/compact/v1\0",
}
# Compact presets (file stem -> capacity preset); captured only with --compact.
COMPACT_PRESETS = {
    "standard-combat-compact": "standard-combat-compact-v1",
    "standard-combat-compact-play": "standard-combat-compact-play-v1",
}
IRONCLAD_ENTRY = {
    "id": "capture-ironclad-a0", "character": "ironclad", "ascension": 0,
    "encounter": "cultist", "hp": 80, "max_hp": 80, "gold": 99,
    "deck": [{"card": card, "upgrades": 0} for card in ["strike"] * 5 + ["defend"] * 4 + ["bash"]],
    "relics": ["burning_blood"], "potions": [None] * 3,
}


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def verify(name: str, descriptor: dict) -> dict:
    body = {key: value for key, value in descriptor.items() if key != "fingerprint"}
    domain = DOMAINS["standard-combat-compact" if name in COMPACT_PRESETS else name]
    actual = hashlib.sha256(domain + canonical(body)).hexdigest()
    if actual != descriptor["fingerprint"]:
        raise SystemExit(f"{name}: descriptor body does not match its fingerprint")
    return descriptor


def _refuse(*args, **kwargs):
    raise AssertionError("descriptor capture must not reset or step")


def capture(output: Path, revision: str, *, compact: bool = False) -> dict:
    from spire_lab import _native
    from spire_lab.gymnasium import (
        IroncladCombatVectorEnv, RunEnv, RunVectorEnv, StandardCombatVectorEnv,
    )

    info = dict(_native.build_info())
    if info.get("revision") != revision or info.get("dirty") is not False:
        raise SystemExit(f"unexpected build identity: {info}")
    classes = (IroncladCombatVectorEnv, RunEnv, RunVectorEnv, StandardCombatVectorEnv)
    patches = [patch.object(cls, method, _refuse) for cls in classes for method in ("reset", "step")]
    for item in patches:
        item.start()
    files: dict[str, dict] = {}
    try:
        env = StandardCombatVectorEnv({
            "catalog_schema_id": "spire-gym-standard-combat-catalog-v1",
            "profile_id": "standard-combat-v1", "entries": [IRONCLAD_ENTRY],
        }, 1)
        try:
            files["standard-combat"] = verify("standard-combat", env.observation_spec())
            files["standard-combat-environment"] = env.environment_spec()
            files["standard-combat-catalog"] = env.catalog_descriptor()
        finally:
            env.close()
        for name, preset in (COMPACT_PRESETS.items() if compact else ()):
            env = StandardCombatVectorEnv({
                "catalog_schema_id": "spire-gym-standard-combat-catalog-v1",
                "profile_id": "standard-combat-v1", "entries": [IRONCLAD_ENTRY],
            }, 1, observation="compact", capacity_preset=preset)
            try:
                files[name] = verify(name, env.observation_spec())
                files[f"{name}-environment"] = env.environment_spec()
            finally:
                env.close()
        env = RunVectorEnv([{"character": "ironclad", "ascension": 0}], profile="standard")
        try:
            files["standard-run"] = verify("standard-run", env.observation_spec())
            files["standard-run-environment"] = env.environment_spec()
        finally:
            env.close()
        # RunVectorEnv exposes no combat-view spec; the scalar Run does, without a reset.
        env = RunEnv("ironclad", 0, profile="standard")
        try:
            if verify("standard-run", env.observation_spec()) != files["standard-run"]:
                raise SystemExit("scalar and vector Standard Run descriptors differ")
            view = verify("standard-combat", env.combat_observation_spec())
            if view != files["standard-combat"]:
                raise SystemExit("Standard Run combat view differs from the standalone view")
        finally:
            env.close()
        # The M9 Run (Act 3 Ironclad profile): its environment identity only, for its rules ID (no Learn consumer).
        env = RunEnv("ironclad", 0, profile="m9-ironclad-act3")
        try:
            files["m9-run-environment"] = env.environment_spec()
        finally:
            env.close()
        env = IroncladCombatVectorEnv(1, {"entries": [{
            "id": "capture-common", "encounter": "cultist", "hp": 80, "max_hp": 80,
            "deck": [{"card": "strike", "upgrades": 0}], "relics": [], "potions": [None] * 3}]})
        try:
            files["common"] = verify("common", env.observation_spec())
        finally:
            env.close()
    finally:
        for item in reversed(patches):
            item.stop()
    short = revision[:7]
    output.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        (output / f"{name}-{short}.json").write_bytes(canonical(value) + b"\n")
    names = ("common", "standard-combat", "standard-run") + (tuple(COMPACT_PRESETS) if compact else ())
    rules_ids = {"standard": files["standard-run-environment"].get("rules_id"),
                 "m9": files["m9-run-environment"].get("rules_id")}
    return {"build_info": info, "fingerprints": {name: files[name]["fingerprint"] for name in names},
            "rules_ids": rules_ids}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--compact", action="store_true",
                        help="also capture the compact Standard combat views (Gym v1.2.0+)")
    args = parser.parse_args()
    print(json.dumps(capture(args.output, args.revision, compact=args.compact), sort_keys=True))


if __name__ == "__main__":
    main()
