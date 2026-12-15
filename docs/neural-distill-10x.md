# DISTILL-10X M1 runbook (headroom rule H)

The linear runbook for M1 of `docs/superpowers/specs/2026-12-14-distill-10x-design.md`. It runs only after the M1 PR
merges, with the user's go-ahead. Every controller call is `dx <verb> …`, the shell function below.

## Shell setup

Define `dx` once per shell. `$HOME` and `G_1` are expanded when `dx` is called, never when it is defined, and `dx`
refuses to run while `G_1` is unset. At R0, after the move, set
`G_1="$(git -C /home/klottick/repos/spire-learn-gated rev-parse HEAD)"` and check that it is the merge SHA.

```bash
dx() {
  python3.12 "$HOME/repos/spire-learn-steps/scripts/neural/distill_10x.py" \
    --state-dir "$HOME/scratch/spire-learn/run-search" \
    --g-run "${G_1:?set G_1 to the merge SHA recorded at R0}" "$@"
}
```
