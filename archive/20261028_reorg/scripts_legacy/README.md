# scripts_legacy/ — retired scripts and helpers (archive)

Scripts moved out of `scripts/` on 2026-10-28: the remote-instance helper set (`scripts/linux/`: SSH
setup, launch/watchdog/chain shell scripts, speed probes), one-off `_*.py` probes built for a single
question, old dataset downloaders and superseded builders.

The canonical tooling set is `../../../scripts/` (flat) plus `scripts/repair/` and `scripts/longctx/`.
Rebuild recipes that depend on some of these old scripts are preserved in
[`../../20261028_recover/RECIPES.md`](../../20261028_recover/RECIPES.md) (they reference the extracted
snapshot copies, not this bucket). Ledger: [`../INDEX.md`](../INDEX.md).
