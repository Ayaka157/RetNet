# archive/20261028_recover/ — old-machine rescue (2026-10-28)

Rescue of three old AutoDL instances (`A` = v15b era, `B` = v21 era, `C` = repair phase-1 clone):
models pulled and MD5-verified, **complete log sets** (A 61 files, B 129 files, C 132 files, all
byte-verified), code/doc bundles, and the per-machine configs/meta files.

Index / MANIFEST:
- [`MANIFEST.md`](MANIFEST.md) — machines, downloaded files with MD5s, what was deliberately not pulled,
  log-completeness proof, machine C provenance;
- [`RECIPES.md`](RECIPES.md) — exact dataset rebuild recipes (URLs/manifests, builder commands, expected
  `meta.json` values/MD5s) for the packs that were skipped.

This is evidence, not a runtime path. Current data packs: [`../../docs/DATA.md`](../../docs/DATA.md).
