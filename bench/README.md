# bench/ — benchmark harness (bench v1, live but legacy scoring basis)

Frozen, self-contained benchmark: a declared item bank, E/M/H difficulty tiers, a 44-predicate grading
DSL, per-request RNG streams so an item scores the same alone or batched, and a bit-exact decoder beside
a fast one. This directory is the harness; the drivers are `../scripts/{compile_bench,bench_v3,bench_report}.py`.

| Path | Role |
| --- | --- |
| `CONTRACT.md` | item authoring contract: JSONL schema, DSL fields, difficulty definitions |
| `checkers.py`, `registry.py`, `render.py` | DSL compiler, item validation/weights, prompt rendering |
| `runner.py`, `fastgen.py`, `analysis.py`, `gen_basics.py` | scoring loop, fast decoder, McNemar/discrimination analysis, deterministic generators |
| `items/`, `pools/`, `data/` | human items, content pools, frozen `bench_v3.jsonl` + SHA256 manifest |

Canonical status: **live**, part 6 of 10, version bench v1. Last full scoring run used the **legacy
v15b-era model** (weighted total 0.1037); the current v21.1/v21.2 models have **not** been re-scored —
do not attribute that number to them. Definitions/caveats: [`../docs/EVAL.md`](../docs/EVAL.md) §6.
