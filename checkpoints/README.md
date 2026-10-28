# checkpoints/ — canonical models (live artefacts, gitignored)

One directory per released model version; **exactly one version per part** applies here too. This
directory is on disk only (gitignored) — the numbers below are the reference, the files are not in git.

| Directory | Version | Role | Key number |
| --- | --- | --- | --- |
| `retnet_500m_v21_export` | v21.0 | baseline after the v21 pretrain round | criterion 3.5027 |
| `retnet_500m_repair_heldout` | **v21.1** | **headline repaired model** (C-end export) | criterion 2.4885; 100 % live params |
| `retnet_500m_repair_chat` | v21.1-chat | **served** chat model | chat-val 2.2573 |
| `longctx_16k` | v21.2 | long-context Tier-0 export | 2k 2.5524; 16k long-tail 2.5942; needle ≈ chance |

Optional run dirs (`longctx/`, `needle_run/`) are kept only where they are small evidence. All older
checkpoints (v15b legs, 272M/100M era, probes, dead-shell experiments) are in
`../archive/20261028_reorg/checkpoints_legacy/`; the pulled copies of v21.1 and v21.2 are kept in
`../archive/20261028_longctx_pull/models/` as evidence. Details: [`../VERSIONS.md`](../VERSIONS.md) §2,
[`../docs/RESULTS.md`](../docs/RESULTS.md). Do not move a canonical checkpoint while it is being served.
