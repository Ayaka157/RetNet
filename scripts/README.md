# scripts/ — data + evaluation tooling (tools v2, live)

The curated active tooling set. Exactly two sub-pipelines are allowed: [`repair/`](repair/README.md) and
[`longctx/`](longctx/README.md). Everything else that used to live here (the old `scripts/linux/` remote
launch/watchdog helpers, one-off probes, superseded builders/launchers) is archived under
`../archive/20261028_reorg/scripts_legacy/`. The one remote-instance helper kept live is
`setup_autodl_clone_ssh.ps1` (flat, per the no-new-nesting rule).

| Entry point | Role |
| --- | --- |
| `setup_autodl_clone_ssh.ps1` | configure the SSH alias for a rented AutoDL training instance |
| `build_flat_corpus.py`, `prepare_pretrain_v2.py`, `merge_shards.py` | external corpora → int16 flat token shards |
| `build_chat_mix_v13.py` (imports `build_chat_mix_v10.py`), `build_sft_mix.py`, `build_ctx_mix.py` | chat / SFT / context-mix packs |
| `bench_v3.py`, `compile_bench.py`, `bench_report.py` | benchmark build/run/report drivers |
| `repair/` | repair_v21 pipeline: data build, surgery, verify/audit, freeze, criterion evaluator, GLA probes |
| `longctx/` | long-context pipeline: within-doc pack builder, γ calibration, gate evaluator, chat-val, needle packs |
| `export_figures.py`, `plot_training_status.py` | regenerate `../figures/` from real logs |

Canonical status: **live**, part 4 of 10. Version: tools v2. Commands: [`../RUNBOOK.md`](../RUNBOOK.md);
data shapes: [`../docs/DATA.md`](../docs/DATA.md). These scripts do not train: training is launched via
`run_task.py` on rented AutoDL instances.

## SSH after cloning a remote instance

Complete the provider-side clone first, retaining the project data and Python
environment. On the local Windows workstation, paste the **new** instance's SSH
command into the helper (PowerShell 7):

```powershell
pwsh -NoProfile -File scripts/setup_autodl_clone_ssh.ps1 -FromCommand "ssh -p 54321 root@connect.example.com" -KeepOld -DryRun
pwsh -NoProfile -File scripts/setup_autodl_clone_ssh.ps1 -FromCommand "ssh -p 54321 root@connect.example.com" -KeepOld -GenerateKey -InstallPublicKey
ssh autodl2
```

Replace the example endpoint with the actual command. `-DryRun` writes nothing
and never connects. The real run backs up SSH config; `-KeepOld` retains the old
endpoint as `autodl2-old` (with a numeric suffix if necessary). Other SSH entries
are preserved. `-SkipConnection` configures the alias without connecting.

The default identity is `%USERPROFILE%/.ssh/id_ed25519`; use `-IdentityFile` for
another key. `-GenerateKey` creates a missing Ed25519 key without a passphrase
for automated access; existing private/public keys are never overwritten. It
does not generate anything during `-DryRun`. To choose a passphrase yourself,
run `ssh-keygen -t ed25519` instead; encrypted keys can be loaded with `ssh-add`.
`-InstallPublicKey` enables interactive password
installation if key login fails; enter the new instance password only in the
terminal. Unknown host keys are accepted on first contact; changed keys are
rejected and must be checked against the provider before updating known_hosts.

The helper does not clone disks, transfer files or certify GPU/training readiness.
It never installs packages, starts training, or starts/stops an instance. In
particular it performs no Python imports, tokenization or tests on no-GPU hosts.
