# legacy_dir/ — the old `legacy/` tree (archive)

The former top-level `legacy/` directory: superseded scripts and a snapshot of the first handwritten
implementation. It is kept as history because it records the pre-0.5B code state and the earliest working
scheduler/attention code.

It is **not** a runtime path and no current code imports it (the fp16 fork pieces it references are also
archived). For the current code split see [`../../../docs/ARCHITECTURE.md`](../../../docs/ARCHITECTURE.md);
for what was moved where see [`../INDEX.md`](../INDEX.md).
