# OSSIN RAM-backed distributed inference integration

This document tracks the RAM-backed checkpoint fork integration. It is an OSSIN
prototype and is not merged into upstream or the production OSSIN runtime.

## Verified milestones

- SafeTensors shards can be parsed from owned memory buffers.
- The direct checkpoint builder creates metadata GGUF bytes in memory.
- Native model opening accepts the RAM-backed checkpoint source.
- A tiny synthetic model completes CPU prefill and one autoregressive decode step
  from checkpoint tensors held in RAM.
- A synthetic two-layer native test plans contiguous stages using the production
  GGUF planner, verifies matching activation export/import identities and
  bindings, then executes activation-fed prefill on the second stage.
- Activation frames have bounded, authenticated QUIC transport. Peer admission
  compares the connection's remote identity to an explicitly admitted identity.
- Cross-process transport test uses a deterministic client key and validates
  frame transfer and acknowledgements.

## Remaining integration gap

A RAM-backed stage-planning entry point now consumes the canonical tensor
inventory exposed by `DirectCheckpoint::stage_planning_tensors()` and invokes
the same native planner used by the file-backed path. It supplies an opaque
`ram://` shard identity; native planning consumes tensor descriptors and does
not open that identity as a file.

The two-stage native execution test still uses a temporary GGUF file and the
file-backed planner, while the RAM checkpoint test opens one stage and runs
prefill/decode. The new RAM planner is type-checked but is not yet exercised by
a test comparing its output against the file-backed planner. These capabilities
are not yet one end-to-end RAM-only distributed inference path.

Next, add a planner parity test and then a combined synthetic test that:
1. builds a two-layer synthetic SafeTensors checkpoint in RAM;
2. derives matching contiguous stage plans without filesystem artifacts;
3. opens both stage models from RAM with exact per-stage tensor allowlists;
4. runs stage-one prefill and emits its activation frame;
5. passes the activation frame over the authenticated transport;
6. runs stage-two activation-fed prefill/decode and validates the token range;
7. verifies no checkpoint, GGUF, cache, or temporary files were created.

## Security / deployment gates still open

- The cross-process QUIC test is loopback-only; independent hosts and NAT
  traversal are not validated yet.
- The transport test does not demonstrate OSSIN private-task dispatch or
  integration with the ThinkPad worker.
- No syscall-level proof yet that a runtime invocation creates zero filesystem
  entries. The no-files requirement remains a hard gate, not an assumption.
- The prototype PR remains draft and unmerged. Do not merge or deploy it without
  explicit user approval.
