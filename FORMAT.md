# UnAI Context Bundle

`unai.context-bundle` is a portable package for moving an agent's working context between runtimes. A bundle is a ZIP file with the `.ctxb` extension. It keeps an interoperable event stream beside the source runtime's original records, attachments, workspace metadata, and adapter notes.

The package is designed around two transfer modes:

| Mode | Purpose | Fidelity claim |
| --- | --- | --- |
| `exact` | Continue inside a compatible model/runtime stack, or transform a recorded execution state using a stack-aware adapter | Exact continuation is claimed only when the adapter can prove the required model, tokenizer, template, runtime, prompt, sampler, and state fingerprints match. |
| `bridge` | Reconstruct a native session in a different harness or model family | Preserves known conversation, tool, asset, and workspace context; unsupported details remain in the source records with explicit loss notes. |

Architecture alone is not enough to establish exactness. A future exact adapter may need model checkpoint and tokenizer hashes, the serialized prompt or token IDs, chat-template revision, runtime and decoding configuration, RNG state, and a compatible KV cache or equivalent execution snapshot. A transcript that can be retokenized is a faithful replay of recorded messages, but it cannot promise the same next token as the original live runtime. UnAI never labels a transcript-only conversion `exact`.

An exact-capable runtime record should expose stable identifiers such as:

```json
{
  "mode": "exact",
  "model_stack": {
    "architecture": "llama",
    "checkpoint_sha256": "…",
    "tokenizer_sha256": "…",
    "chat_template_sha256": "…",
    "runtime": "llama.cpp",
    "runtime_version": "…"
  },
  "execution_state": {
    "prompt_token_ids": "runtime/prompt-token-ids.bin",
    "sampler_config": {"temperature": 0.2, "top_p": 0.9},
    "rng_state": "runtime/rng-state.bin",
    "kv_cache": "runtime/kv-cache.bin"
  }
}
```

If the checkpoint differs, a stack-aware adapter can still map the full conversation, tool protocol, images, and runtime metadata into another known architecture. That is a high-fidelity **bridge**: it can preserve the recorded context while the new model's next response may differ. The exact label is reserved for compatible state, not merely compatible architecture.

## Bundle layout

```text
manifest.json                 schema, lineage, fidelity, checksums
transcript/events.jsonl       ordered common events and source ordinals
source/<harness>.*            original native session records
workspace/context.json        cwd, Git root/branch/commit/status
workspace/tracked-diff.patch  optional, explicit opt-in
runtime/                      source runtime and model-stack metadata
artifacts/                    content-addressed images and other assets
```

The manifest's `files` map contains a SHA-256 digest and byte length for every payload file. Readers must reject unsafe paths, unsupported major versions, missing payloads, or digest mismatches. Source records are immutable evidence: an adapter writes a new target session and does not rewrite the source log.

## Common event envelope

Each JSONL line is an independent JSON object. A consumer can ignore unknown `kind` and `part.type` values while retaining the source package.

```json
{
  "ordinal": 8,
  "timestamp": "2026-12-04T18:25:30.000Z",
  "source_type": "response_item",
  "kind": "tool_call",
  "call_id": "call_abc123",
  "name": "exec_command",
  "input": {"cmd": ["bash", "-lc", "git status --short"]}
}
```

Initial event kinds are `message`, `tool_call`, `tool_result`, `reasoning_summary`, `runtime_context`, and `opaque_record`. Message parts include `text`, `image` (a reference under `artifacts/`), and `opaque`. Tool results keep their call ID, result payload, error state, and available exit code. `ordinal` links every projected item back to its original source line. Data that cannot be represented by the common model stays in the native source file.

## Runtime adapter contract

Adapters declare source and target harness/version, model-stack fingerprints, supported event and asset types, and a machine-readable loss report. They can produce either:

1. `exact`: all required fingerprints and state inputs are available and compatible;
2. `native`: same-harness format-preserving copy or continuation;
3. `bridge`: a target-native session with explicit transformations and omissions.

An adapter must never silently upgrade a lower-fidelity package. It must write to a new session ID, preserve source provenance, pair tool calls with results, and report unavailable files, tools, policies, and modalities before launch.

## Current implementation

Version 0.1 captures Codex rollout JSONL into a `.ctxb` file and imports the common conversation into Claude Code's local JSONL session store. The original Codex rollout is retained byte-for-byte, images with inline data are stored as content-addressed assets, and tracked workspace diffs are optional. This path is `bridge`; it does not transfer model internals, hidden instructions, encrypted reasoning state, Claude permissions, or untracked file contents.

Claude Code's on-disk format is explicitly internal and can change. The writer therefore creates a new session, validates its own bundle inputs, and keeps the raw Codex transcript in the portable package. Recheck the target adapter against the installed Claude Code version before relying on long-term imports.
