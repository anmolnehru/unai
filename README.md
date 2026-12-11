# UnAI

Session-context transfer across AI harnesses and experimental KV-cache transfer between models.

UnAI packages a session as a durable context bundle, then restores it through a native adapter. The bundle keeps both a common event stream and the source runtime's original records, so cross-harness imports can be useful without throwing away details the common format cannot express.

## Repository scope

This repository contains two related lines of work:

| Area | What it transfers | Implementation |
| --- | --- | --- |
| **Session context bundles and adapters** | Conversation records, tool calls/results, workspace context, and runtime metadata | Codex → Claude Code adapters and Ollama text-chat transfer on `main` |
| **Cross-model KV-cache experiments** | Per-layer attention keys and values, with learned mappings between different model checkpoints | General Qwen → Qwen-Coder translator, training code, evaluation runners, and recorded results on the [experiment branch](https://github.com/anmolnehru/unai/tree/feature/qwen-cross-model-kv-transfer/poc/qwen_general_to_coder/translator) |

Session transcript transfer and KV tensor transfer are separate mechanisms. The
Ollama text-chat adapter described below transfers conversation history; the
KV-cache translation prototype uses local open-weight inference and explicitly
supplies translated cache tensors to the target model.

The session-bundle design has two modes:

- **Exact** for compatible model/runtime stacks when required fingerprints and execution state are available.
- **Bridge** for different harnesses or models, where UnAI reconstructs the richest target-native session it can and reports what did not transfer.

Architecture by itself does not guarantee an exact continuation. A replay needs the model checkpoint, tokenizer, prompt/template, decoding settings, runtime behavior, and the relevant live state. UnAI will not label a transcript-only import exact.

## Cross-model KV-cache translation prototype

The KV-cache prototype and evaluation runners are part of **this repository**.
The General Qwen → Qwen-Coder implementation currently lives on
[`feature/qwen-cross-model-kv-transfer`](https://github.com/anmolnehru/unai/tree/feature/qwen-cross-model-kv-transfer),
not on `main`. Use these direct links to inspect the work:

- [Prototype overview, training method, and reproduction instructions](https://github.com/anmolnehru/unai/tree/feature/qwen-cross-model-kv-transfer/poc/qwen_general_to_coder/translator)
- [Live source/export and target/import runner (`demo.py`)](https://github.com/anmolnehru/unai/blob/feature/qwen-cross-model-kv-transfer/poc/qwen_general_to_coder/translator/demo.py)
- [KV translation and target inference (`runtime.py`)](https://github.com/anmolnehru/unai/blob/feature/qwen-cross-model-kv-transfer/poc/qwen_general_to_coder/translator/runtime.py)
- [Translator fitting (`train.py`)](https://github.com/anmolnehru/unai/blob/feature/qwen-cross-model-kv-transfer/poc/qwen_general_to_coder/translator/train.py) and [evaluation runner (`evaluate.py`)](https://github.com/anmolnehru/unai/blob/feature/qwen-cross-model-kv-transfer/poc/qwen_general_to_coder/translator/evaluate.py)
- [Results table: expected values, generated responses, and differences](https://github.com/anmolnehru/unai/blob/feature/qwen-cross-model-kv-transfer/poc/qwen_general_to_coder/translator/poc_200/README.md#all-ten-cases-in-one-table)

The source is `Qwen2.5-0.5B-Instruct`; the target is
`Qwen2.5-Coder-0.5B-Instruct`, using the pinned 4-bit checkpoints documented in
the experiment. The pipeline processes a conversation on the source, exports
its KV tensors, applies learned per-layer/per-head affine mappings, and passes
the translated cache plus follow-up tokens into the target's forward calls.
The earlier conversation text is not forwarded through the target model on
this translated-cache path. Neither model's weights are modified.

This is an experimental, model-pair-specific translation approach. Matching
tensor dimensions does not guarantee that the target can interpret the source
cache. The linked results document successful retrievals, character-level
errors, larger failures, and compatibility constraints. The experiment does
not establish universal KV portability or an exact continuation across models.

## First working path: Codex → Claude Code

The first adapter packages a Codex rollout and writes a new Claude Code session under the corresponding project. It carries user and assistant messages, tool calls and results, inline images, source model/session metadata, workspace Git state, and—if requested—the tracked diff. It also retains the original rollout byte-for-byte inside the bundle.

Every capture now adds `runtime/active-context.json`: a deterministic, source-linked current-task and next-step handoff, including unresolved tool calls. Optional process descriptors and explicit agent-manager JSON snapshots can travel with it:

```sh
unai capture <session-id-or-rollout-path> --process 12345 --agent-snapshot agent-state.json
```

Process metadata is for inspection and manual relaunch, not process restoration. Agent-manager snapshots are supplied by the user or that manager's adapter; UnAI cannot infer or resume an arbitrary background worker from a PID.

### Install and use

Requires Python 3.11 or newer. From a checkout:

```sh
python3 -m pip install .
unai sessions
unai capture <session-id-or-rollout-path> --out handoff.ctxb
unai inspect handoff.ctxb
unai import handoff.ctxb
claude --resume <printed-session-id>
```

To include the tracked workspace diff, add `--include-diff` to `capture`. It does not copy untracked or ignored file contents. If the recorded workspace path is unavailable on the destination machine, select a workspace with `unai import handoff.ctxb --cwd /path/to/project`.

The importer leaves the source session untouched and creates a fresh Claude session ID. Use `unai import ... --launch` to open it immediately. The destination path can be redirected for a disposable import with `--config-dir`.

### Ollama text-chat transfer

UnAI can capture normal local `ollama run` chats through a transparent local API proxy. Install the shim once:

```sh
unai install-ollama-capture
source ~/.zshrc
```

After reloading the shell, run Ollama as usual from the project directory:

```sh
ollama run qwen2.5:0.5b
```

UnAI records each completed chat turn under `.unai/sessions/` in that working directory. To let the next normal Ollama run load a source session automatically, prepare a one-time transfer:

```sh
unai transfer \
  --source-model qwen2.5:0.5b \
  --source-dir . \
  --target-model smollm2:360m \
  --prepare
ollama run smollm2:360m
```

Run the target command from the target directory (the source directory by default). For Ollama's chat API, the shim attaches the captured source transcript to every target turn because the interactive CLI does not retain proxy-added messages between requests. It consumes the prepared-transfer marker after the first successful response, keeps the source history available for the life of that target run, and records the new target session with a link to its source bundle. This is a transcript bridge: it does not transfer Ollama's KV cache. To launch an UnAI-managed target chat directly instead, omit `--prepare`; add `--prompt "..."` to ask one question and exit. The capture files stay local, and UnAI adds a `.gitignore` inside its session directory so transcripts are not accidentally committed. `unai uninstall-ollama-capture` removes both command shims and the PATH entry.

### What is and is not transferred

The import is a bridge, not a claim that Claude becomes the Codex model. Historical tool activity is represented in the native conversation; new actions run under Claude Code's current tools and permissions. Codex-only runtime state, hidden system instructions, encrypted reasoning, and server-side/model state cannot be reconstructed from the rollout. The full source records remain available in the `.ctxb` bundle, and the Claude transcript includes a clearly labeled generated transfer note.

Claude Code documents its session paths, but its JSONL record format is internal and may change. This adapter follows the observed format described in [txcript's Claude Code format notes](https://github.com/skillsynchq/txcript/blob/main/docs/formats/claude-code.md) and [Claude Code session documentation](https://code.claude.com/docs/en/sessions). The architecture borrows txcript's useful common-transcript and harness-adapter approach; UnAI adds a self-contained context package, source-log retention, workspace/runtime evidence, and an explicit fidelity contract.

## Bundle format

See [FORMAT.md](FORMAT.md) for the `.ctxb` layout, common event envelope, exact/bridge modes, and adapter rules.

## Proof of concept and tests

Run the local, dependency-free transfer checks with:

```sh
python3 -m unittest discover -s tests -v
```

The same unit suite runs in GitHub Actions on pushes to `main` and on pull requests. The model proof uses local weights and is kept separate from CI so ordinary contributors do not need to download model files.

For an actual model-to-model handoff, see [poc/README.md](poc/README.md). It runs two small Apache-2.0 instruction models through local Ollama, stores the first model's chat in a `.ctxb`, reloads the common events, and asks the second model to recover a generated fact. A no-context comparison checks that the second model did not already know the fact. The recorded run is in [poc/results/two-model-transfer.json](poc/results/two-model-transfer.json).

The [talk demo runbook](poc/TALK_DEMO.md) gives the exact Qwen2.5-0.5B → SmolLM2-360M steps, including the no-context baseline and the `.ctxb` transfer run.

For real same-stack execution-state restoration, the optional MLX-LM proof serializes a live KV cache into `.ctxb`, restores it after reading the bundle, then compares the next answer against uninterrupted continuation. It uses a small Qwen2.5 0.5B 4-bit open-weight model and reports exact model/tokenizer/template/runtime fingerprints. See the MLX section in [poc/README.md](poc/README.md).

## Repository status

This is an early prototype. Codex capture and Claude Code bridge import are implemented as `bridge`. The MLX-LM proof implements open-weight exact same-device cache resume plus fresh-process CPU/GPU cache rehydration when the model/runtime layout is compatible. It does not cover stochastic RNG state or arbitrary processes and agents; adapters for runtimes such as llama.cpp and agent managers can add their own native checkpoints under the same explicit fidelity contract.

## License

Apache-2.0. See [LICENSE](LICENSE).
