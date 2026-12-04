# UnAI

Portable session context for AI harnesses and model stacks.

UnAI packages a session as a durable context bundle, then restores it through a native adapter. The bundle keeps both a common event stream and the source runtime's original records, so cross-harness imports can be useful without throwing away details the common format cannot express.

The design has two modes:

- **Exact** for compatible model/runtime stacks when required fingerprints and execution state are available.
- **Bridge** for different harnesses or models, where UnAI reconstructs the richest target-native session it can and reports what did not transfer.

Architecture by itself does not guarantee an exact continuation. A replay needs the model checkpoint, tokenizer, prompt/template, decoding settings, runtime behavior, and the relevant live state. UnAI will not label a transcript-only import exact.

## First working path: Codex → Claude Code

The first adapter packages a Codex rollout and writes a new Claude Code session under the corresponding project. It carries user and assistant messages, tool calls and results, inline images, source model/session metadata, workspace Git state, and—if requested—the tracked diff. It also retains the original rollout byte-for-byte inside the bundle.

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

### What is and is not transferred

The import is a bridge, not a claim that Claude becomes the Codex model. Historical tool activity is represented in the native conversation; new actions run under Claude Code's current tools and permissions. Codex-only runtime state, hidden system instructions, encrypted reasoning, and server-side/model state cannot be reconstructed from the rollout. The full source records remain available in the `.ctxb` bundle, and the Claude transcript includes a clearly labeled generated transfer note.

Claude Code documents its session paths, but its JSONL record format is internal and may change. This adapter follows the observed format described in [txcript's Claude Code format notes](https://github.com/skillsynchq/txcript/blob/main/docs/formats/claude-code.md) and [Claude Code session documentation](https://code.claude.com/docs/en/sessions). The architecture borrows txcript's useful common-transcript and harness-adapter approach; UnAI adds a self-contained context package, source-log retention, workspace/runtime evidence, and an explicit fidelity contract.

## Bundle format

See [FORMAT.md](FORMAT.md) for the `.ctxb` layout, common event envelope, exact/bridge modes, and adapter rules.

## Repository status

This is an early prototype. Codex capture and Claude Code bridge import are implemented. The exact-state profile is specified for future stack-aware adapters; it is not implemented for open-weight runtimes yet. Next adapters should target known local stacks (for example, a particular checkpoint + tokenizer + chat-template + inference runtime) and only advertise exact continuation when their fingerprints prove compatibility.

## License

Apache-2.0. See [LICENSE](LICENSE).
