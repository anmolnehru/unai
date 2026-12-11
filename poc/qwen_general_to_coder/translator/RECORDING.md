# Recording the live source → target KV transfer

`demo.py` emits concise `[INFO]` logs around real model and cache operations.
It generates both answers live and preserves them without filtering or repair.
It does not run full-text comparison conditions or print PASS/FAIL verdicts.
Source export and target import are separate commands/processes; you can run
them in separate terminal windows while recording.

## Setup before recording

From the repository root, use the existing MLX virtual environment. If needed,
install `translator/requirements.txt` in that environment. Download the pinned
General Instruct and Coder Instruct checkpoints once:

```sh
.venv/bin/python poc/qwen_general_to_coder/translator/demo.py download \
  --model-dir poc/qwen_general_to_coder/.local/models
```

This is about 556 MB of model weights plus tokenizer/configuration files. It
does not modify the Ollama installation. Models and demo sessions under
`.local/` are excluded from Git. This recording uses MLX-LM, not Ollama.

The trained `results/translator-training-v1/translator-0200.npz` must be present.
It is a local generated artifact, not included in Git. If it is missing, use the
training instructions in [README.md](README.md), with the downloaded
`.local/models/source` and `.local/models/target` checkpoint paths; then pass the
new training output directory to **both** commands via `--training-dir`.

## 1. Source: generate a response and export its cache

Run from the repository root:

```sh
.venv/bin/python poc/qwen_general_to_coder/translator/demo.py export \
  --model-dir poc/qwen_general_to_coder/.local/models \
  --session poc/qwen_general_to_coder/.local/recording-01 \
  --case two-facts-1
```

The logs show the actual source checkpoint being loaded, the source prompt,
its unmodified generated response, source processing to build the export cache,
and the resulting file path and token count. The exporter **recomputes** the
source cache from the newly recorded exchange; it does not snapshot an arbitrary
running chat or the generation helper's private cache.

Use a new session path for each take. The exporter refuses to overwrite an
existing nonempty session. To demonstrate a previously observed one-character
failure, use `--case single-fact-1` with a different session directory. Other
case names are listed in `../cases.json`; no case's expected answer is used to
construct or replace a generated response.

## 2. Target: load the cache, translate it, and ask the follow-up

In another terminal, run from the same repository root:

```sh
.venv/bin/python poc/qwen_general_to_coder/translator/demo.py import \
  --model-dir poc/qwen_general_to_coder/.local/models \
  --session poc/qwen_general_to_coder/.local/recording-01 \
  --checkpoint-prefixes 200
```

The logs identify the target checkpoint, imported source-cache length, selected
translator, number of layer/head mappings applied, follow-up question, and
number of new tokens passed to the target. The target response is printed as
actually generated, without punctuation fixes, canned substitutions, or
replaying a saved answer.

The shared importer reads/tokenizes stored history for boundary checks, then
supplies the populated cache through the model's `cache` argument and forwards
only the follow-up tokens. The logs describe that call; they do not claim that
cache length/growth proves attention dependence, correct recall, or useful
reuse. Read the actual answer to assess the outcome. Source and target model
weights, cache tensor layouts, and translator artifact hashes must match the
training metadata or the command stops with an error.

## Files retained per take

- `source-cache.ctxb`: original source cache in Safetensors inside a ZIP bundle,
  plus transcript and metadata.
- `source.json`: source prompt, unmodified generated response, selected case,
  and export metadata.
- `target-0200.json`: unmodified target response and runtime forward-call records.

The original failure baseline, training artifacts, and recorded ten-case
results are not overwritten by these commands. This is a new inference run;
the actual output is not guaranteed to reproduce the earlier answer.
