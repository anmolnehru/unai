# Two-model transfer proof

This is a local proof of the **bridge** mode. It uses an actual first model to establish a conversation, serializes that conversation and source request into an UnAI `.ctxb`, reloads and validates the bundle, then builds the second model's prompt only from the stored runtime metadata and transcript events.

Default models:

- Source: `qwen2.5:0.5b` (0.5B parameters, approximately 398 MB in Ollama)
- Target: `smollm2:360m` (360M parameters, approximately 726 MB in Ollama)

Both model cards identify Apache-2.0 licensing: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct). The [Ollama library](https://ollama.com/library/qwen2.5) and [SmolLM2 library](https://ollama.com/library/smollm2) provide the local tags used here.

## Run it

Install and start Ollama, then pull the two small models:

```sh
ollama serve
ollama pull qwen2.5:0.5b
ollama pull smollm2:360m
python3 poc/run_two_model_transfer.py
```

The script writes a redacted, synthetic-only result report to `poc/results/two-model-transfer.json`. It removes the temporary `.ctxb` after the run. Pass `--bundle-out /path/to/example.ctxb` to keep the bundle or `--source-model` / `--target-model` to choose other locally installed Ollama models.

## Pass criteria

The run passes only when the target returns both unique values that were written into the source conversation, the same question without the bundle does not contain either value, the source payload's SHA-256 matches after bundle reload, and both transcript turns survive serialization and reload. Model replies and Ollama-provided model digests, sizes, and parameter details are stored in the result JSON.

This demonstrates semantic context transfer between two different open models and preservation of the serialized session. It does not claim identical model behavior, weights, or hidden runtime state; this run is `bridge`, not `exact`.

For a talk-ready setup, commands, stage-by-stage explanation and a short presenter script, see [TALK_DEMO.md](TALK_DEMO.md).

## Exact same-stack KV-cache resume (MLX-LM)

On an Apple Silicon Mac, this separate proof saves a real MLX-LM prompt cache into a `.ctxb`, reloads it from the bundle, and asks the same model to continue. It checks that the restored cache produces the same deterministic next answer as an uninterrupted in-memory cache and recovers a synthetic fact from the prior turn. The bundle includes SHA-256 fingerprints for the downloaded model weights, tokenizer, chat template, MLX-LM runtime, and its KV-cache bytes.

Install the optional runtime and run the proof:

```sh
uv venv .venv-mlx --python 3.12
uv pip install --python .venv-mlx/bin/python '.[mlx]'
.venv-mlx/bin/python poc/run_mlx_exact_cache.py
```

The run writes `poc/results/mlx-exact-resume.ctxb` (a reusable synthetic checkpoint) and `poc/results/mlx-kv-cache-restore.json` (the checks, fingerprints, output comparison and bundle digest). The first run downloads the 4-bit model from [Hugging Face](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit).

To prove the same cache can be restored in a **fresh process on another device**, run:

```sh
.venv-mlx/bin/python poc/restore_mlx_cache.py \
  --bundle poc/results/mlx-exact-resume.ctxb \
  --device cpu \
  --report poc/results/mlx-cpu-rehydration.json
```

The source proof captures on GPU by default. The restore process selects CPU before loading the pinned model and the bundle's cache, then asks the next question. A successful cross-device result reports `restore_mode: rehydrated`, shows GPU → CPU, and recovers `FENNEC-7314`. It does not claim bit-for-bit equality across devices. Use `--device gpu` to select the GPU; that is `exact` only when the recorded stack and hardware fingerprints match.

This validates a checkpoint after a completed assistant turn under greedy decoding. The RNG state is therefore explicitly null. It does not capture the host process, system/harness prompts outside the recorded context, permissions, open sockets, pending tool requests, worker memory, or arbitrary background agents. For those, a runtime or agent-manager adapter must expose a checkpoint API; a process descriptor is not a substitute.

## Cross-model Qwen KV-cache experiment

See [qwen_cross_model/README.md](qwen_cross_model/README.md) for the isolated trained Qwen2.5 base → Instruct experiment, reproduction commands, controls and recorded results.

## General → Coder failure baseline

See [qwen_general_to_coder/README.md](qwen_general_to_coder/README.md) for the separate Qwen2.5-Instruct → Qwen2.5-Coder-Instruct direct-cache baseline (0/10 versus 10/10 with full text), fixed evaluation cases and controls. Translator training is a future step.
