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
