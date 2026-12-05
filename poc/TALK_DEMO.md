# Live demo: Qwen to SmolLM, without and with UnAI

This demo shows the **bridge** mode. A source model establishes a small project fact; a different target model is asked to recall it in a clean request with no session context, then again with the source session packaged in an UnAI `.ctxb` bundle.

The source is Qwen2.5-0.5B Instruct (`qwen2.5:0.5b` in Ollama). The target is SmolLM2-360M Instruct (`smollm2:360m`). The script uses synthetic values only: `FENNEC-7314` and `Paper Harbor`.

## Before the talk

From the repository root, install Ollama if it is not already installed, then download both models once:

```sh
ollama pull qwen2.5:0.5b
ollama pull smollm2:360m
```

Run the demo once during rehearsal so the models are loaded and you know the machine can run both. The first generation after a cold start takes longer. Keep a terminal open for Ollama and a second one for UnAI.

## Live steps

1. If Ollama is not already running, start the local service in its own terminal:

   ```sh
   ollama serve
   ```

2. In the repository's terminal, create and keep the transfer bundle while running both target comparisons:

   ```sh
   python3 poc/run_two_model_transfer.py \
     --bundle-out /tmp/unai-qwen-to-smollm.ctxb \
     --report /tmp/unai-qwen-to-smollm-report.json
   ```

3. The script asks Qwen to establish the fact, writes the conversation and runtime metadata to the `.ctxb`, reopens and verifies the bundle, and asks SmolLM for the two exact values. It then sends the same recall question to SmolLM with no imported conversation as the baseline.

4. Open the resulting bundle and report to show what UnAI carried:

   ```sh
   python3 -m ctxbridge.cli inspect /tmp/unai-qwen-to-smollm.ctxb
   cat /tmp/unai-qwen-to-smollm-report.json
   ```

5. Point to these report fields:

   - `target_response_without_bundle`: the target's answer with no transferred session.
   - `target_response_with_bundle`: the answer when the reloaded UnAI transcript is supplied.
   - `checks.target_baseline_did_not_contain_either_value` and `checks.target_recovered_both_values_from_imported_context`.
   - `passed: true` means the bundle integrity, original source log, transcript turns and both recall checks passed.

## Talk track

“The source and target are different open models. The target gets the same question in both runs. The only difference is that the second prompt is built from the conversation and metadata reopened from UnAI's bundle. The no-context baseline doesn't have the generated project facts; the imported context lets the target recover them.”

The `.ctxb` here is a semantic **bridge**: it transfers recorded conversation context across model families. It does not transfer Qwen's KV cache, make SmolLM behave like Qwen, or claim bit-for-bit continuation. The separate MLX-LM proof demonstrates same-stack exact cache restoration.

## If the live run fails

- If Ollama is unreachable, check that `ollama serve` is still running and that the API is available at `http://127.0.0.1:11434`.
- If a model is missing, pull its exact tag again with `ollama pull qwen2.5:0.5b` or `ollama pull smollm2:360m`.
- If `passed` is false, read the individual `checks` and model responses in the report. Do not describe that run as a successful transfer.
- If time or connectivity is limited, use the recorded rehearsal report at `poc/results/two-model-transfer.json` and inspect the retained synthetic `.ctxb` produced by the live command.
