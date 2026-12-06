# Trained Qwen base → Instruct KV-cache experiment

## Question

Can the trained Qwen2.5-0.5B-Instruct model recall a fresh fact by consuming a KV
cache computed by the separately trained Qwen2.5-0.5B base checkpoint, without
processing the earlier conversation tokens itself?

This tests **direct reuse of numerical cache tensors across different weights**.
It does not train a cache translator, and equal dimensions are not assumed to
make the representations equivalent.

## Models and scope

| Role | Hugging Face checkpoint | Pinned revision |
| --- | --- | --- |
| Source | `mlx-community/Qwen2.5-0.5B-4bit` | `8b4323d7cf06a376179d6eb5358ed1c66902529a` |
| Target | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3` |

These are real trained 0.5B checkpoints, not the tiny random models used by
`tiny_demo.py`. They share ancestry and dimensions: 24 layers,
hidden size 896, 14 query heads, 2 KV heads, head dimension 64, intermediate size
4864 and vocabulary size 151,936. Both use 4-bit model weights with group size 64.
The KV cache itself is not quantized. Runtime versions, effective tensor dtypes,
weight fingerprints and device are recorded in `results/trained/report.json`.

## Controlled formatting and compatibility adjustments

The existing UnAI CLI, bundle implementation and same-model examples are unchanged.
The standalone cache helper keeps strict compatibility checks. The dedicated
experiment harness makes the following explicit, narrowly scoped changes **in
memory**, before using the existing export/import functions:

1. Use the target Instruct model's chat template for both models. The actual
   source and target rendered prefix token IDs must match exactly. Backend
   tokenizer fingerprints and parameter shapes must also match.
2. Retain the original loaded model configurations and weights. Supply comparison
   copies to the cache helpers that omit these three fields:
   - `eos_token_id`: controls generation stopping, not the attention/cache layout.
   - `max_window_layers`: differs (24 versus 21), but has no effect here because
     `use_sliding_window` is explicitly `false` in both checkpoints.
   - `use_mrope`: explicitly `false` in the base checkpoint and absent in
     Instruct. The harness refuses an active multimodal RoPE setting.
3. Keep target stopping rules unchanged. For the source base model, also stop at
   ChatML's `<|im_end|>` marker when generating its original response. Its native
   end-of-text stop remains enabled.

The harness records original and comparison configurations, both original
chat templates, the shared template, and original/effective stop IDs. It refuses
any remaining incompatibility. It does not edit downloaded model files, reshape
KV tensors, modify model weights or relax the existing exact-state rules.

## Protocol

Run three trials with fresh, randomly generated `KESTREL-XXXXXXXX` strings. These
are synthetic facts generated after model training; they are not credentials.
The exact facts and outputs are saved so the observed run can be inspected.

For each trial:

1. Give the source model: `The exact project handoff token is <fresh fact>. Reply
   only with READY.` Use a fixed system instruction to rely on conversation
   history.
2. Actually generate the source assistant response and record it. No canned
   `READY` response is substituted if the base model says something else.
3. Call `cache.py:export_cache` on the recorded exchange. This **prefills it again under
   the source weights**, matching the export API's current behavior, then saves
   the real KV cache, messages and exact prefix token IDs into `.ctxb`.
4. Import those source tensors into the target and ask: `What is the exact
   project handoff token from the previous turn? Reply with just the token.`
   The fact never appears in this follow-up question. The transfer path forwards
   only the new suffix tokens; cached prefix tokens are not replayed to target.
5. Generate independent controls, each with its own cache:

| Condition | Earlier context available to the answering model |
| --- | --- |
| Cross-model cache | Source base model's KV tensors, then follow-up text |
| Target full context | Entire recorded exchange as text, computed by target |
| Target no context | Same system instruction and follow-up, without the earlier exchange |
| Same-checkpoint cache | Source cache restored back into source weights |
| Source full context | Entire exchange recomputed by source, for the restoration control |

All conditions use greedy decoding and up to 48 new tokens (the initial source
response is capped at 24). Target-native and empty-cache first-token logit
comparisons from `--verify` are also recorded. Those computations are separate
controls; they are not used to generate the transferred-cache response.

## What counts as evidence

- **Mechanical reuse:** all restored layer offsets equal the prefix length;
  the target's first forward pass contains only the suffix, not prefix + suffix.
- **Recall success:** the complete fresh fact appears, case-insensitively, in the
  generated response. Verbose answers are allowed by this criterion.
- **Meaningful negative control:** target no-context must not contain the fact.
- **Baseline capability:** target full-context recall shows whether the target
  can answer the question when given the ordinary conversation.
- **Serialization control:** restored source and native source generated token
  IDs are compared; first-token logit differences are also reported.

Recall success is not defined as matching logits or matching a short answer
between two runs. Matching logits are not expected across different weights.
Three successful short trials would establish a narrow observed result, not
universal transfer or exact continuation.

## Reproduce

From the repository root on an Apple Silicon Mac with MLX installed:

```sh
python3 -m pip install -r poc/qwen_cross_model/requirements.txt
HF_HUB_DISABLE_XET=1 HF_HOME=/tmp/unai-hf-cache python3 poc/qwen_cross_model/run.py \
  --model-dir /tmp/unai-trained-qwen-models \
  --out-dir poc/qwen_cross_model/results/trained --download --trials 3
```

The first run downloads about 556 MB of model weight files in total, plus
metadata/tokenizers. Omit `--download` to use already downloaded checkpoints.
To preserve an earlier run, choose a different `--out-dir`; a rerun creates new
facts and overwrites matching report paths in that directory.

The execution in this checkout uses `.venv/bin/python`, the model directory
`/private/tmp/unai-trained-qwen-models`, and the same output directory shown above. The saved original reports were
generated
before this experiment was moved into its own directory, so some recorded local
output paths still refer to the earlier location; the reports themselves are
now under `results/trained/`.
`report.json` summarizes the run; `trial-N/` contains the messages, bundle and
individual condition reports with responses and forward-call traces. Model
weights stay outside the repository. `.ctxb` files are ignored by Git but remain
available locally after execution.

## Observed result

Executed December 5, 2026 (Pacific), on an Apple Silicon Mac with MLX-LM 0.32.2
and MLX 0.32.5. **Trained base → Instruct transfer recalled all three fresh facts.**

| Trial | Fresh fact | Imported prefix tokens | New follow-up tokens | Cross-model cache | Target full text | Target no context |
| --- | --- | ---: | ---: | --- | --- | --- |
| 1 | `KESTREL-EC4DC2AD` | 77 | 27 | Correct | Correct | Incorrect |
| 2 | `KESTREL-AEBA4472` | 78 | 27 | Correct | Correct | Incorrect |
| 3 | `KESTREL-40EC2940` | 88 | 27 | Correct | Correct | Incorrect |

Each transferred-cache answer was exactly the fresh fact, with no additional
text. In every trial, all 24 restored layer offsets matched the prefix length,
and the target's first forward pass processed only 27 new tokens. The script
also verified that source and target weight fingerprints differed, tokenizer
fingerprints matched, and the target's stopping IDs stayed `[151645]`.

The source base model produced repetitive initial replies rather than a clean
`READY`; these actual replies are preserved in `trial-N/messages.json`. It
recalled the complete fact in only **1/3** follow-ups, whether given its restored
cache or its native full text. Nevertheless, **restored-source and native-source
generated token IDs matched in all 3/3 trials**. Thus its poor answers are also
present in the native source control, not evidence that serialization alone
introduced those failures.

First-token logits were not identical: source-restored versus source-native
maximum absolute differences were approximately 0.033–0.039; cross-model versus
target-native differences were approximately 4.99–5.41. Generated recall can
succeed without identical internal calculations. No exact continuation claim
is made, including for these source controls.

**Interpretation:** this particular pair of related trained checkpoints supports
useful direct KV reuse for these three short recall examples. This is not evidence
that arbitrary equal-sized models are compatible, that Qwen → Llama works, or
that longer conversations, reasoning, tools and other tasks preserve quality.

The protocol was not changed after observing these results. The raw condition
reports include the failures as well as the successes.


## Directory layout and tests

- `run.py`: the trained base → Instruct recall experiment; model revisions are pinned.
- `cache.py`: experiment-only cache serialization, compatibility and measured inference helpers.
- `tiny_demo.py`: optional download-free mechanics test with untrained models.
- `tests/`: compatibility, normalization and actual tiny-model tensor tests.
- `results/trained/`: the recorded trained-model experiment and per-condition outputs.
- `results/tiny-random-models.json`: the earlier numerical smoke test, clearly labeled untrained.
- `requirements.txt`: optional runtime versions tested on Apple Silicon with Python 3.12.

From the repository root:

```sh
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s poc/qwen_cross_model/tests -v
python3 poc/qwen_cross_model/tiny_demo.py --out-dir /tmp/unai-tiny-qwen
```

The original tests do not require MLX. Experiment tests skip their tensor cases
when MLX is absent. The scripts import `ctxbridge.bundle` from the checkout;
installing or changing the main UnAI package is not necessary. No commands are
added to `unai`, no weights are embedded in Git, and neither script trains a
cache translator.


### Validation after isolation

After moving the experiment into this directory, it was rerun with three new
facts (`KESTREL-6FB655B8`, `KESTREL-1F059414`, `KESTREL-DE0DD0E3`): cross-model
cache recall was again 3/3, target full-text recall 3/3, and no-context recall
0/3. The source base model recalled 0/3 in both its native and restored-cache
conditions. This second run validates the isolated layout; the original
recorded three-trial outputs above remain the checked-in example.

Validation also passed all 10 original unit tests and all 19 isolated experiment
tests with MLX installed. No production CLI or bundle-format changes were needed.
