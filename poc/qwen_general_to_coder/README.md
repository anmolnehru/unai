# Qwen general → Qwen-Coder: direct KV reuse baseline

This directory preserves a **failed direct-transfer baseline**, before training
any cache translator. A separate `translator/` module fits paired-KV mappings
using new training data; it does not change the baseline results.

## Cross-model translator PoC

The [200-prefix translator PoC](translator/poc_200/README.md) focuses on the
cross-model result: **0/10 direct reuse → 3/10 translated**, with all ten raw
response comparisons, the three one-character misses, and the larger failures.

## Result

The target answered **0/10** cases correctly using the source's imported KV
cache, versus **10/10** when processing the same conversation as text. The target
without earlier context answered **0/10**. The source's own exported/restored
cache answered **10/10**, matching its native-context answers.

The isolated rerun also checks exporting a cache under the **target's own
weights** and restoring it into that same target, to distinguish a cross-model
failure from a broken target restoration path. See the recorded report for this
control and its generated-token comparisons. It scored **10/10**, and restored
target token sequences matched native-target sequences in every case.

| Condition | Correct cases |
| --- | ---: |
| Source KV → target | **0/10** |
| Target full conversation text | **10/10** |
| Target own KV → target | **10/10** |
| Target without context | **0/10** |
| Source own KV → source | **10/10** |
| Source native full text | **10/10** |

The cases cover three single facts, two two-fact questions, two Python function
names, two longer contexts, and one corrected instruction. This is a small
synthetic screen, not a general performance benchmark.

## Exact trained checkpoints

| Role | Model | Pinned revision |
| --- | --- | --- |
| Source | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3` |
| Target | `mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit` | `6b16732e5af5cd9bd600186ad59fa618867ef7a4` |

Both are trained models, with 24 layers, hidden dimension 896, intermediate
dimension 4864, 14 query heads, 2 KV heads and head dimension 64. Model weights
use 4-bit quantization with group size 64; KV tensors are not quantized.
The runtime used is MLX-LM 0.32.2 and MLX 0.32.5 on Apple Silicon.

The native tokenizer backend fingerprints match. The default chat templates
differ, so the source is explicitly rendered with the target's template. This
changes input formatting, not model weights or cache tensors. Exact source and
target token-ID equality is checked for every prefix and follow-up.

The existing experiment's `normalized_config` helper omits `eos_token_id`,
`max_window_layers` and absent/false `use_mrope` from comparison metadata. Sliding
window attention must be disabled and multimodal RoPE inactive. For these pinned
conversions the raw compatibility check found only a template mismatch; no
additional model-layout or tokenizer bypass is used. Target stopping behavior
is retained. Weight fingerprints differ; parameter layouts and cache dimensions
match. All normalizations are included in the report.

## What the runner does

1. Read the fixed ten cases in `cases.json`.
2. Ask the source to read each context and reply `READY`. Preserve its actual
   generated answer, not a canned substitute.
3. Export the recorded exchange using the source model. The current exporter
   recomputes its cache from that recorded text, then writes the actual KV
   arrays, prefix token IDs and metadata into `.ctxb`.
4. Load those arrays into the target and provide only the new follow-up tokens.
   No learned transformation, reshaping, fine-tuning, or prefix text replay is
   used on this response path.
5. Generate independent target-full-text, target-self-cache, target-no-context,
   source-self-cache, and source-native controls. The optional first-token logit
   controls from the shared helper run separately after the transferred-cache
   response, and cannot feed it.
6. Score an answer as correct when all expected literal values appear,
   case-insensitively. The corrected-instruction case also rejects the old value.
   This is substring-based recall scoring, not a judgment by another model.

A successful process exit means the screen completed, not that transfer worked.
Read `summary` and `native_correct_transfer_wrong` in `results/direct-reuse/report.json`.

## Evidence of actual cache reuse

Each trial records the first target forward-call length and every layer's
pre-call offset. The imported prefix spans **55–2,504 tokens**. In each case,
all 24 restored offsets equal the prefix length and the first target call
contains only the follow-up suffix. Thus the observed 0/10 is an answer-quality
failure after real cache injection, rather than an importer refusing the input.

One concrete case has expected answer `RAVEN-ACD13FDB`:

- Full-text target answer: `RAVEN-ACD13FDB`.
- Source-cache target answer: repeated digits beginning `12345678901234567890`.

All ten cases showed a gap where the target answered correctly from full text
and incorrectly from the source cache. That makes this pair a candidate for
translator training, but does not establish that a simple linear translator
will succeed.

## Reproduce

From the repository root, on Apple Silicon with Python 3.12:

```sh
python3 -m pip install -r poc/qwen_general_to_coder/requirements.txt
HF_HUB_DISABLE_XET=1 HF_HOME=/tmp/unai-hf-cache \
  python3 poc/qwen_general_to_coder/baseline.py \
  --model-dir /tmp/unai-general-coder-models --download \
  --out-dir /tmp/unai-general-coder-rerun
```

The pinned weight files total approximately 556 MB, plus tokenizers/metadata.
`--download` is optional when the model directories are already populated.
Existing model directories can be selected without downloading again:

```sh
python3 poc/qwen_general_to_coder/baseline.py \
  --source-dir /path/to/general-checkpoint \
  --target-dir /path/to/coder-checkpoint \
  --out-dir /tmp/unai-general-coder-rerun
```

Use the pinned checkpoints above; arbitrary supplied directories are not
identified by their names. Their loaded parameter fingerprints are recorded.
The default fixture path is the checked-in `cases.json`. Use a new output
directory to preserve the checked-in baseline. An existing output directory's
report files are overwritten. `.ctxb` files remain local and are excluded by
the repository's existing Git ignore rule; model weights are not checked in.

## Directory layout and tests

- `baseline.py`: runnable, pair-specific direct-transfer experiment.
- `cases.json`: fixed evaluation cases. **Do not train on these cases.**
- `results/direct-reuse/report.json`: aggregate results, model fingerprints,
  normalizations, actual responses, controls and per-case traces.
- `results/direct-reuse/<case>/trial.json`: individual case results.
- `tests/`: scoring and artifact consistency checks without model downloads.
- `requirements.txt`: references the already tested optional MLX runtime.

The runner reuses serialization/inference helpers in `../qwen_cross_model/`.
It does not modify them, the production CLI, or the bundle implementation.

```sh
python3 -m unittest discover -s poc/qwen_general_to_coder/tests -v
```

## Paired-KV translator training

The separate [`translator/`](translator/README.md) module now fits per-layer,
per-head affine key/value maps using new synthetic input prefixes. It uses
1,000 training prefixes and 100 validation prefixes, with no follow-up questions
or answer supervision. The frozen baseline above is unchanged. See the training
README for the exact method, reproducibility commands, artifacts and limits.

Training loss is not evidence of useful transferred context. The subsequent
[follow-up evaluation](translator/EVALUATION.md) scores 3/10 for the best
translator, versus 0/10 direct reuse and 10/10 native target context.
The ten baseline cases are excluded from training; collect additional untouched
evaluation cases before claiming generalization.
