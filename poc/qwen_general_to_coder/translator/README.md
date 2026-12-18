# Paired-KV translator training

This module trains a General → Coder KV translator from **input prefixes only**.
There are no follow-up questions, generated replies, answer labels, or changes
to either model's weights. The original ten-case direct-reuse baseline remains
unchanged in `../results/direct-reuse/`.

## Data and model inputs

`data.py` deterministically generates 1,000 synthetic training prefixes and 100
validation prefixes with seed `20261206`. Prefixes mix invented facts, numeric
values, configurations, Python code, event records, and corrections. Validation
uses separate values and sentence/layout families. These are narrow synthetic
data, not a sample of general conversational usage or an untouched final test.

Both model weights must match the fingerprints in the frozen baseline report.
The source is `mlx-community/Qwen2.5-0.5B-Instruct-4bit`; the target is
`mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit`, at the pinned revisions in the
parent README. The source uses the target's chat template, with the existing
explicit configuration normalization. Full rendered token-ID equality is
checked for every prefix before truncating both inputs to the same first 512
tokens. Each prefix is processed independently with fresh caches.

The runner samples at most 128 uniformly spaced positions per prefix, including
both endpoints. Adjacent positions are correlated; the paired-position count
must not be interpreted as the number of independent training examples. The
saved JSONL contains the full messages, while the report records truncation,
sampling, rendered lengths, generator seed, and corpus fingerprints.

## What is learned

There is one affine map for each of 24 layers × 2 KV heads × 2 tensor kinds:

```
predicted_target = source @ W + bias
```

That is **96 maps**, each with a 64×64 weight matrix and a 64-element bias:
399,360 fitted parameters in total. No transformer or neural-network optimizer
is used. Paired sufficient statistics are accumulated on the GPU in float32;
NumPy solves the ridge-regression systems in float64. Artifacts store float32
matrices. The bias is not regularized. The objective per map is mean squared
vector residual plus `lambda * ||W||²`.

Keys are fitted **after RoPE**, exactly as stored in MLX's ordinary KVCache.
This is an initial modeling choice, not a claim that arbitrary per-head key
matrices commute with positional rotation. Generalization to other positions,
longer contexts, and generation remains unverified. Values are fitted in their
stored representation as well. Head indices and layer indices are aligned
one-to-one; no learned head permutation or cross-layer mapping is included.

Ridge strengths `1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1` are compared on held-out
paired-KV MSE. Checkpoints after 50, 200 and 1,000 training prefixes each choose
their own best ridge strength. Training is deterministic closed-form fitting,
so these are data-size checkpoints, not gradient-training epochs.

## Run

Use Python 3.12 and the optional MLX environment on Apple Silicon:

```sh
python3 -m pip install -r poc/qwen_general_to_coder/translator/requirements.txt
python3 poc/qwen_general_to_coder/translator/train.py \
  --source-dir /path/to/general-instruct-checkpoint \
  --target-dir /path/to/coder-instruct-checkpoint \
  --out-dir poc/qwen_general_to_coder/results/translator-training-v1
```

The downloaded checkpoints used locally are at
`/private/tmp/unai-trained-qwen-models/target` (General Instruct) and
`/private/tmp/unai-screen-models/coder` (Coder Instruct). The word `target` in the
first directory belongs to the earlier Base → Instruct experiment, not this
experiment's model role. Fingerprints, rather than directory names, enforce
model identity. No download is performed by this trainer.

Output directories must be empty or new, so earlier runs are not overwritten.
For a short mechanics check, add:

```sh
--train-count 4 --validation-count 2 --checkpoints 4 \
--max-tokens 128 --sample-positions 32
```

## Artifacts and interpretation

- `train.jsonl`, `validation.jsonl`: exact generated prefix messages.
- `report.json`: model identity, normalization, data provenance, fitting method,
  per-map losses, data-size checkpoints, artifact hashes, and limitations.
- `translator-NNNN.npz`: `weights` of shape `[24, 2, 2, 64, 64]` and `bias` of
  shape `[24, 2, 2, 64]`. Axes are layer, K/V (`0=key`, `1=value`), KV head,
  then vector dimensions. The row-vector multiplication convention is above.
- `train-moments.npz`, `validation-moments.npz`: sufficient statistics for
  independent refitting and verification without running models again.

Locally generated `.npz` and prefix `.jsonl` files are excluded from Git;
compact reports and generation code are retained in the repository. Raw per-token KV tensors are
released after their moments are accumulated, rather than storing gigabytes
of activation data. Only the sampled positions contribute to regression loss.

A lower held-out KV error establishes a better tensor fit for these prefixes.
**It does not establish successful context transfer or answer quality.** This
stage does not apply the translator to an imported cache or run follow-up
questions. End-to-end transfer evaluation is a subsequent experiment.

The parent README documents all unchanged direct-reuse controls. CPU tests:

```sh
python3 -m unittest discover -s poc/qwen_general_to_coder/tests -v
```

Verify the saved artifact hashes and recompute held-out losses on the CPU:

```sh
python3 poc/qwen_general_to_coder/translator/verify.py \
  poc/qwen_general_to_coder/results/translator-training-v1
```

This writes `verification.json`, including a constant-prediction control using
the final training target means. Comparing against that control distinguishes
learning a source-dependent map from simply predicting the target's average KV.
The verifier reloads float32 saved weights rather than trusting in-memory fits.

## Recorded first run

`../results/translator-training-v1/` contains the exact prefixes, training
report, verification report and source-code fingerprints. The local run took
373 seconds after setup. Training prefixes contained 320,609 rendered tokens;
validation prefixes contained 34,695. No prefix needed truncation at 512 tokens.
The regression sampled 128,000 training positions and 12,800 validation
positions per map.

| Training prefixes | Selected ridge | Held-out paired-KV MSE |
| --- | ---: | ---: |
| Direct reuse, no translator | — | 2.122658 |
| Constant training target mean, no source signal | — | 2.395737 |
| 50 | 0.01 | 0.391872 |
| 200 | 0.01 | **0.388131** |
| 1,000 | 0.001 | 0.388633 |

The final 1,000-prefix fit reduces KV MSE by 81.69% relative to direct reuse.
The 200-prefix checkpoint has slightly lower validation error, so there is no
monotonic improvement with more training prefixes in this run. All three saved
artifacts passed hash, shape, finite-value and independently recomputed loss
checks. The final fit also improves on the mean-only control by 83.78%.

These percentages refer to tensor regression error, not answer accuracy. The
recorded failure baseline remains 0/10 direct transfer. At the end of this
training-only run, translated-cache answer accuracy had not been measured; see
the subsequent evaluation section below for the later generation results. Training provenance records file hashes as
captured during the run; verification provenance records the subsequent CPU
verification version, including explicit float64 arithmetic for loaded weights.

## Focused 200-prefix PoC

See [poc_200/README.md](poc_200/README.md) for the cross-model comparison, with
all ten raw response pairs, expected values, character differences, and cache
traces for only the 200-prefix translator.

## Subsequent follow-up evaluation

The training stage itself runs no follow-ups. The separate
[`evaluate.py`](evaluate.py) runner now applies all three saved translators to
the original ten-case experiment. The best checkpoint (200 prefixes) scores
**3/10**, compared with **0/10** direct reuse and **10/10** full-text and
same-target-cache controls. See [`EVALUATION.md`](EVALUATION.md) for every
condition, protocol, reproduction commands, examples, and limitations. These
results do not alter the training artifacts or original failure baseline.

## Live source-cache capture in the terminal demo

`demo.py export` now uses `generate_and_export_cache()` in
`poc/qwen_cross_model/cache.py`. It creates one source cache, fills it while
processing the source prompt and generating the actual reply, completes only
any pending final reply/turn-closing tokens, then serializes that same cache.
It does not re-prefill the recorded conversation to export it. If the completed
chat template would change already processed tokens, export stops rather than
silently replaying the prefix. Bundle/report metadata identifies this path as
`cache_origin: live_generation` and records the boundary-completion tokens.

From the repository root, use a new session directory for each source run:

```sh
SESSION="poc/qwen_general_to_coder/.local/live-cache-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python poc/qwen_general_to_coder/translator/demo.py export \
  --session "$SESSION" --case two-facts-1 --show-tensors
.venv/bin/python poc/qwen_general_to_coder/translator/demo.py import \
  --session "$SESSION" --checkpoint-prefixes 200 --show-tensors
```

The target is a separate process. It receives the restored/translated cache
through MLX's cache argument and only the follow-up tokens in forward calls.
Responses are printed unchanged. `--prompt` remains available for custom source
messages and follow-up questions. Existing local model/checkpoint defaults are
unchanged.

Target demo answers can use the remaining model context window (32,768 tokens
minus the cached prefix and new question), stopping earlier at the model's
end-of-sequence token. This replaces the demo's former 64-token answer cap;
evaluation runners retain their original limits. Saved target reports include
the output budget and finish reason, and the demo warns if the limit is reached.

The legacy `export_cache()` remains for recomputing caches from archived
transcripts and reproducing historical experiments. The saved ten-case results
used that older recomputation path and have not been replaced by new scores.

## What is included in Git

Code, pinned dependencies, READMEs, CPU tests, the complete aggregate evaluation
report, compact training/verification reports, recorded provenance and the
focused 200-prefix result snapshot are included. The aggregate evaluation report
retains all ten cases, every condition's raw response, scores and forward traces.
The per-case `trial.json` files duplicate that report and remain local.

The following generated files are excluded: model weights, exported `.ctxb`
caches, translator/moment `.npz` files, training/validation `.jsonl` corpora, and
duplicate per-case evaluation reports. Existing files remain on the local disk.
Regenerate the corpus alone, with no MLX installation or model download:

```sh
python3 -m poc.qwen_general_to_coder.translator.data \
  --out-dir /tmp/unai-regenerated-prefixes
```

Defaults reproduce the recorded 1,000 training and 100 validation prefixes at
seed `20261206`; printed corpus hashes can be compared with `report.json`.
Rerun training in a new directory to recreate translator weights and moments,
then evaluation in a new directory to recreate caches and per-case reports.
Pass that new training directory to the evaluator via `--training-dir`.
The generator's CLI was added after the recorded training run; its prefix
construction is unchanged. Historical provenance files retain hashes from the
original run rather than claiming that later source revisions were used then.

The complete evaluation report is committed losslessly as `report.json.gz`
(compressed rather than about 1 MB of repeated trace JSON). The
focused `poc_200/results.json` remains directly readable. To view full evidence:

```sh
gzip -dc poc/qwen_general_to_coder/results/translator-evaluation-v1/report.json.gz \
  > /tmp/unai-evaluation-report.json
```

The evaluator still writes ordinary `report.json` when rerun. Recorded report
SHA-256 values refer to its original **uncompressed bytes**.
