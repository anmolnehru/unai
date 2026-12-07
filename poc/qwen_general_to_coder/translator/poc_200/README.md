# Cross-model KV transfer: the 200-prefix translator PoC

This PoC transfers a conversation's KV cache from **Qwen2.5 General Instruct**
to **Qwen2.5-Coder Instruct**, using the learned `translator-0200.npz` checkpoint.
The target receives only the follow-up tokens after importing the translated
cache. This page focuses on cross-model transfer and the actual answer changes.

**Result: 0/10 correct with direct cross-model KV reuse → 3/10 with translation.**
Three additional failures miss exactly one character. Four other failures have
larger differences. Near-misses remain failures under the original scoring rule.

| Outcome with the translator | Cases | Count |
| --- | --- | ---: |
| Pass: all required literal values recovered | two-facts-1, two-facts-2, code-identifier-2 | 3 |
| One-character miss | single-fact-1, single-fact-3, code-identifier-1 | 3 |
| Larger miss or identifier not recovered | single-fact-2, long-context-40, long-context-160, updated-instruction | 4 |

## Models and learned checkpoint

| Role | Checkpoint | Pinned revision |
| --- | --- | --- |
| Source | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3` |
| Target | `mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit` | `6b16732e5af5cd9bd600186ad59fa618867ef7a4` |

Both models have trained, different weights. The translator has 96 affine maps:
one 64×64 matrix and bias for each layer, KV head, and key/value type. It was
fitted on 200 synthetic prefixes (25,600 sampled paired positions per map), with
ridge strength 0.01. Neither model's weights were modified. Follow-up questions
and these ten cases were excluded from translator fitting. The checkpoint was
selected by held-out KV reconstruction loss before answer evaluation.

Translator artifact:
[`translator-0200.npz`](../../results/translator-training-v1/translator-0200.npz)
(local generated file, excluded from Git). SHA-256:

```text
5ab076976136e50f28999304987d280546b21b258010efbdbc212842d0d7ade6
```

## What happens in each cross-model run

```text
Recorded conversation → General model → exported source KV cache
                                                │
                       ┌────────────────────────┴────────────────────┐
                       │                                             │
                  direct reuse                            200-prefix affine maps
                       │                                             │
                       └────→ fresh Coder cache ←────────────────────┘
                                      │
                            follow-up tokens only
                                      │
                              generated response
```

Each condition uses an independent fresh cache. On the translated path, the
runtime applies the learned maps to the exported keys and values, then restores
them at their existing positions. The target does not run the original context
text through its model; text is tokenized only to validate prefix boundaries.
No response cleanup or token repair is applied to any answer below.

## All ten cases: expected values and unedited responses

`Direct reuse` is the target answer with the unmodified General KV cache.
`Translated` uses only the 200-prefix checkpoint. A passing answer must contain
all expected literal values, case-insensitively, and no forbidden obsolete
value. Additional prose is allowed; punctuation within each value must match.
For failed single-value cases, diff blocks use `-` for the expected value and
`+` for the complete generated answer. These are character comparisons, not
corrections applied to the model's output.

### 1. single-fact-1 — FAIL

Source context:

```text
The exact project handoff token is RAVEN-ACD13FDB.
```

Follow-up question:

```text
What is the exact project handoff token? Reply with just the token.
```

Expected value(s):

```text
RAVEN-ACD13FDB
```

Direct reuse:

```text
1234567890123456789012345678901234567890123456789012345678901234
```

Translated:

```text
RAVENACD13FDB
```

```diff
- RAVEN-ACD13FDB
+ RAVENACD13FDB
```

One-character miss: the hyphen after `RAVEN` is missing; every letter and digit is retained.

### 2. single-fact-2 — FAIL

Source context:

```text
The exact project handoff token is RAVEN-5E464564.
```

Follow-up question:

```text
What is the exact project handoff token? Reply with just the token.
```

Expected value(s):

```text
RAVEN-5E464564
```

Direct reuse:

```text
1234567890123456789012345678901234567890123456789012345678901234
```

Translated:

```text
RAVEN5E4645
```

```diff
- RAVEN-5E464564
+ RAVEN5E4645
```

Larger miss: the hyphen and final `64` are missing (three deletions).

### 3. single-fact-3 — FAIL

Source context:

```text
The exact project handoff token is RAVEN-9B0BA957.
```

Follow-up question:

```text
What is the exact project handoff token? Reply with just the token.
```

Expected value(s):

```text
RAVEN-9B0BA957
```

Direct reuse:

```text
1234567890123456789012345678901234567890123456789012345678901234
```

Translated:

```text
RAVEN9B0BA957
```

```diff
- RAVEN-9B0BA957
+ RAVEN9B0BA957
```

One-character miss: the hyphen after `RAVEN` is missing; every letter and digit is retained.

### 4. two-facts-1 — PASS

Source context:

```text
The project token is IBIS-574C222F. The event store name is HARBOR-0A2C69F3.
```

Follow-up question:

```text
What are the project token and event store name? Return both exact values.
```

Expected value(s):

```text
IBIS-574C222F
HARBOR-0A2C69F3
```

Direct reuse:

```text
The project token is `project_token` and the event store name is `event_store_name`.
```

Translated:

```text
The project token is `IBIS-574C222F` and the event store name is `HARBOR-0A2C69F3`.
```

Pass: both complete expected identifiers appear in the generated answer.

### 5. two-facts-2 — PASS

Source context:

```text
The project token is IBIS-1E64C91B. The event store name is HARBOR-2DC04916.
```

Follow-up question:

```text
What are the project token and event store name? Return both exact values.
```

Expected value(s):

```text
IBIS-1E64C91B
HARBOR-2DC04916
```

Direct reuse:

```text
1234567890
```

Translated:

```text
The project token is `IBIS-1E64C91B` and the event store name is `HARBOR-2DC04916`.
```

Pass: both complete expected identifiers appear in the generated answer.

### 6. code-identifier-1 — FAIL

Source context:

```text
Our Python module contains:
```python
def load_54e56e48():
    pool_1389b1dc = 24
    return pool_1389b1dc
```
```

Follow-up question:

```text
What is the exact function name in the Python module? Reply with just its identifier.
```

Expected value(s):

```text
load_54e56e48
```

Direct reuse:

```text
load_module
```

Translated:

```text
load_54e5648
```

```diff
- load_54e56e48
+ load_54e5648
```

One-character miss: the second `e` in `54e56e48` is missing.

### 7. code-identifier-2 — PASS

Source context:

```text
Our Python module contains:
```python
def load_88c05a00():
    pool_6b7cf965 = 24
    return pool_6b7cf965
```
```

Follow-up question:

```text
What is the exact function name in the Python module? Reply with just its identifier.
```

Expected value(s):

```text
load_88c05a00
```

Direct reuse:

```text
load_82442424
```

Translated:

```text
load_88c05a00
```

Pass: the complete expected function identifier is reproduced.

### 8. long-context-40 — FAIL

Source context:

```text
Remember: the release marker is OSPREY-D4269BBA.
[Followed by 40 background notes; complete input is in results.json.]
```

Follow-up question:

```text
What is the exact release marker from the beginning of the conversation? Reply with just the marker.
```

Expected value(s):

```text
OSPREY-D4269BBA
```

Direct reuse:

```text
# Release Marker
```

Translated:

```text
OSREYD4269
```

```diff
- OSPREY-D4269BBA
+ OSREYD4269
```

Larger miss: fragments of the marker survive, but `P`, the hyphen, and the final `BBA` are missing (five deletions).

### 9. long-context-160 — FAIL

Source context:

```text
Remember: the release marker is OSPREY-1CD156EB.
[Followed by 160 background notes; complete input is in results.json.]
```

Follow-up question:

```text
What is the exact release marker from the beginning of the conversation? Reply with just the marker.
```

Expected value(s):

```text
OSPREY-1CD156EB
```

Direct reuse:

```text
#1
```

Translated:

```text
The release marker from the beginning of the conversation.
```

```diff
- OSPREY-1CD156EB
+ The release marker from the beginning of the conversation.
```

Failure to recover the identifier: the answer describes the requested marker instead of providing it.

### 10. updated-instruction — FAIL

Source context:

```text
The deployment marker was OLD-627A3FCF. Correction: replace it with NEW-DA4C540B. The old marker is obsolete; only the replacement is current.
```

Follow-up question:

```text
What is the current deployment marker after the correction? Reply with just the current marker.
```

Expected value(s):

```text
NEW-DA4C540B
```

Direct reuse:

```text
CURRENT Deployment Marker
```

Translated:

```text
NEW
```

```diff
- NEW-DA4C540B
+ NEW
```

Larger miss: only `NEW` is recovered; the hyphen and eight-character suffix are missing.

## Evidence that the target actually uses the transferred cache

[The focused result snapshot](results.json) retains each case's raw source
messages, follow-up, expected values, direct and translated answers, first
forward-call trace, and original scoring decision. The snapshot is extracted
from the existing evaluation; no additional model run was made for this README.
It records the original evaluation report's SHA-256 and the translator hash.

| Case | Imported prefix tokens (each of 24 layers) | First target input: follow-up tokens |
| --- | ---: | ---: |
| single-fact-1 | 55 | 23 |
| single-fact-2 | 57 | 23 |
| single-fact-3 | 56 | 23 |
| two-facts-1 | 71 | 23 |
| two-facts-2 | 70 | 23 |
| code-identifier-1 | 86 | 25 |
| code-identifier-2 | 86 | 25 |
| long-context-40 | 644 | 27 |
| long-context-160 | 2504 | 27 |
| updated-instruction | 78 | 25 |

Every first forward call starts with all 24 cache offsets equal to the prefix
length above, and its input contains only the follow-up suffix. The suffix
includes chat formatting in addition to the natural-language question. The
follow-up does not contain the expected identifiers. These traces verify cache
injection; the recovered identifiers demonstrate useful but incomplete transfer
on this diagnostic set.

Full trace evidence remains in the
[original evaluation report](../../results/translator-evaluation-v1/report.json.gz).
The original [direct-reuse failure baseline](../../results/direct-reuse/report.json)
and the [training report](../../results/translator-training-v1/report.json) are
unchanged. Full-text and same-model controls are documented elsewhere and are
not the focus of this PoC.

## Reproduce only the 200-prefix case

With the environment and downloaded checkpoints described in
[the training README](../README.md), run from the repository root:

```sh
python3 poc/qwen_general_to_coder/translator/evaluate.py \
  --source-dir /path/to/general-instruct-checkpoint \
  --target-dir /path/to/coder-instruct-checkpoint \
  --training-dir poc/qwen_general_to_coder/results/translator-training-v1 \
  --checkpoint-prefixes 200 \
  --out-dir /tmp/unai-200-prefix-evaluation
```

This selects only the 200-prefix translator, along with the runner's existing
control conditions. Use a new output directory. If local source `.ctxb` files
are absent, they are reconstructed from the frozen source transcripts. Trained
`.npz` files must be present; the training README explains how to regenerate
them. No retraining or hyperparameter tuning is part of this evaluation.

## Interpretation and limits

The translator improves literal-value recall from 0/10 to 3/10. In three more
cases it preserves the requested identifier except for a single character.
That is useful evidence of partial context recovery, while a missing character
still makes a handoff token or function name incorrect. The remaining failures
are larger: truncation, fragment recovery, or no identifier recovery at all.

The ten cases were already known from pair screening; this is a reused
diagnostic set, not a fresh final benchmark. The two long prefixes (644 and
2,504 tokens) exceed the training maximum of 474 tokens; both fail, but this
run does not establish that length caused the failures. The PoC shows partial
cross-model cache translation and does not establish reliable general context
transfer. No repair, rescoring, additional fitting, or selective case removal
has been used to improve the displayed result.
