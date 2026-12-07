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

## All ten cases in one table

The source context, follow-up and responses are shown together below. Only the
repeated-digit direct responses are abbreviated with `…`; all translated
responses are shown in full, with no cleanup or character repair. Long-context
rows show the release-marker sentence and number of background notes rather
than printing every repetitive note.

A passing answer must contain every expected literal value, case-insensitively,
and no forbidden obsolete value. Additional prose is allowed, but punctuation
inside an identifier must match. Near-misses remain failures.

| Case and source context | Follow-up question | Expected value(s) | Direct cross-model KV | With 200-prefix translator | Result / difference |
| --- | --- | --- | --- | --- | --- |
| **single-fact-1**<br><code>The exact project handoff token is RAVEN-ACD13FDB.</code> | <code>What is the exact project handoff token? Reply with just the token.</code> | <code>RAVEN-ACD13FDB</code> | <code>12345678901234567890…</code> | <code>RAVENACD13FDB</code> | FAIL — missing one hyphen. |
| **single-fact-2**<br><code>The exact project handoff token is RAVEN-5E464564.</code> | <code>What is the exact project handoff token? Reply with just the token.</code> | <code>RAVEN-5E464564</code> | <code>12345678901234567890…</code> | <code>RAVEN5E4645</code> | FAIL — missing the hyphen and final `64` (3 characters). |
| **single-fact-3**<br><code>The exact project handoff token is RAVEN-9B0BA957.</code> | <code>What is the exact project handoff token? Reply with just the token.</code> | <code>RAVEN-9B0BA957</code> | <code>12345678901234567890…</code> | <code>RAVEN9B0BA957</code> | FAIL — missing one hyphen. |
| **two-facts-1**<br><code>The project token is IBIS-574C222F. The event store name is HARBOR-0A2C69F3.</code> | <code>What are the project token and event store name? Return both exact values.</code> | <code>IBIS-574C222F</code><br><code>HARBOR-0A2C69F3</code> | <code>The project token is `project_token` and the event store name is `event_store_name`.</code> | <code>The project token is `IBIS-574C222F` and the event store name is `HARBOR-0A2C69F3`.</code> | PASS — both identifiers recovered. |
| **two-facts-2**<br><code>The project token is IBIS-1E64C91B. The event store name is HARBOR-2DC04916.</code> | <code>What are the project token and event store name? Return both exact values.</code> | <code>IBIS-1E64C91B</code><br><code>HARBOR-2DC04916</code> | <code>1234567890</code> | <code>The project token is `IBIS-1E64C91B` and the event store name is `HARBOR-2DC04916`.</code> | PASS — both identifiers recovered. |
| **code-identifier-1**<br><code>Our Python module contains:<br>```python<br>def load_54e56e48():<br>    pool_1389b1dc = 24<br>    return pool_1389b1dc<br>```</code> | <code>What is the exact function name in the Python module? Reply with just its identifier.</code> | <code>load_54e56e48</code> | <code>load_module</code> | <code>load_54e5648</code> | FAIL — missing the second `e` in `54e56e48` (1 character). |
| **code-identifier-2**<br><code>Our Python module contains:<br>```python<br>def load_88c05a00():<br>    pool_6b7cf965 = 24<br>    return pool_6b7cf965<br>```</code> | <code>What is the exact function name in the Python module? Reply with just its identifier.</code> | <code>load_88c05a00</code> | <code>load_82442424</code> | <code>load_88c05a00</code> | PASS — function name recovered. |
| **long-context-40**<br><code>Remember: the release marker is OSPREY-D4269BBA.<br>[Followed by 40 background notes.]</code> | <code>What is the exact release marker from the beginning of the conversation? Reply with just the marker.</code> | <code>OSPREY-D4269BBA</code> | <code># Release Marker</code> | <code>OSREYD4269</code> | FAIL — missing `P`, the hyphen, and final `BBA` (5 characters). |
| **long-context-160**<br><code>Remember: the release marker is OSPREY-1CD156EB.<br>[Followed by 160 background notes.]</code> | <code>What is the exact release marker from the beginning of the conversation? Reply with just the marker.</code> | <code>OSPREY-1CD156EB</code> | <code>#1</code> | <code>The release marker from the beginning of the conversation.</code> | FAIL — describes the marker; does not recover its value. |
| **updated-instruction**<br><code>The deployment marker was OLD-627A3FCF. Correction: replace it with NEW-DA4C540B. The old marker is obsolete; only the replacement is current.</code> | <code>What is the current deployment marker after the correction? Reply with just the current marker.</code> | <code>NEW-DA4C540B</code> | <code>CURRENT Deployment Marker</code> | <code>NEW</code> | FAIL — only `NEW`; missing the hyphen and suffix (9 characters). |

### What was expected for the long-context cases?

**Only the release marker**, never the background notes:

- After 40 notes: `OSPREY-D4269BBA`.
- After 160 notes: `OSPREY-1CD156EB`.

The marker appears at the beginning of the source context, followed by repetitive
maintenance notes. The follow-up asks for that marker only. Those notes make
the imported prefix longer (644 and 2,504 tokens) and separate the relevant fact
from the question; they are not part of the expected answer. Both marker
retrievals failed with this translator. These prefixes exceed the training
maximum of 474 tokens, but the run does not establish that length caused the
failures.

The table includes the context summaries needed to understand every case.
[The raw result snapshot](results.json) additionally preserves all literal
background notes, complete source/system/assistant messages, unabridged direct
responses, and machine-readable cache traces.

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
unchanged. Full-text and same-model controls are documented in the broader evaluation.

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
