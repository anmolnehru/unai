# Follow-up evaluation of the trained translators

This evaluates the original General → Coder failure experiment after fitting
three affine KV translators. The original baseline and training artifacts are
unchanged. Results are in `../results/translator-evaluation-v1/report.json.gz` (lossless gzip), with
full responses and forward traces inside that aggregate report. Per-case
`trial.json` files are local generated duplicates and are not committed.

## Result

| Target context condition | Correct cases / 10 |
| --- | ---: |
| Source KV, direct reuse | 0 |
| Source KV, translator trained on 50 prefixes | 1 |
| Source KV, translator trained on 200 prefixes | **3** |
| Source KV, translator trained on 1,000 prefixes | 1 |
| Full conversation text | 10 |
| Coder's own exported/restored KV | 10 |
| No conversation context | 0 |

The 200-prefix checkpoint was already the best by paired-KV validation MSE,
before this evaluation. All three checkpoints were evaluated as requested;
no fitting, ridge changes, prompt changes, or scoring changes were made using
these follow-up outcomes. The 200-prefix translator successfully recalled both
values in `two-facts-1` and `two-facts-2`, plus the function identifier in
`code-identifier-2`. The 50-prefix checkpoint succeeded on `code-identifier-2`;
the 1,000-prefix checkpoint succeeded on `single-fact-1`.

For example, for `two-facts-1`:

- Expected literals: `IBIS-574C222F` and `HARBOR-0A2C69F3`.
- Direct reuse: generic placeholders `project_token` and `event_store_name`.
- 200-prefix translator: `The project token is ... IBIS-574C222F ... and the
  event store name is ... HARBOR-0A2C69F3 ...` (full raw text is in the report).

There are partial reconstructions that still fail the unchanged scorer. For
`single-fact-1`, the 50- and 200-prefix checkpoints return `RAVENACD13FDB` rather
than `RAVEN-ACD13FDB`. In `code-identifier-1`, all translators return
`load_54e5648`, dropping characters from `load_54e56e48`. No punctuation cleanup,
character repair, or partial credit is applied.

**Conclusion:** these affine translators recover some useful context, but are
not reliable replacements for native target prefill. An approximately 82%
reduction in paired-KV validation MSE did not translate into comparable answer
accuracy. More training prefixes did not produce better recall in this run.

## Protocol

- Same pinned trained General Instruct and Coder Instruct weights as the
  baseline and translator training. Both remain unchanged.
- Reuse the baseline's exact recorded source conversations, source bundles,
  questions, greedy decoding, and 64-token answer limit.
- Verify original source bundle hashes and translator artifact hashes.
- Every direct or translated invocation reloads a fresh source cache from its
  exported bundle. Nothing is shared between conditions' mutable caches.
- A translated invocation multiplies the restored post-RoPE keys and values by
  the checkpoint's per-layer/per-head matrices, adds biases in float32, and
  casts back to the original float16 cache dtype.
- All 24 layers must retain their prefix length, layout, and offsets. Tensors
  must remain finite. The first target forward call receives only the new
  follow-up suffix; prior conversation text is tokenized for validation but is
  never forwarded through the target on the translated-cache answer path.
- Independent full-text, own-cache, and no-context target controls run after
  translated responses and cannot supply information to them.
- A case passes if every expected literal occurs in the answer, case
  insensitively, and no forbidden old value occurs. This is the original
  substring-based recall scoring, not whole-response equality or model judging.

All direct responses matched the original baseline. All Coder-own-cache
responses had identical generated token sequences to their full-text controls.
Each case records whether its prefix exceeds the training maximum of 474
tokens. The two long-context cases exceed this maximum and both fail under all
translators; the run does not establish whether length is the cause.

These ten cases were already known from model-pair screening. Although none
were used for training or selecting ridge strengths, this is a reused diagnostic
set, not an untouched final test. Fresh tests are required before claiming
generalization. No subsequent tuning or training has been performed here.

## Reproduce

Use the environment from `README.md` and a new output directory:

```sh
python3 poc/qwen_general_to_coder/translator/evaluate.py \
  --source-dir /path/to/general-instruct-checkpoint \
  --target-dir /path/to/coder-instruct-checkpoint \
  --training-dir poc/qwen_general_to_coder/results/translator-training-v1 \
  --out-dir /tmp/unai-translator-evaluation-rerun
```

`--source-dir` is needed only if the original local `.ctxb` files are missing;
then source caches are recomputed from the frozen transcripts into the new
output directory. Their source fingerprints and token boundaries are still
checked. Saved translator `.npz` files must be present and match the training
report hashes. The evaluator never updates these files.
