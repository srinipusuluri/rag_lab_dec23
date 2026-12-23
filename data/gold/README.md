# Gold sets

## gold_v1.jsonl (primary)
36 questions (dev=12, test=24). Types: factoid 10, numeric 8, multihop 5, lexical 4, unanswerable 5, followup 4.
sha256 = `4324ab30d561e9d2bb60f0e5d186e7d2479f8eca860a5c74fdb214aea71209c4` (recorded in every run manifest).

**Provenance, stated plainly:** the file was written after the first retrieval implementation existed, by the same authors as the system, and has not been independently annotated. The hash fixes the exact file used for the reported runs; it does **not** prove the set pre-dates system tuning. Supporting spans are verbatim from `data/canonical/handbook.json` (checked by `tests/test_core.py`).

`question` is what a user types; `standalone` is the hand-written de-contextualised form used in retrieval sweeps (oracle coreference). Raw follow-ups are evaluated through the memory graph by `python -m app.evals.cli memory`.

Chunk relevance: all numeric tokens of a span present and >= 60% of its content tokens present.

## gold_sample_v2.jsonl
24 additional questions (paraphrases, compositional, 5 unanswerable) used for robustness (E7). Same schema.

## conversations_sample_v1.jsonl
6 scripted multi-turn conversations with an expected antecedent, used by the memory evaluation.
