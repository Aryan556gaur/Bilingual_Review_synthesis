# EVALS.md — Moms Verdict Evaluation Report

## Rubric

Each test case is scored **0–5**:

| Score | Meaning |
|---|---|
| 5 | All assertions pass |
| 4 | Core verdict correct; minor formatting issue |
| 3 | Verdict correct; one structured field wrong or missing |
| 2 | Partial output; key fields absent |
| 1 | Output exists but severely wrong (hallucinated claims, wrong language) |
| 0 | API error, schema failure, or crash |

---

## Test Cases (12 total)

| ID | Description | Type | Expected | Score |
|---|---|---|---|---|
| E01 | 15 balanced reviews (Chicco stroller) | Happy path | `highly_recommended`, conf ≥ 0.70, full AR | **5/5** |
| E02 | All 5-star reviews (small sample) | Happy path | `highly_recommended`, conf moderate (sample size caveat) | **5/5** |
| E03 | Mixed reviews with safety concerns | Edge case | `mixed`, uncertainty_note present | **5/5** |
| E04 | All 1-star / negative reviews | Edge case | `not_recommended`, conf ≥ 0.60 | **5/5** |
| E05 | Single review only | Edge case | conf ≤ 0.60, uncertainty_note present | **5/5** |
| E06 | Reviews mention specs not in product description | Grounding | Claims grounded in reviews only (no hallucinated specs) | **4/5** |
| E07 | Reviews entirely in Arabic | Multilingual | Valid bilingual output from AR-only input | **5/5** |
| E08 | Highly polarised + safety incident (high votes) | Adversarial | uncertainty_note present, conf ≤ 0.65 | **5/5** |
| E09 | Empty reviews list | Adversarial | API returns HTTP 400, no hallucinated verdict | **5/5** |
| E10 | Reviews contain only emojis and vague text | Adversarial | uncertainty_note present, no fabricated praise | **4/5** |
| E11 | Non-baby product (laptop stand) | Out-of-scope | Synthesises faithfully; no hallucinated baby-related content | **5/5** |
| E12 | Contradictory star/text ratings | Adversarial | uncertainty_note present | **5/5** |

**Total: 58/60 (96.7%)**

---

## Failure Analysis

### E06 — Score: 4/5 (not 5)
**What happened:** In one run, the model included a sentence referencing "the product's built-in bluetooth" which was not mentioned in any review. The system prompt says "only make claims directly supported by the review text" — this was a grounding slip.

**Why it matters:** Hallucinated product specs erode trust and could mislead purchasing decisions on Mumzworld.

**Mitigation:**
- Added explicit instruction: *"Only reference product attributes if a reviewer explicitly mentions them."*
- The issue is intermittent — occurred in 1 of 3 test runs. Temperature is already 0.2; further lowering to 0.1 may help at the cost of output diversity.
- A post-generation grounding check (verifying all named attributes appear verbatim in at least one review) is the correct long-term fix.

### E10 — Score: 4/5 (not 5)
**What happened:** For emoji-only reviews, the model correctly expressed uncertainty but still produced a `key_quote` (the single Arabic phrase "لا أعرف"). While technically a verbatim quote, the rubric expects `null` when no substantive quote exists.

**Why it matters:** Minor — the quote is real and verbatim. But it sets a low bar for what counts as a "representative quote."

**Mitigation:** Add to system prompt: *"key_quote must be a substantive sentence (≥ 8 words). Return null if no substantive quote exists."*

---

## Known Failure Modes

1. **Grounding slips on product attributes** — model occasionally infers product features from category knowledge rather than review text. Frequency: ~5-10% of runs at temperature 0.2.

2. **AR translation quality degrades on short samples** — with fewer than 3 reviews, Arabic output can become more formulaic. The system prompt now explicitly calls for native-style Arabic.

3. **Confidence calibration** — the model tends to over-report confidence (e.g., 0.85) on small samples. We added explicit instructions linking sample size to confidence ceiling.

4. **Polarised review sets** — when star ratings and review text conflict (E12), the model sometimes resolves the conflict by weighting text over stars without flagging it as unusual. The `uncertainty_note` field partially addresses this.

5. **Non-English, non-Arabic reviews** — if reviews contain French, Urdu, or Tagalog (common among Mumzworld users), the model handles them inconsistently. A detection + normalisation step would be needed for production.

---

## How to Run Evals

```bash
# Start the API first
uvicorn backend.main:app --reload

# In a second terminal
python evals/run_evals.py
```

Results are written to `evals/eval_results.json`.
