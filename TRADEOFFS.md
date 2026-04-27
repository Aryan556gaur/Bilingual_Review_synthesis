# TRADEOFFS.md — Architecture and Design Decisions

## Why This Problem

I considered several options from the brief before landing on "Moms Verdict":

| Option | Why I rejected it |
|---|---|
| Voice memo → shopping list | Requires audio transcription pipeline; harder to eval within 5 hours |
| PDP content generator | Output quality is harder to objectively evaluate; more subjective |
| Return reason classifier | Lower complexity — essentially a single classification call |
| Gift finder | Hard to generate realistic, verifiable test data |
| **Moms Verdict (chosen)** | — |

**Why Moms Verdict:**
- It requires all the AI engineering the rubric asks for: structured output, schema validation, multilingual, grounding, and uncertainty handling
- The failure modes are concrete and evaluable (wrong sentiment, hallucinated claims, bad Arabic)
- It maps directly to a high-value Mumzworld use case: customers on a PDP don't read 200 reviews — they want the synthesis
- My PolicyPulse project gave me relevant experience with retrieval-augmented synthesis and grounding constraints
- The Arabic quality bar is meaningful and testable

---

## Model Choice

**Model used:** `meta-llama/llama-3.3-70b-instruct:free` via OpenRouter

**Why Llama 3.3 70B:**
- Free tier on OpenRouter — no paid key required, as the brief encourages
- Strong bilingual (EN + AR) capability at the 70B scale; smaller models produce noticeably worse Arabic
- JSON mode support (`response_format: {type: "json_object"}`) for reliable structured output
- Outperforms Mistral 7B and Gemma 9B on Arabic in my informal tests

**What I'd use in production:**
- Claude 3.5 Sonnet or GPT-4o for better Arabic fluency and more reliable grounding
- Or: fine-tune Qwen-7B on Mumzworld review data (Arabic + English) for lower latency and cost

**Temperature:** 0.2 (low for factual consistency; higher values increase hallucination rate on grounding-sensitive tasks)

---

## Architecture Decisions

### Why FastAPI over Flask
- Native async support — critical for non-blocking LLM calls
- Pydantic v2 integration out of the box — schema validation at the API boundary, not just in application logic
- Auto-generated OpenAPI docs at `/docs`

### Why LangChain was not used (despite my experience with it)
I initially scaffolded with LangChain's `StructuredOutputParser` but removed it. The added abstraction wasn't worth it for a single-call task. The system prompt already encodes all chain-of-thought guidance, and `response_format: json_object` handles the parsing. LangChain adds value in multi-step chains or RAG pipelines (as in PolicyPulse), not in single LLM calls with a fixed schema.

### Pydantic for output validation
Every LLM response is validated against `MomsVerdictEN` and `MomsVerdictAR` before being returned. Schema failures surface as explicit 502 errors with the raw LLM output attached — no silent partial results.

### Grounding via system prompt (not RAG)
The full review text is included in the user prompt. This is not RAG — it's context stuffing. For ≤ 200 reviews at typical length (~100 words each), this fits comfortably in a 70B model's 128k context. RAG would be necessary at 1000+ reviews or when querying a corpus of many products simultaneously.

### Confidence score
The `confidence` field is LLM-generated, not a statistical measure. The system prompt calibrates it against sample size and agreement:
- < 5 reviews → cap at 0.60
- Polarised reviews (mix of 1s and 5s) → reduce by 0.15–0.20
- 10+ reviews with clear directional agreement → allow up to 0.90

This is an approximation. A proper calibration would use logistic regression on a labelled dataset of review batches vs. "ground truth" verdicts. That's out of scope for 5 hours.

---

## What I Cut

| Cut | Reason | What would change my mind |
|---|---|---|
| RAG over large review corpora | Not needed for ≤200 reviews | If Mumzworld wants cross-product synthesis |
| Fine-tuning on Mumzworld review data | Data access issue; 5-hour scope | Would significantly improve Arabic fluency and brand voice |
| Streaming SSE responses | Added complexity for marginal UX gain in a demo | Production API should stream |
| Authentication / rate limiting | Out of scope | Any production deployment |
| Review deduplication before synthesis | Didn't want to over-engineer the pipeline | Worthwhile to prevent one prolific reviewer from dominating |
| Category-aware rubric (e.g. safety products evaluated differently) | Interesting but out of scope | Would require product taxonomy knowledge |

---

## Uncertainty Handling

The system is explicit about what it does not know:

1. **Null fields over fabrication:** Optional fields (`key_quote`, `uncertainty_note`) return `null` if unsupported — never invented
2. **Empty lists over placeholder strings:** `not_ideal_for` returns `[]` if reviews don't mention limitations — never `["not suitable for some users"]`
3. **Confidence as a signal:** Low-confidence verdicts (< 0.65) are a cue for the UI to show a disclaimer
4. **Explicit `uncertainty_note`:** Surfaces polarisation, small samples, or contradictory signals
5. **API-level validation:** Empty reviews → 400 before the LLM is ever called

---

## What I'd Build Next

1. **Review credibility scoring** — weight reviews by verified purchase status and helpful_vote count before synthesis (currently all reviews are treated equally)
2. **Cross-product comparison synthesis** — "Moms also compared X vs Y: here's what they said" linking two verdict outputs
3. **Freshness decay** — down-weight reviews older than 12 months for product categories with rapid iteration (tech, formula, skincare)
4. **Category-specific prompting** — different rubric for safety products (car seats, monitors) vs. toys vs. clothing
5. **Dialect-aware Arabic** — Gulf Arabic vs. Levantine vs. Egyptian; Mumzworld's primary user base is GCC, so Gulf Arabic idioms should be preferred
