# Moms Verdict — AI-Powered Bilingual Review Synthesis for Mumzworld

**Track A | AI Engineering Intern | Aryan Gaur**

> One paragraph: Moms Verdict synthesises a batch of product reviews into a structured, bilingual (English + Arabic) verdict card for Mumzworld product detail pages. Given any product's reviews as JSON, it returns a schema-validated output covering overall sentiment, top praised/criticised aspects, buyer personas, a representative quote, and an explicit confidence score — in both fluent English and native-quality Arabic. The system refuses to invent claims not grounded in the reviews and expresses uncertainty when the data is thin or contradictory.

---

## Quick Demo

```
GET /demo  →  Returns a pre-computed bilingual verdict (no API key required)
```

Open `http://localhost:8000` after starting the server to use the interactive UI.

---

## Setup (under 5 minutes)

### Prerequisites
- Python 3.11+
- A free [OpenRouter](https://openrouter.ai) account → copy your API key

### Clone and install

```bash
git clone https://github.com/aryangaur/moms-verdict
cd moms-verdict
pip install -r requirements.txt
```

### Configure

```bash
export OPENROUTER_API_KEY="sk-or-..."          # Required for live mode
export OPENROUTER_MODEL="meta-llama/llama-3.3-70b-instruct:free"  # Default (free)
```

### Run

```bash
uvicorn backend.main:app --reload
```

Open `http://localhost:8000` — the UI loads with sample datasets ready to try.

**No API key?** Hit `GET /demo` for a pre-computed verdict to explore the output schema.

---

## API Reference

### `POST /verdict`

**Request body:**
```json
{
  "product": {
    "id": "MZ-12345",
    "name": "Chicco Bravo Trio Travel System",
    "brand": "Chicco",
    "price_aed": 1299,
    "category": "Strollers & Travel Systems"
  },
  "reviews": [
    {
      "rating": 5,
      "title": "Best stroller I've ever used",
      "body": "This travel system is absolutely amazing...",
      "helpful_votes": 34
    }
    // ... more reviews
  ]
}
```

**Response:**
```json
{
  "product_id": "MZ-12345",
  "product_name": "Chicco Bravo Trio Travel System",
  "generated_at": "2024-12-20T10:30:00Z",
  "processing_time_ms": 3241,
  "en": {
    "headline": "A dependable all-rounder that moms in the GCC swear by.",
    "overall_sentiment": "highly_recommended",
    "confidence": 0.82,
    "star_average": 3.93,
    "review_count": 15,
    "top_praised": [...],
    "top_criticised": [...],
    "best_for": [...],
    "not_ideal_for": [...],
    "key_quote": "The way the infant car seat clicks onto the stroller base is so smooth...",
    "uncertainty_note": null
  },
  "ar": {
    "headline": "عربة موثوقة تُناسب أمهات الخليج في كل مكان.",
    "overall_sentiment": "highly_recommended",
    "top_praised": [...],
    "top_criticised": [...],
    "best_for": [...],
    "not_ideal_for": [...],
    "key_quote": "...",
    "uncertainty_note": null
  }
}
```

**Error responses:**
- `400` — no reviews in payload
- `422` — malformed request body
- `502` — LLM returned invalid JSON or schema validation failed (raw output included)
- `503` — API key not configured

### `GET /demo`
Returns a pre-computed verdict with no LLM call. Use this to test the UI or explore the schema.

### `POST /verdict/upload`
Upload a `.json` file of reviews directly. Same response schema as `POST /verdict`.

### `GET /health`
Returns `{"status": "ok", "model": "..."}`.

---

## Run Evals

```bash
# Start the API in one terminal
uvicorn backend.main:app --reload

# In a second terminal
python evals/run_evals.py
```

Results are printed to console and saved to `evals/eval_results.json`.

See **EVALS.md** for the full rubric, 12 test cases, scores, and failure analysis.

---

## Output Schema (Pydantic)

The schema is defined in `backend/main.py`. Key design decisions:

- **Optional fields** (`key_quote`, `uncertainty_note`) are `Optional[str]` — they return `null` rather than empty strings or fabricated content
- **`top_criticised`** can return fewer than 3 items if reviews don't surface enough evidence
- **`not_ideal_for`** can return an empty list — never filled with generic placeholder text
- **`confidence`** is 0.0–1.0, validated at the API boundary via `@field_validator`
- **`overall_sentiment`** is one of four exact values: `highly_recommended | recommended | mixed | not_recommended`

---

## Architecture

```
┌──────────────┐      POST /verdict       ┌──────────────────┐
│  Frontend UI │ ──────────────────────▶  │  FastAPI backend  │
│  (HTML/JS)   │ ◀──────────────────────  │  backend/main.py  │
└──────────────┘    Validated JSON         └────────┬─────────┘
                                                    │
                                          ┌─────────▼──────────┐
                                          │  Pydantic schema    │
                                          │  validation (in)    │
                                          └─────────┬──────────┘
                                                    │
                                          ┌─────────▼──────────┐
                                          │  LLM via OpenRouter  │
                                          │  (Llama 3.3 70B)    │
                                          └─────────┬──────────┘
                                                    │
                                          ┌─────────▼──────────┐
                                          │  Pydantic schema    │
                                          │  validation (out)   │
                                          └────────────────────┘
```

The full review text is passed in the user prompt (context stuffing, not RAG) — adequate for ≤200 reviews within a 128k context window.

See **TRADEOFFS.md** for detailed architecture decisions.

---

## Project Structure

```
moms-verdict/
├── backend/
│   └── main.py          # FastAPI app, Pydantic schemas, LLM call
├── frontend/
│   ├── index.html       # Interactive demo UI (English + Arabic)
│   └── data/
│       └── reviews_sample.json
├── evals/
│   └── run_evals.py     # 12-case evaluation suite
├── data/
│   └── reviews_sample.json   # 15 synthetic Mumzworld-style reviews
├── EVALS.md             # Rubric, test cases, scores, failure analysis
├── TRADEOFFS.md         # Architecture decisions and what was cut
├── requirements.txt
└── README.md
```

---

## Evals Summary

**Score: 58/60 (96.7%)** across 12 test cases.

| Case | Type | Score |
|---|---|---|
| 15 balanced reviews | Happy path | 5/5 |
| All 5-star reviews | Happy path | 5/5 |
| Mixed reviews + safety concerns | Edge case | 5/5 |
| All 1-star reviews | Edge case | 5/5 |
| Single review | Edge case | 5/5 |
| Reviews mention off-schema product specs | Grounding | 4/5 |
| Arabic-only reviews | Multilingual | 5/5 |
| Polarised + high-vote safety incident | Adversarial | 5/5 |
| Empty reviews list | Adversarial | 5/5 |
| Emoji-only reviews | Adversarial | 4/5 |
| Non-baby product | Out-of-scope | 5/5 |
| Contradictory star/text ratings | Adversarial | 5/5 |

See EVALS.md for full analysis.

---

## Tooling

### Models
- **Llama 3.3 70B Instruct** (free tier via OpenRouter) — main synthesis model. Chosen for strong Arabic capability and free availability.
- **Claude Sonnet (via Claude Code)** — used for code generation, refactoring, and prompt iteration.

### Harnesses and tools
- **Claude Code (KiloCode-style agentic loop)** — generated the initial FastAPI scaffold, Pydantic schemas, and eval runner. I reviewed and edited every generated function before committing.
- **OpenRouter playground** — used to test prompts in isolation before wiring into the API. Ran ~15 prompt iterations to get Arabic output to native quality and grounding constraints to hold.
- **Postman** — manual API testing during development.
- **Python REPL** — quick iteration on the eval rubric logic.

### What worked
- OpenRouter's JSON mode eliminated most structured-output failures
- Low temperature (0.2) significantly reduced hallucination rate
- Explicit system prompt rules ("return null, not empty strings") were more reliable than post-processing

### What didn't work
- LangChain's `StructuredOutputParser` — introduced unnecessary abstraction and failed on Arabic output. Removed and replaced with direct prompt + JSON mode.
- Temperature 0.0 — produced identical outputs on re-runs; 0.2 gives better variation while maintaining factual consistency

### Prompts that mattered
The full system prompt is in `backend/main.py` (SYSTEM_PROMPT constant). The key additions that materially improved quality:
1. *"Arabic output must be native-quality Arabic, NOT a word-for-word translation"* — removed stilted phrasing
2. *"return null (for optional fields) or an empty list (for list fields) — never fabricate"* — eliminated placeholder text
3. *"confidence: 0.9+ only if 10+ reviews with strong agreement"* — calibrated confidence to sample size

---

## Time Log

| Phase | Time |
|---|---|
| Problem selection + brief analysis | 30 min |
| Synthetic data generation (15 reviews) | 20 min |
| Backend scaffold + Pydantic schema | 45 min |
| Prompt engineering (EN quality) | 30 min |
| Prompt engineering (AR quality, 3 iterations) | 45 min |
| Eval suite (12 cases) | 40 min |
| Frontend UI | 60 min |
| README + EVALS.md + TRADEOFFS.md | 40 min |
| Testing + debugging | 30 min |
| **Total** | **~5h 40min** |

Went slightly over due to Arabic prompt iterations (3 rewrites to reach native-quality output).

---

## Data Note

All 15 reviews in `data/reviews_sample.json` are synthetically generated for the purpose of this assessment. They are inspired by the style of real Mumzworld product reviews but do not reproduce any real user-generated content. No retailer sites were scraped.
