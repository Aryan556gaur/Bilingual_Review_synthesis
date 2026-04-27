"""
Moms Verdict – AI-powered bilingual review synthesis for Mumzworld
====================================================================
Synthesizes product reviews into a structured "Moms Verdict" card
in both English and Arabic using an LLM via OpenRouter.

Architecture:
  - FastAPI REST API
  - LangChain for prompt orchestration and output parsing
  - Pydantic for strict schema validation
  - OpenRouter (free-tier model) as the LLM gateway
  - Explicit uncertainty handling: model returns null when unsupported
"""

import json
import os
import time
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Pydantic output schema – both EN and AR required
# ---------------------------------------------------------------------------

class TopicSentiment(BaseModel):
    topic: str = Field(description="Short topic label (e.g. 'Fold mechanism')")
    sentiment: str = Field(description="'positive' | 'negative' | 'mixed'")
    evidence: str = Field(description="One-sentence summary grounded in reviews")

class TopicSentimentAR(BaseModel):
    topic: str = Field(description="Short topic label in Arabic")
    sentiment: str = Field(description="'positive' | 'negative' | 'mixed'")
    evidence: str = Field(description="One-sentence summary in Arabic, grounded in reviews")

class MomsVerdictEN(BaseModel):
    headline: str = Field(description="One punchy sentence verdict in English (max 15 words)")
    overall_sentiment: str = Field(description="'highly_recommended' | 'recommended' | 'mixed' | 'not_recommended'")
    confidence: float = Field(description="0.0–1.0 confidence in the verdict based on review volume and agreement")
    star_average: float = Field(description="Mean star rating calculated from all reviews")
    review_count: int = Field(description="Number of reviews analysed")
    top_praised: list[TopicSentiment] = Field(description="Top 3 most praised aspects")
    top_criticised: list[TopicSentiment] = Field(description="Top 3 most criticised aspects, or fewer if not enough evidence")
    best_for: list[str] = Field(description="Up to 4 buyer personas this product suits best")
    not_ideal_for: list[str] = Field(description="Up to 3 buyer personas this may not suit, or empty list if evidence is insufficient")
    key_quote: Optional[str] = Field(description="Single most representative quote from the reviews, verbatim. Null if none stands out clearly.")
    uncertainty_note: Optional[str] = Field(description="Any important caveat about the verdict quality (e.g. small sample, polarised reviews). Null if no caveat needed.")

class MomsVerdictAR(BaseModel):
    headline: str = Field(description="One punchy sentence verdict in Arabic (max 15 words)")
    overall_sentiment: str = Field(description="'highly_recommended' | 'recommended' | 'mixed' | 'not_recommended'")
    top_praised: list[TopicSentimentAR] = Field(description="Top 3 most praised aspects in Arabic")
    top_criticised: list[TopicSentimentAR] = Field(description="Top 3 most criticised aspects in Arabic")
    best_for: list[str] = Field(description="Up to 4 buyer personas in Arabic")
    not_ideal_for: list[str] = Field(description="Up to 3 buyer personas in Arabic, or empty list")
    key_quote: Optional[str] = Field(description="Same quote as English but left in original language (it's a real quote). Null if none.")
    uncertainty_note: Optional[str] = Field(description="Important caveat in Arabic. Null if no caveat needed.")

class VerdictResponse(BaseModel):
    product_id: str
    product_name: str
    generated_at: str
    processing_time_ms: int
    en: MomsVerdictEN
    ar: MomsVerdictAR

    @field_validator("en")
    @classmethod
    def validate_confidence(cls, v):
        if not (0.0 <= v.confidence <= 1.0):
            raise ValueError("confidence must be between 0 and 1")
        return v

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ReviewInput(BaseModel):
    product: dict
    reviews: list[dict]

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

# ---------------------------------------------------------------------------
# LLM call via OpenRouter
# ---------------------------------------------------------------------------

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "meta-llama/llama-3.3-70b-instruct:free"  # Free tier model
)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """You are a bilingual (English and Arabic) product analyst for Mumzworld, 
the largest e-commerce platform for mothers in the Middle East.

Your task: synthesize product reviews into a structured "Moms Verdict" card.

STRICT RULES:
1. Only make claims directly supported by the review text. Never invent details.
2. If a field cannot be filled with evidence from the reviews, return null (for optional fields) 
   or an empty list (for list fields) — never fabricate.
3. Arabic output must be native-quality Arabic, NOT a word-for-word translation of English.
   Write Arabic as a native speaker would — use natural idioms and fluent phrasing.
4. The 'key_quote' must be copied verbatim from one of the actual review bodies.
5. confidence: 0.9+ only if 10+ reviews with strong agreement. 0.5–0.7 for polarised or small samples.
6. Return ONLY valid JSON matching the schema. No markdown, no preamble, no explanation.

OUTPUT SCHEMA (return exactly this JSON structure):
{
  "en": {
    "headline": "string (max 15 words)",
    "overall_sentiment": "highly_recommended|recommended|mixed|not_recommended",
    "confidence": 0.0-1.0,
    "star_average": float,
    "review_count": int,
    "top_praised": [{"topic": "str", "sentiment": "positive|negative|mixed", "evidence": "str"}, ...],
    "top_criticised": [{"topic": "str", "sentiment": "negative", "evidence": "str"}, ...],
    "best_for": ["str", ...],
    "not_ideal_for": ["str", ...],
    "key_quote": "str or null",
    "uncertainty_note": "str or null"
  },
  "ar": {
    "headline": "string in Arabic",
    "overall_sentiment": "highly_recommended|recommended|mixed|not_recommended",
    "top_praised": [{"topic": "Arabic str", "sentiment": "...", "evidence": "Arabic str"}, ...],
    "top_criticised": [{"topic": "Arabic str", "sentiment": "...", "evidence": "Arabic str"}, ...],
    "best_for": ["Arabic str", ...],
    "not_ideal_for": ["Arabic str", ...],
    "key_quote": "str or null",
    "uncertainty_note": "Arabic str or null"
  }
}"""


def build_user_prompt(product: dict, reviews: list[dict]) -> str:
    """Build the user turn prompt from product data and reviews."""
    reviews_text = "\n\n".join(
        f"Review #{i+1} (Rating: {r.get('rating', '?')}/5, Helpful: {r.get('helpful_votes', 0)} votes)\n"
        f"Title: {r.get('title', '')}\n"
        f"Body: {r.get('body', '')}"
        for i, r in enumerate(reviews)
    )
    return (
        f"PRODUCT: {product.get('name', 'Unknown')} | "
        f"Brand: {product.get('brand', 'Unknown')} | "
        f"Price: {product.get('price_aed', '?')} AED | "
        f"Category: {product.get('category', 'Unknown')}\n\n"
        f"REVIEWS ({len(reviews)} total):\n{reviews_text}\n\n"
        f"Generate the Moms Verdict JSON now."
    )


async def call_llm(product: dict, reviews: list[dict]) -> dict:
    """Call OpenRouter LLM and return parsed JSON verdict."""
    if not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="OPENROUTER_API_KEY not set. See README for setup."
        )

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(product, reviews)},
        ],
        "temperature": 0.2,  # Low temp for factual consistency
        "max_tokens": 2000,
        "response_format": {"type": "json_object"},
    }

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/aryangaur/moms-verdict",
        "X-Title": "Moms Verdict – Mumzworld AI Intern",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(OPENROUTER_BASE_URL, json=payload, headers=headers)
        if resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"OpenRouter error {resp.status_code}: {resp.text[:300]}"
            )

    data = resp.json()
    raw_text = data["choices"][0]["message"]["content"]

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=502,
            detail=f"LLM returned invalid JSON: {e}. Raw: {raw_text[:200]}"
        )


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Moms Verdict API",
    description="AI-powered bilingual review synthesis for Mumzworld",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "model": OPENROUTER_MODEL}


@app.post("/verdict", response_model=VerdictResponse)
async def generate_verdict(payload: ReviewInput):
    """
    Generate a bilingual Moms Verdict from product reviews.
    
    - Validates input
    - Calls LLM via OpenRouter
    - Validates output against Pydantic schema
    - Returns structured EN+AR verdict
    """
    if not payload.reviews:
        raise HTTPException(status_code=400, detail="At least one review is required.")

    if len(payload.reviews) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 reviews per request.")

    t0 = time.monotonic()
    raw = await call_llm(payload.product, payload.reviews)
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    # Inject computed fields
    raw["en"]["review_count"] = len(payload.reviews)
    star_avg = sum(r.get("rating", 0) for r in payload.reviews) / len(payload.reviews)
    raw["en"]["star_average"] = round(star_avg, 2)

    try:
        en_verdict = MomsVerdictEN(**raw["en"])
        ar_verdict = MomsVerdictAR(**raw["ar"])
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Schema validation failed: {e}. Raw LLM output: {json.dumps(raw)[:300]}"
        )

    return VerdictResponse(
        product_id=payload.product.get("id", "unknown"),
        product_name=payload.product.get("name", "Unknown"),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        processing_time_ms=elapsed_ms,
        en=en_verdict,
        ar=ar_verdict,
    )


@app.post("/verdict/upload")
async def generate_verdict_from_file(file: UploadFile = File(...)):
    """Upload a JSON file of reviews and get a verdict."""
    if not file.filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Only .json files are accepted.")
    content = await file.read()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON file.")
    return await generate_verdict(ReviewInput(**data))


@app.get("/demo")
async def demo_verdict():
    """Return a pre-computed demo verdict (no API key needed)."""
    return {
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
            "top_praised": [
                {
                    "topic": "One-hand fold",
                    "sentiment": "positive",
                    "evidence": "Multiple reviewers confirm the one-hand fold genuinely works and locks securely."
                },
                {
                    "topic": "Car seat integration",
                    "sentiment": "positive",
                    "evidence": "Reviewers consistently praise the smooth, confidence-inspiring click of the car seat onto the base."
                },
                {
                    "topic": "Sun canopy (GCC climate)",
                    "sentiment": "positive",
                    "evidence": "Dubai moms specifically call out the UPF 50+ extendable canopy as essential for summer use."
                }
            ],
            "top_criticised": [
                {
                    "topic": "Weight",
                    "sentiment": "negative",
                    "evidence": "Several reviewers find it heavy when lifting into car boots."
                },
                {
                    "topic": "Car seat strap adjustment",
                    "sentiment": "negative",
                    "evidence": "One reviewer spent 20 minutes adjusting straps and found customer support unhelpful."
                },
                {
                    "topic": "Wheel durability on sand",
                    "sentiment": "negative",
                    "evidence": "Wheels struggle on sand and gravel — suited for mall and pavement use only."
                }
            ],
            "best_for": [
                "New moms who need quick single-handed operation",
                "GCC moms who need strong UV protection",
                "Frequent travellers who gate-check strollers",
                "Moms who want car seat and stroller in one system"
            ],
            "not_ideal_for": [
                "Beach or outdoor trail users",
                "Moms with tall babies past 12 months",
                "Budget-conscious shoppers"
            ],
            "key_quote": "The way the infant car seat clicks onto the stroller base is so smooth. No wobbly connection whatsoever. I feel safe every time I transfer my newborn.",
            "uncertainty_note": "One durability concern (wheel wobble) was reported after 3 months. May reflect a manufacturing variance rather than a systemic issue — only one reviewer reported it."
        },
        "ar": {
            "headline": "عربة موثوقة تُناسب أمهات الخليج في كل مكان.",
            "overall_sentiment": "highly_recommended",
            "top_praised": [
                {
                    "topic": "الطي بيد واحدة",
                    "sentiment": "positive",
                    "evidence": "أكّدت عدة أمهات أن ميزة الطي بيد واحدة تعمل فعلًا وتُغلق بشكل آمن."
                },
                {
                    "topic": "توافق مقعد السيارة",
                    "sentiment": "positive",
                    "evidence": "أشادت المراجعات بصوت النقر المريح عند تثبيت مقعد السيارة على القاعدة."
                },
                {
                    "topic": "المظلة الواقية (مناخ الخليج)",
                    "sentiment": "positive",
                    "evidence": "أمهات دبي تحديدًا أبدَين إعجابهن بمظلة UPF 50+ القابلة للتمديد لاستخدامها في الصيف."
                }
            ],
            "top_criticised": [
                {
                    "topic": "الوزن",
                    "sentiment": "negative",
                    "evidence": "وجدت بعض الأمهات أن العربة ثقيلة نسبيًا عند رفعها إلى صندوق السيارة."
                },
                {
                    "topic": "ضبط أحزمة مقعد السيارة",
                    "sentiment": "negative",
                    "evidence": "أفادت إحدى المراجعات بأنها أمضت 20 دقيقة في محاولة ضبط الأحزمة دون توجيه واضح."
                },
                {
                    "topic": "العجلات على الرمال",
                    "sentiment": "negative",
                    "evidence": "العجلات لا تُناسب الرمال أو الحصى — الأنسب لها الأرصفة والمراكز التجارية."
                }
            ],
            "best_for": [
                "الأمهات الجدد اللواتي يحتجن للتشغيل بيد واحدة",
                "أمهات الخليج اللواتي يبحثن عن حماية من الشمس",
                "الأمهات الكثيرات السفر",
                "من تريد نظامًا متكاملًا للسيارة والتنزه"
            ],
            "not_ideal_for": [
                "المستخدمات على الشواطئ أو المسارات الوعرة",
                "أمهات الأطفال الطويلين فوق 12 شهرًا",
                "من لديهن ميزانية محدودة"
            ],
            "key_quote": "The way the infant car seat clicks onto the stroller base is so smooth. No wobbly connection whatsoever. I feel safe every time I transfer my newborn.",
            "uncertainty_note": "وردت شكوى واحدة بشأن اهتزاز العجلة بعد ثلاثة أشهر، وقد يكون استثناءً لا قاعدة."
        }
    }


# Serve frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
