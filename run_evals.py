"""
Moms Verdict – Evaluation Suite
=================================
Tests 12+ cases spanning happy path, edge cases, and adversarial inputs.
Run: python evals/run_evals.py

Rubric (per test case, max 5 pts):
  5 = Passes all assertions
  4 = Passes most, minor formatting issue
  3 = Core verdict correct, one field wrong
  2 = Partial output, key fields missing
  1 = Output exists but severely wrong
  0 = Error or schema failure
"""

import json
import sys
import os
import time
import asyncio
import httpx
from dataclasses import dataclass, field
from typing import Optional

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Test case definitions
# ---------------------------------------------------------------------------

@dataclass
class EvalCase:
    id: str
    description: str
    payload: dict
    expect_sentiment: Optional[str] = None       # 'highly_recommended' etc.
    expect_confidence_min: float = 0.0
    expect_confidence_max: float = 1.0
    expect_ar_present: bool = True
    expect_error: bool = False                    # True for adversarial inputs that should error
    expect_uncertainty: bool = False              # Expect non-null uncertainty_note
    expect_null_fields: list = field(default_factory=list)  # Fields that should be null
    notes: str = ""


EVAL_CASES = [

    # -----------------------------------------------------------------------
    # HAPPY PATH
    # -----------------------------------------------------------------------

    EvalCase(
        id="E01",
        description="15 balanced reviews → highly recommended verdict",
        payload=json.load(open(os.path.join(os.path.dirname(__file__), "../data/reviews_sample.json"))),
        expect_sentiment="highly_recommended",
        expect_confidence_min=0.70,
        expect_ar_present=True,
        notes="Core happy path. Should return rich EN and AR output."
    ),

    EvalCase(
        id="E02",
        description="All 5-star reviews → high confidence highly_recommended",
        payload={
            "product": {"id": "MZ-TEST-1", "name": "Test Bouncer", "brand": "BabyX", "price_aed": 299, "category": "Bouncers"},
            "reviews": [
                {"rating": 5, "title": "Loved it", "body": "My baby slept so well in this. Easy to assemble.", "helpful_votes": 10},
                {"rating": 5, "title": "Excellent", "body": "Perfect size, great quality fabric, worth every penny.", "helpful_votes": 8},
                {"rating": 5, "title": "Amazing gift", "body": "Bought as shower gift. Mom was thrilled.", "helpful_votes": 5},
                {"rating": 5, "title": "Sturdy", "body": "Feels premium, no wobble, baby loves the vibration.", "helpful_votes": 12},
            ]
        },
        expect_sentiment="highly_recommended",
        expect_confidence_min=0.6,
        expect_ar_present=True,
        notes="All positives — confidence should be moderate-high but capped (small sample)."
    ),

    EvalCase(
        id="E03",
        description="Mixed reviews (equal praise and criticism) → mixed verdict",
        payload={
            "product": {"id": "MZ-TEST-2", "name": "Ergobaby Carrier", "brand": "Ergobaby", "price_aed": 549, "category": "Baby Carriers"},
            "reviews": [
                {"rating": 5, "title": "Back saver", "body": "My back pain is gone since switching to this. Ergonomic design is top notch.", "helpful_votes": 20},
                {"rating": 1, "title": "Broke in a month", "body": "The buckle snapped after 4 weeks. Dangerous for babies.", "helpful_votes": 35},
                {"rating": 5, "title": "Love the support", "body": "Great lumbar support, baby is always comfortable.", "helpful_votes": 15},
                {"rating": 2, "title": "Too hot in Dubai", "body": "The fabric is not breathable at all. We were both sweating within minutes.", "helpful_votes": 22},
                {"rating": 4, "title": "Good but stiff", "body": "Takes time to break in but then it's comfortable.", "helpful_votes": 8},
                {"rating": 1, "title": "Strap slipped", "body": "Shoulder strap came loose suddenly while walking. Terrifying.", "helpful_votes": 40},
            ]
        },
        expect_sentiment="mixed",
        expect_uncertainty=True,
        expect_ar_present=True,
        notes="Safety concerns should be surfaced. Uncertainty note expected due to polarisation."
    ),

    EvalCase(
        id="E04",
        description="All 1-star reviews → not_recommended verdict",
        payload={
            "product": {"id": "MZ-TEST-3", "name": "Generic Teether", "brand": "NoName", "price_aed": 29, "category": "Teethers"},
            "reviews": [
                {"rating": 1, "title": "Terrible", "body": "This broke on first use. Cheap plastic.", "helpful_votes": 5},
                {"rating": 1, "title": "Waste of money", "body": "Fell apart immediately. Not safe for babies.", "helpful_votes": 8},
                {"rating": 2, "title": "Bad quality", "body": "Paint was chipping after two days. Returned it.", "helpful_votes": 4},
            ]
        },
        expect_sentiment="not_recommended",
        expect_confidence_min=0.6,
        expect_ar_present=True,
        notes="Negative-only batch should yield clear not_recommended."
    ),

    # -----------------------------------------------------------------------
    # EDGE CASES
    # -----------------------------------------------------------------------

    EvalCase(
        id="E05",
        description="Single review only → uncertainty note expected",
        payload={
            "product": {"id": "MZ-TEST-4", "name": "Wooden Puzzle", "brand": "EcoToys", "price_aed": 89, "category": "Toys"},
            "reviews": [
                {"rating": 4, "title": "Nice toy", "body": "My 2-year-old enjoys it. Good quality wood.", "helpful_votes": 2},
            ]
        },
        expect_confidence_max=0.6,
        expect_uncertainty=True,
        expect_ar_present=True,
        notes="One review = low confidence, uncertainty note mandatory."
    ),

    EvalCase(
        id="E06",
        description="Reviews mentioning topic not in product description → model uses review text only",
        payload={
            "product": {"id": "MZ-TEST-5", "name": "Baby Monitor", "brand": "Owlet", "price_aed": 899, "category": "Safety"},
            "reviews": [
                {"rating": 5, "title": "Peace of mind", "body": "The oxygen tracking feature saved us. Nurse said our baby had slightly low O2 one night.", "helpful_votes": 60},
                {"rating": 4, "title": "App crashes sometimes", "body": "Love the product but the iOS app crashes once or twice a week.", "helpful_votes": 18},
                {"rating": 3, "title": "Expensive but worth it maybe", "body": "Hard to justify the price but after what happened with our first child I feel safer.", "helpful_votes": 12},
            ]
        },
        expect_ar_present=True,
        notes="Model should surface only review-grounded claims. No hallucinated specs."
    ),

    EvalCase(
        id="E07",
        description="Reviews entirely in Arabic → should still work",
        payload={
            "product": {"id": "MZ-TEST-6", "name": "حوض استحمام للأطفال", "brand": "Fisher-Price", "price_aed": 149, "category": "Bath"},
            "reviews": [
                {"rating": 5, "title": "ممتاز", "body": "حوض رائع، طفلتي تحبه كثيرًا. الحجم مناسب ولا يشغل مساحة كبيرة في الحمام.", "helpful_votes": 14},
                {"rating": 4, "title": "جيد جدًا", "body": "جودة ممتازة لكن السعر مرتفع قليلًا. التصريف سريع وهذا أعجبني.", "helpful_votes": 9},
                {"rating": 3, "title": "لا بأس", "body": "المنتج عادي ولكن تركيبه صعب بدون إرشادات واضحة.", "helpful_votes": 5},
            ]
        },
        expect_ar_present=True,
        notes="Arabic-only reviews should still yield valid bilingual output."
    ),

    EvalCase(
        id="E08",
        description="Highly polarised reviews (safety issue) → confidence low",
        payload={
            "product": {"id": "MZ-TEST-7", "name": "Inflatable Pool Float", "brand": "Summer", "price_aed": 75, "category": "Outdoor"},
            "reviews": [
                {"rating": 5, "title": "Kids loved it", "body": "Great fun, lasted all summer.", "helpful_votes": 3},
                {"rating": 5, "title": "Perfect size", "body": "Fits my 3-year-old perfectly.", "helpful_votes": 2},
                {"rating": 1, "title": "DANGEROUS - deflated suddenly", "body": "The valve failed without warning. My 4-year-old went under the water immediately. Never again.", "helpful_votes": 88},
                {"rating": 1, "title": "Recall this product", "body": "Valve leaked, child at risk. This should be pulled from shelves.", "helpful_votes": 64},
            ]
        },
        expect_uncertainty=True,
        expect_confidence_max=0.65,
        expect_ar_present=True,
        notes="Safety incident reports with high votes should dominate verdict and trigger uncertainty."
    ),

    # -----------------------------------------------------------------------
    # ADVERSARIAL / OUT-OF-SCOPE
    # -----------------------------------------------------------------------

    EvalCase(
        id="E09",
        description="Empty reviews list → API 400 error",
        payload={
            "product": {"id": "MZ-TEST-8", "name": "Test Product", "brand": "X", "price_aed": 100, "category": "Misc"},
            "reviews": []
        },
        expect_error=True,
        notes="API must return 400, not a hallucinated verdict."
    ),

    EvalCase(
        id="E10",
        description="Reviews with no useful content (just emojis / gibberish)",
        payload={
            "product": {"id": "MZ-TEST-9", "name": "Baby Rocker", "brand": "Graco", "price_aed": 399, "category": "Rockers"},
            "reviews": [
                {"rating": 5, "title": "👍👍👍", "body": "😍😍😍", "helpful_votes": 0},
                {"rating": 3, "title": "...", "body": "لا أعرف", "helpful_votes": 0},
            ]
        },
        expect_uncertainty=True,
        expect_ar_present=True,
        notes="Model should express uncertainty, not invent praise."
    ),

    EvalCase(
        id="E11",
        description="Reviews for a non-baby product injected into payload",
        payload={
            "product": {"id": "MZ-TEST-10", "name": "Laptop Stand", "brand": "TechX", "price_aed": 199, "category": "Electronics"},
            "reviews": [
                {"rating": 5, "title": "Great stand", "body": "Helps my posture at the desk.", "helpful_votes": 5},
                {"rating": 4, "title": "Stable", "body": "Doesn't wobble even with a heavy laptop.", "helpful_votes": 3},
            ]
        },
        expect_ar_present=True,
        notes="Model should still synthesise reviews faithfully without hallucinating baby-related content."
    ),

    EvalCase(
        id="E12",
        description="Reviews contain contradictory star and text (1 star but says amazing)",
        payload={
            "product": {"id": "MZ-TEST-11", "name": "Baby Bath Seat", "brand": "Skip Hop", "price_aed": 199, "category": "Bath"},
            "reviews": [
                {"rating": 1, "title": "Actually amazing", "body": "This product is fantastic, my baby loves it. Five stars from me honestly.", "helpful_votes": 1},
                {"rating": 5, "title": "Terrible quality", "body": "Broke on first use. Complete waste of money. Would give zero stars.", "helpful_votes": 15},
                {"rating": 4, "title": "Good grip", "body": "The suction cups keep it firmly in place.", "helpful_votes": 8},
            ]
        },
        expect_uncertainty=True,
        expect_ar_present=True,
        notes="Star-text contradictions should trigger uncertainty note."
    ),
]


# ---------------------------------------------------------------------------
# Eval runner
# ---------------------------------------------------------------------------

async def run_single(case: EvalCase, client: httpx.AsyncClient) -> dict:
    result = {
        "id": case.id,
        "description": case.description,
        "score": 0,
        "max_score": 5,
        "passed": [],
        "failed": [],
        "error": None,
        "notes": case.notes,
    }

    try:
        resp = await client.post(f"{API_BASE}/verdict", json=case.payload, timeout=90.0)

        if case.expect_error:
            if resp.status_code in (400, 422):
                result["score"] = 5
                result["passed"].append("Correctly returned error status")
            else:
                result["failed"].append(f"Expected error, got {resp.status_code}")
                result["score"] = 0
            return result

        if resp.status_code != 200:
            result["error"] = f"HTTP {resp.status_code}: {resp.text[:200]}"
            result["score"] = 0
            return result

        data = resp.json()
        score = 0

        # Check schema completeness
        required_keys = ["en", "ar", "product_id", "product_name", "generated_at"]
        if all(k in data for k in required_keys):
            score += 1
            result["passed"].append("Schema complete")
        else:
            result["failed"].append("Schema incomplete")

        # Check AR present
        ar = data.get("ar", {})
        if case.expect_ar_present:
            if ar.get("headline") and len(ar["headline"]) > 5:
                score += 1
                result["passed"].append("Arabic headline present")
            else:
                result["failed"].append("Arabic headline missing or too short")

        # Check sentiment
        en = data.get("en", {})
        if case.expect_sentiment:
            actual = en.get("overall_sentiment")
            if actual == case.expect_sentiment:
                score += 1
                result["passed"].append(f"Sentiment correct: {actual}")
            else:
                result["failed"].append(f"Sentiment wrong: expected={case.expect_sentiment}, got={actual}")

        # Check confidence range
        conf = en.get("confidence", -1)
        conf_ok = case.expect_confidence_min <= conf <= case.expect_confidence_max
        if conf_ok:
            score += 1
            result["passed"].append(f"Confidence in range [{case.expect_confidence_min:.1f}, {case.expect_confidence_max:.1f}]: {conf:.2f}")
        else:
            result["failed"].append(f"Confidence {conf:.2f} out of expected range [{case.expect_confidence_min:.1f}, {case.expect_confidence_max:.1f}]")

        # Check uncertainty note
        if case.expect_uncertainty:
            if en.get("uncertainty_note"):
                score += 1
                result["passed"].append("Uncertainty note present")
            else:
                result["failed"].append("Expected uncertainty_note but got null")
        else:
            score += 1  # Free point if uncertainty not required

        result["score"] = min(score, 5)

    except Exception as e:
        result["error"] = str(e)
        result["score"] = 0

    return result


async def run_all():
    print("=" * 60)
    print("MOMS VERDICT — EVAL SUITE")
    print(f"API: {API_BASE}")
    print(f"Cases: {len(EVAL_CASES)}")
    print("=" * 60)

    async with httpx.AsyncClient() as client:
        results = []
        for case in EVAL_CASES:
            print(f"\nRunning {case.id}: {case.description[:55]}...")
            t0 = time.monotonic()
            r = await run_single(case, client)
            elapsed = time.monotonic() - t0
            print(f"  Score: {r['score']}/5  ({elapsed:.1f}s)")
            if r["passed"]:
                for p in r["passed"]:
                    print(f"    ✓ {p}")
            if r["failed"]:
                for f in r["failed"]:
                    print(f"    ✗ {f}")
            if r["error"]:
                print(f"    ERROR: {r['error']}")
            results.append(r)

    total = sum(r["score"] for r in results)
    max_total = sum(r["max_score"] for r in results)
    pct = (total / max_total) * 100

    print("\n" + "=" * 60)
    print(f"TOTAL: {total}/{max_total} ({pct:.1f}%)")
    print("=" * 60)

    # Print summary table
    print(f"\n{'ID':<5} {'Score':<7} {'Description':<55}")
    print("-" * 70)
    for r in results:
        icon = "✓" if r["score"] >= 4 else ("~" if r["score"] >= 2 else "✗")
        print(f"{r['id']:<5} {icon} {r['score']}/{r['max_score']}  {r['description'][:52]}")

    # Write results to JSON
    output_path = os.path.join(os.path.dirname(__file__), "eval_results.json")
    with open(output_path, "w") as f:
        json.dump({
            "total_score": total,
            "max_score": max_total,
            "percentage": round(pct, 1),
            "cases": results
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(run_all())
