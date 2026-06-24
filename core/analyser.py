# ── Review analysis logic ───────────────────────────────────────
import json
import re
import time
from core.ollama import stream_chat

SYSTEM_PROMPT = """You are an expert restaurant review analyst.
You convert unstructured customer reviews into a clean structured business report.
Return valid JSON only. No markdown fences. No explanation outside JSON."""

JSON_SCHEMA = """{
  "overall_sentiment": "Positive / Neutral / Negative / Mixed",
  "estimated_rating_out_of_5": 4.2,
  "one_line_verdict": "short verdict",
  "summary": "short paragraph summary",
  "top_positives": ["point 1", "point 2", "point 3"],
  "top_negatives": ["point 1", "point 2", "point 3"],
  "customer_pain_points": ["point 1", "point 2", "point 3"],
  "business_suggestions": ["suggestion 1", "suggestion 2", "suggestion 3"],
  "best_for": ["family", "friends", "quick snack"],
  "keywords": ["food", "service", "ambience"]
}"""

PER_REVIEW_SCHEMA = """[
  {"review": "original review text", "sentiment": "Positive/Negative/Neutral", "reason": "one-line reason"}
]"""

REPLY_SCHEMA = """{
  "replies": [
    {"pain_point": "the pain point", "draft_reply": "professional owner reply"}
  ],
  "general_thank_you": "a warm general thank-you message for positive reviewers"
}"""

CATEGORY_SCHEMA = """{
  "food_quality":    {"score": 4.2, "comment": "one-line comment"},
  "service_speed":   {"score": 3.1, "comment": "one-line comment"},
  "ambience":        {"score": 4.0, "comment": "one-line comment"},
  "value_for_money": {"score": 3.5, "comment": "one-line comment"}
}"""

TREND_SCHEMA = """{
  "overall_trend": "Improving / Declining / Stable",
  "trend_summary": "short paragraph comparing the two periods",
  "improved_areas": ["area 1"],
  "declined_areas": ["area 1"],
  "stable_areas": ["area 1"],
  "period_a_rating": 3.8,
  "period_b_rating": 4.2,
  "recommendation": "one actionable recommendation for the owner"
}"""

STAR_DISTRIBUTION_SCHEMA = """{
  "star_1": 1,
  "star_2": 1,
  "star_3": 2,
  "star_4": 4,
  "star_5": 2,
  "reasoning": "one-line explanation of the distribution"
}"""

SOCIAL_MEDIA_SCHEMA = """{
  "instagram_caption": "engaging Instagram caption with emojis and 3-5 hashtags",
  "google_response":   "professional 2-3 sentence Google review response highlighting positives",
  "whatsapp_message":  "casual friendly WhatsApp promo message under 100 words"
}"""


# ── Confidence score (pure Python, no AI) ────────────────────────

def compute_confidence(review_count: int, reviews_text: str) -> str:
    """Returns High / Medium / Low based on review count and avg length."""
    lines = [r.strip() for r in reviews_text.splitlines() if r.strip()]
    avg_words = sum(len(r.split()) for r in lines) / max(len(lines), 1)
    if review_count >= 15 and avg_words >= 8:
        return "High"
    if review_count >= 6 and avg_words >= 5:
        return "Medium"
    return "Low"


# ── JSON helpers ──────────────────────────────────────────────────

def extract_json(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Found JSON block but could not parse it: {exc}\nRaw:\n{text[:400]}"
            ) from exc
    raise ValueError(
        "Model did not return valid JSON. "
        "Try lowering temperature to 0.1 or switching to qwen2.5:3b."
    )


def extract_json_array(text: str) -> list:
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[[\s\S]*\]", cleaned)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError as exc:
            raise ValueError(f"Found JSON array but could not parse: {exc}") from exc
    raise ValueError("Model did not return a valid JSON array.")


def validate_reviews(reviews_text: str, min_reviews: int, max_reviews: int) -> tuple:
    lines = [r.strip() for r in reviews_text.splitlines() if r.strip()]
    if len(lines) < min_reviews:
        return False, f"Please paste at least {min_reviews} reviews (found {len(lines)})."
    if len(lines) > max_reviews:
        return False, f"Maximum {max_reviews} reviews allowed (found {len(lines)}). Please trim."
    return True, ""


# ── Main analysis ─────────────────────────────────────────────────

def build_messages(reviews_text: str, output_language: str) -> list:
    user_prompt = f"""Analyse these restaurant reviews from Zomato / Swiggy / Google.

REVIEWS:
{reviews_text}

Return ONLY valid JSON in this exact format:
{JSON_SCHEMA}

Output language: {output_language}
Keep the response practical, concise and useful."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]


def analyse_reviews_streaming(
    reviews_text: str,
    output_language: str,
    model_name: str,
    temperature: float,
    restaurant_name: str = "",
) -> dict:
    messages  = build_messages(reviews_text, output_language)
    full_text = ""
    start     = time.time()
    for chunk in stream_chat(model_name, messages, temperature):
        full_text += chunk
    elapsed = round(time.time() - start, 1)
    result  = extract_json(full_text)
    result["_meta"] = {
        "restaurant_name": restaurant_name or "Unnamed Restaurant",
        "model":           model_name,
        "language":        output_language,
        "temperature":     temperature,
        "elapsed_seconds": elapsed,
        "review_count":    len([r for r in reviews_text.splitlines() if r.strip()]),
    }
    return result


# ── Per-review sentiment breakdown ────────────────────────────────

def build_per_review_messages(reviews_text: str, output_language: str) -> list:
    reviews  = [r.strip() for r in reviews_text.splitlines() if r.strip()]
    numbered = "\n".join(f"{i+1}. {r}" for i, r in enumerate(reviews))
    user_prompt = f"""For each review below, classify its sentiment and give a one-line reason.

REVIEWS:
{numbered}

Return ONLY a valid JSON array in this exact format:
{PER_REVIEW_SCHEMA}

Output language: {output_language}
sentiment must be exactly one of: Positive, Negative, Neutral"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]


def per_review_sentiment(
    reviews_text: str, output_language: str,
    model_name: str, temperature: float,
) -> list:
    messages  = build_per_review_messages(reviews_text, output_language)
    full_text = ""
    for chunk in stream_chat(model_name, messages, temperature):
        full_text += chunk
    return extract_json_array(full_text)


# ── Owner reply generator ─────────────────────────────────────────

def build_reply_messages(pain_points: list, positives: list, output_language: str) -> list:
    pain_str = "\n".join(f"- {p}" for p in pain_points)
    pos_str  = "\n".join(f"- {p}" for p in positives)
    user_prompt = f"""You are a professional restaurant owner responding to customer reviews.

CUSTOMER PAIN POINTS:
{pain_str}

TOP POSITIVES:
{pos_str}

Write a professional, warm reply for each pain point and a general thank-you.

Return ONLY valid JSON in this exact format:
{REPLY_SCHEMA}

Output language: {output_language}
Keep replies concise (2-3 sentences), empathetic and actionable."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]


def generate_review_replies(
    pain_points: list, positives: list,
    output_language: str, model_name: str, temperature: float,
) -> dict:
    messages  = build_reply_messages(pain_points, positives, output_language)
    full_text = ""
    for chunk in stream_chat(model_name, messages, temperature):
        full_text += chunk
    return extract_json(full_text)


# ── Category scoring ──────────────────────────────────────────────

def build_category_messages(reviews_text: str, output_language: str) -> list:
    user_prompt = f"""Score this restaurant across 4 categories based on the reviews below.

REVIEWS:
{reviews_text}

Return ONLY valid JSON in this exact format:
{CATEGORY_SCHEMA}

Each score is out of 5.0. Base scores strictly on what the reviews say.
Output language: {output_language}"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]


def score_categories(
    reviews_text: str, output_language: str,
    model_name: str, temperature: float,
) -> dict:
    messages  = build_category_messages(reviews_text, output_language)
    full_text = ""
    for chunk in stream_chat(model_name, messages, temperature):
        full_text += chunk
    return extract_json(full_text)


# ── Trend analysis ────────────────────────────────────────────────

def build_trend_messages(
    reviews_a: str, label_a: str,
    reviews_b: str, label_b: str,
    output_language: str,
) -> list:
    user_prompt = f"""Compare two sets of restaurant reviews from different time periods.

PERIOD A — {label_a}:
{reviews_a}

PERIOD B — {label_b}:
{reviews_b}

Return ONLY valid JSON in this exact format:
{TREND_SCHEMA}

Output language: {output_language}
Be specific about which areas changed and why."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]


def analyse_trend(
    reviews_a: str, label_a: str,
    reviews_b: str, label_b: str,
    output_language: str, model_name: str, temperature: float,
) -> dict:
    messages  = build_trend_messages(reviews_a, label_a, reviews_b, label_b, output_language)
    full_text = ""
    for chunk in stream_chat(model_name, messages, temperature):
        full_text += chunk
    return extract_json(full_text)


# ── Star rating distribution ──────────────────────────────────────

def build_star_distribution_messages(reviews_text: str, output_language: str) -> list:
    user_prompt = f"""Based on the reviews below, estimate how many reviews feel like each star rating (1-5).

REVIEWS:
{reviews_text}

Return ONLY valid JSON in this exact format:
{STAR_DISTRIBUTION_SCHEMA}

star_1 through star_5 are integer counts. They must add up to the total number of reviews.
Output language: {output_language}"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]


def get_star_distribution(
    reviews_text: str, output_language: str,
    model_name: str, temperature: float,
) -> dict:
    messages  = build_star_distribution_messages(reviews_text, output_language)
    full_text = ""
    for chunk in stream_chat(model_name, messages, temperature):
        full_text += chunk
    return extract_json(full_text)


# ── Social media post generator ───────────────────────────────────

def build_social_media_messages(
    restaurant_name: str, top_positives: list,
    keywords: list, rating: float, output_language: str,
) -> list:
    positives_str = "\n".join(f"- {p}" for p in top_positives)
    keywords_str  = ", ".join(keywords)
    user_prompt = f"""You are a social media marketing expert for restaurants.

RESTAURANT: {restaurant_name}
RATING: {rating}/5
TOP POSITIVES:
{positives_str}
KEYWORDS: {keywords_str}

Create engaging social media content to promote this restaurant.

Return ONLY valid JSON in this exact format:
{SOCIAL_MEDIA_SCHEMA}

Output language: {output_language}
Keep content authentic, warm, and based strictly on the positives above."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]


def generate_social_media_posts(
    restaurant_name: str, top_positives: list,
    keywords: list, rating: float,
    output_language: str, model_name: str, temperature: float,
) -> dict:
    messages  = build_social_media_messages(
        restaurant_name, top_positives, keywords, rating, output_language
    )
    full_text = ""
    for chunk in stream_chat(model_name, messages, temperature):
        full_text += chunk
    return extract_json(full_text)


# ── Chat / Ask AI ─────────────────────────────────────────────────

def build_chat_messages(
    reviews_text: str, analysis_result: dict,
    chat_history: list, user_question: str,
) -> list:
    clean_result = {k: v for k, v in analysis_result.items() if k != "_meta"}
    context = f"""You are a restaurant review analyst assistant.

The user has already analysed the following restaurant reviews:

REVIEWS:
{reviews_text}

ANALYSIS SUMMARY:
{json.dumps(clean_result, indent=2, ensure_ascii=False)}

Answer the user's question based strictly on the reviews and analysis above.
Be concise, direct and specific. Do not make up information not in the reviews."""
    messages = [{"role": "system", "content": context}]
    for turn in chat_history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_question})
    return messages
