# ── Export helpers ──────────────────────────────────────────────
import csv
import io
import json
from datetime import datetime


def to_json_bytes(result: dict) -> bytes:
    """Return pretty-printed JSON bytes, excluding internal _meta key."""
    export = {k: v for k, v in result.items() if k != "_meta"}
    return json.dumps(export, indent=2, ensure_ascii=False).encode("utf-8")


def to_csv_bytes(result: dict) -> bytes:
    """Flatten the analysis result into a CSV-friendly format."""
    meta = result.get("_meta", {})
    rows = []

    scalar_keys = ["overall_sentiment", "estimated_rating_out_of_5", "one_line_verdict", "summary"]
    for key in scalar_keys:
        rows.append({"field": key, "value": result.get(key, "")})

    list_keys = [
        "top_positives", "top_negatives", "customer_pain_points",
        "business_suggestions", "best_for", "keywords",
    ]
    for key in list_keys:
        for i, item in enumerate(result.get(key, []), 1):
            rows.append({"field": f"{key}_{i}", "value": item})

    if meta:
        for k, v in meta.items():
            rows.append({"field": f"meta_{k}", "value": v})

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["field", "value"])
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def to_text_report(result: dict) -> str:
    """Generate a human-readable plain text report."""
    meta = result.get("_meta", {})
    restaurant = meta.get("restaurant_name", "Restaurant")
    lines = [
        f"REVIEW ANALYSIS REPORT",
        f"Restaurant : {restaurant}",
        f"Model      : {meta.get('model', '-')}",
        f"Language   : {meta.get('language', '-')}",
        f"Reviews    : {meta.get('review_count', '-')}",
        f"Time taken : {meta.get('elapsed_seconds', '-')}s",
        "",
        "─" * 50,
        f"OVERALL SENTIMENT : {result.get('overall_sentiment', 'N/A')}",
        f"ESTIMATED RATING  : {result.get('estimated_rating_out_of_5', 'N/A')} / 5",
        f"VERDICT           : {result.get('one_line_verdict', 'N/A')}",
        "",
        "SUMMARY",
        result.get("summary", ""),
        "",
    ]
    for section, label in [
        ("top_positives", "TOP POSITIVES"),
        ("top_negatives", "TOP NEGATIVES"),
        ("customer_pain_points", "CUSTOMER PAIN POINTS"),
        ("business_suggestions", "BUSINESS SUGGESTIONS"),
        ("best_for", "BEST FOR"),
        ("keywords", "KEYWORDS"),
    ]:
        lines.append(label)
        for item in result.get(section, []):
            lines.append(f"  • {item}")
        lines.append("")
    return "\n".join(lines)


# ── Feature 4: HTML export ───────────────────────────────────────

def _pills_html(items: list[str], css_class: str, prefix: str = "") -> str:
    return "".join(
        f'<span class="pill {css_class}">{prefix}{item}</span>' for item in items
    )


def to_html_report(result: dict) -> bytes:
    """
    Generate a self-contained, styled HTML report that can be
    opened in any browser or emailed directly.
    """
    meta        = result.get("_meta", {})
    restaurant  = meta.get("restaurant_name", "Restaurant")
    model_used  = meta.get("model", "-")
    language    = meta.get("language", "-")
    review_ct   = meta.get("review_count", "-")
    elapsed     = meta.get("elapsed_seconds", "-")
    generated   = datetime.now().strftime("%d %b %Y, %I:%M %p")

    sentiment   = result.get("overall_sentiment", "N/A")
    rating      = result.get("estimated_rating_out_of_5", "N/A")
    verdict     = result.get("one_line_verdict", "N/A")
    summary     = result.get("summary", "")

    sentiment_color = {
        "Positive": "#86efac", "Negative": "#fca5a5",
        "Mixed": "#fde68a",    "Neutral":  "#a5b4fc",
    }.get(sentiment, "#ffffff")

    # build filled stars
    try:
        stars_filled = int(round(float(rating)))
    except (ValueError, TypeError):
        stars_filled = 0
    stars_html = "★" * stars_filled + "☆" * (5 - stars_filled)

    positives_html    = _pills_html(result.get("top_positives", []),        "tag-good", "✓ ")
    negatives_html    = _pills_html(result.get("top_negatives", []),        "tag-bad",  "✗ ")
    pain_html         = _pills_html(result.get("customer_pain_points", []), "tag-warn", "⚠ ")
    suggestions_html  = _pills_html(result.get("business_suggestions", []), "tag-info", "→ ")
    bestfor_html      = _pills_html(result.get("best_for", []),             "tag-neutral")
    keywords_html     = _pills_html(result.get("keywords", []),             "tag-neutral")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Review Report — {restaurant}</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #1a1a1a; color: #ececec; padding: 32px 16px; line-height: 1.6;
  }}
  .container {{ max-width: 860px; margin: 0 auto; }}
  header {{
    text-align: center; padding: 28px 16px 20px;
    border-bottom: 1px solid #3f3f46; margin-bottom: 28px;
  }}
  header h1 {{ font-size: 28px; font-weight: 800; color: #fff; }}
  header .sub {{ color: #9ca3af; font-size: 14px; margin-top: 6px; }}
  .badge {{
    display: inline-block; background: #2f2f2f; color: #fbbf24;
    padding: 5px 14px; border-radius: 999px; font-size: 12px;
    border: 1px solid #3f3f46; margin-bottom: 12px;
  }}
  .metrics {{ display: grid; grid-template-columns: repeat(3,1fr); gap: 14px; margin-bottom: 20px; }}
  .metric-box {{
    background: #2f2f2f; border: 1px solid #3f3f46;
    border-radius: 16px; padding: 16px; text-align: center;
  }}
  .metric-label {{ color: #9ca3af; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }}
  .metric-value {{ font-size: 20px; font-weight: 800; margin-top: 6px; color: #fff; }}
  .stars {{ color: #fbbf24; font-size: 22px; letter-spacing: 2px; }}
  .card {{
    background: #2f2f2f; border: 1px solid #3f3f46;
    border-radius: 16px; padding: 18px; margin-bottom: 16px;
  }}
  .card-title {{ font-size: 16px; font-weight: 700; color: #fff; margin-bottom: 12px; }}
  .card p {{ color: #d1d5db; font-size: 14px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .pill {{
    display: inline-block; padding: 5px 11px; border-radius: 999px;
    font-size: 13px; margin: 3px 3px 0 0;
  }}
  .tag-good    {{ background: rgba(34,197,94,.15);  border:1px solid rgba(34,197,94,.4);  color:#86efac; }}
  .tag-bad     {{ background: rgba(239,68,68,.15);  border:1px solid rgba(239,68,68,.4);  color:#fca5a5; }}
  .tag-warn    {{ background: rgba(251,191,36,.15); border:1px solid rgba(251,191,36,.4); color:#fde68a; }}
  .tag-info    {{ background: rgba(99,102,241,.15); border:1px solid rgba(99,102,241,.4); color:#a5b4fc; }}
  .tag-neutral {{ background: #3f3f46; color: #ececec; }}
  footer {{
    text-align: center; margin-top: 36px;
    color: #6b7280; font-size: 12px; border-top: 1px solid #3f3f46; padding-top: 16px;
  }}
  @media(max-width:600px) {{
    .metrics {{ grid-template-columns: 1fr; }}
    .grid-2  {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="badge">🍽️ AI Review Report · Powered by Ollama · {model_used}</div>
    <h1>{restaurant}</h1>
    <div class="sub">
      Language: {language} &nbsp;·&nbsp; Reviews analysed: {review_ct}
      &nbsp;·&nbsp; Generated: {generated}
    </div>
  </header>

  <div class="metrics">
    <div class="metric-box">
      <div class="metric-label">Overall Sentiment</div>
      <div class="metric-value" style="color:{sentiment_color}">{sentiment}</div>
    </div>
    <div class="metric-box">
      <div class="metric-label">Estimated Rating</div>
      <div class="metric-value">{rating} / 5</div>
      <div class="stars">{stars_html}</div>
    </div>
    <div class="metric-box">
      <div class="metric-label">Verdict</div>
      <div class="metric-value" style="font-size:14px;line-height:1.4">{verdict}</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">🧾 Summary</div>
    <p>{summary}</p>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="card-title">✅ Top Positives</div>
      {positives_html}
    </div>
    <div class="card">
      <div class="card-title">❌ Top Negatives</div>
      {negatives_html}
    </div>
  </div>

  <div class="card">
    <div class="card-title">😟 Customer Pain Points</div>
    {pain_html}
  </div>

  <div class="card">
    <div class="card-title">💡 Business Suggestions</div>
    {suggestions_html}
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="card-title">👥 Best For</div>
      {bestfor_html}
    </div>
    <div class="card">
      <div class="card-title">🔑 Keywords</div>
      {keywords_html}
    </div>
  </div>

  <footer>
    Generated in {elapsed}s &nbsp;·&nbsp;
    Zomato / Swiggy Review Analyser &nbsp;·&nbsp; AI School of India
  </footer>
</div>
</body>
</html>"""
    return html.encode("utf-8")
