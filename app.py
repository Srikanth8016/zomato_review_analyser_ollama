import csv as _csv
import io
import json
import time
from datetime import datetime
import requests
import streamlit as st
import pandas as pd

from config import MIN_REVIEWS, MAX_REVIEWS, OUTPUT_LANGUAGES, DEFAULT_MODEL
from core.ollama import check_ollama_running, get_available_models, stream_chat
from core.analyser import (
    build_messages, extract_json, validate_reviews,
    per_review_sentiment, generate_review_replies,
    score_categories, analyse_trend, build_chat_messages,
    get_star_distribution, generate_social_media_posts, compute_confidence,
)
from core.exports import to_json_bytes, to_csv_bytes, to_text_report, to_html_report
from core.utils import safe_float, load_history, save_history, review_quality_warnings

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Zomato / Swiggy Review Analyser",
    page_icon="🍽️",
    layout="centered",
)

# ── CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
.block-container { max-width: 960px; padding-top: 1.2rem; padding-bottom: 5rem; }
.hero { text-align: center; padding: 18px 10px; }
.hero-title { font-size: 34px; font-weight: 800; color: #ffffff; margin-bottom: 6px; }
.hero-subtitle { font-size: 15px; color: #b4b4b4; }
.ai-badge {
    display: inline-block; background: #2f2f2f; color: #fbbf24;
    padding: 6px 14px; border-radius: 999px; font-size: 13px;
    margin-bottom: 10px; border: 1px solid #3f3f46;
}
.result-card {
    background: #2f2f2f; border: 1px solid #3f3f46;
    border-radius: 18px; padding: 18px; margin: 10px 0;
}
.result-title { font-size: 18px; font-weight: 700; color: #ffffff; margin-bottom: 8px; }
.result-text  { color: #ececec; line-height: 1.75; }
.pill {
    display: inline-block; padding: 4px 10px; border-radius: 999px;
    font-size: 13px; margin: 3px 3px 0 0; background: #3f3f46; color: #ececec;
}
.tag-good    { background:rgba(34,197,94,.15);  border:1px solid rgba(34,197,94,.4);  color:#86efac; }
.tag-bad     { background:rgba(239,68,68,.15);  border:1px solid rgba(239,68,68,.4);  color:#fca5a5; }
.tag-warn    { background:rgba(251,191,36,.15); border:1px solid rgba(251,191,36,.4); color:#fde68a; }
.tag-info    { background:rgba(99,102,241,.15); border:1px solid rgba(99,102,241,.4); color:#a5b4fc; }
.tag-trend-up   { background:rgba(34,197,94,.15);  border:1px solid rgba(34,197,94,.4);  color:#86efac; }
.tag-trend-down { background:rgba(239,68,68,.15);  border:1px solid rgba(239,68,68,.4);  color:#fca5a5; }
.tag-trend-same { background:rgba(156,163,175,.15);border:1px solid rgba(156,163,175,.4);color:#d1d5db; }
.metric-box {
    background: #2f2f2f; border: 1px solid #3f3f46;
    border-radius: 18px; padding: 16px; text-align: center;
}
.metric-label { color: #9ca3af; font-size: 12px; text-transform: uppercase; letter-spacing: .05em; }
.metric-value { color: #ffffff; font-size: 22px; font-weight: 800; margin-top: 4px; }
.cat-bar-bg { background:#3f3f46; border-radius:999px; height:10px; width:100%; margin-top:6px; }
.cat-bar-fg { background:#fbbf24; border-radius:999px; height:10px; }
.compare-win  { background:rgba(34,197,94,.12); border:1px solid rgba(34,197,94,.35); border-radius:10px; padding:4px 10px; color:#86efac; font-size:13px; }
.compare-lose { background:rgba(239,68,68,.10); border:1px solid rgba(239,68,68,.25); border-radius:10px; padding:4px 10px; color:#fca5a5; font-size:13px; }
.muted { color: #9ca3af; font-size: 13px; }
hr { border-color: #3f3f46; }
.confidence-high   { display:inline-block; background:rgba(34,197,94,.15);  border:1px solid rgba(34,197,94,.4);  border-radius:999px; padding:3px 10px; color:#86efac; font-size:12px; font-weight:700; }
.confidence-medium { display:inline-block; background:rgba(251,191,36,.15); border:1px solid rgba(251,191,36,.4); border-radius:999px; padding:3px 10px; color:#fde68a; font-size:12px; font-weight:700; }
.confidence-low    { display:inline-block; background:rgba(239,68,68,.15);  border:1px solid rgba(239,68,68,.4);  border-radius:999px; padding:3px 10px; color:#fca5a5; font-size:12px; font-weight:700; }
.social-card { background:#2f2f2f; border:1px solid #3f3f46; border-radius:16px; padding:16px; margin:10px 0; }
.social-platform { font-size:13px; font-weight:700; color:#fbbf24; margin-bottom:8px; }
.social-text { color:#ececec; font-size:14px; line-height:1.7; white-space:pre-wrap; }
/* ── Tab navigation — force visibility ── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #1a1a1a !important;
    border-bottom: 2px solid #3f3f46 !important;
    gap: 2px !important;
    padding: 0 !important;
}

/* Every tab button */
.stTabs [data-baseweb="tab"],
.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] span,
.stTabs [data-baseweb="tab"] div,
.stTabs button[role="tab"],
.stTabs button[role="tab"] p {
    color: #d1d5db !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    background: transparent !important;
    opacity: 1 !important;
    visibility: visible !important;
}

/* Inactive tab background */
.stTabs [data-baseweb="tab"] {
    padding: 10px 22px !important;
    border-radius: 8px 8px 0 0 !important;
    border: 1px solid transparent !important;
    border-bottom: none !important;
}

/* Hover */
.stTabs [data-baseweb="tab"]:hover,
.stTabs button[role="tab"]:hover {
    background-color: #2f2f2f !important;
    color: #ffffff !important;
}
.stTabs [data-baseweb="tab"]:hover p,
.stTabs [data-baseweb="tab"]:hover span {
    color: #ffffff !important;
}

/* Active / selected tab */
.stTabs [aria-selected="true"],
.stTabs button[role="tab"][aria-selected="true"] {
    background-color: #2f2f2f !important;
    border: 1px solid #3f3f46 !important;
    border-bottom: 2px solid #fbbf24 !important;
    color: #fbbf24 !important;
}
.stTabs [aria-selected="true"] p,
.stTabs [aria-selected="true"] span,
.stTabs button[role="tab"][aria-selected="true"] p {
    color: #fbbf24 !important;
}

/* The sliding underline highlight */
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #fbbf24 !important;
    height: 2px !important;
}

/* Bottom border line */
.stTabs [data-baseweb="tab-border"] {
    background-color: #3f3f46 !important;
    height: 1px !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state init ───────────────────────────────────────────
_DEFAULTS = {
    "history":       load_history(),
    "active_result": None,
    "per_review":    None,
    "replies":       None,
    "cat_scores":    None,
    "chat_history":  [],
    "reviews_text":  "",
    "trend_result":  None,
    "star_dist":     None,
    "social_posts":  None,
}
for key, default in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ── Cached model list (FIX: stops re-fetching on every render) ──
@st.cache_data(ttl=60)
def cached_models() -> list[str]:
    return get_available_models()

# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.title("🍽️ Review Analyser")
    st.caption("AI School of India — Module 1 Project")

    available_models = cached_models()
    default_idx = available_models.index(DEFAULT_MODEL) if DEFAULT_MODEL in available_models else 0
    model_name = st.selectbox("Ollama Model", available_models, index=default_idx)

    output_language = st.selectbox("Output Language", OUTPUT_LANGUAGES, index=0)

    temperature = st.slider(
        "Temperature", 0.0, 1.0, 0.2, 0.05,
        help="Lower = more stable JSON. Recommended: 0.1–0.3",
    )

    st.markdown("---")
    st.markdown("### 📂 History")
    if not st.session_state.history:
        st.caption("No analyses yet.")
    else:
        for i, past in enumerate(reversed(st.session_state.history)):
            meta      = past.get("_meta", {})
            label     = meta.get("restaurant_name", f"Analysis #{len(st.session_state.history)-i}")
            rating    = past.get("estimated_rating_out_of_5", "")
            sentiment = past.get("overall_sentiment", "")
            if st.button(f"{label}  ·  {rating}/5  ·  {sentiment}", key=f"hist_{i}"):
                st.session_state.active_result = past
                st.session_state.per_review    = None
                st.session_state.replies       = None
                st.session_state.cat_scores    = None
                st.session_state.chat_history  = []
                st.session_state.star_dist     = None
                st.session_state.social_posts  = None
        if st.button("🗑️ Clear History"):
            st.session_state.history.clear()
            save_history([])
            st.session_state.active_result = None
            st.session_state.per_review    = None
            st.session_state.replies       = None
            st.session_state.cat_scores    = None
            st.session_state.chat_history  = []
            st.rerun()

    st.markdown("---")
    st.markdown("### Setup")
    st.code("ollama pull qwen2.5:3b\nstreamlit run app.py", language="bash")

# ── Ollama health check ──────────────────────────────────────────
if not check_ollama_running():
    st.error("⚠️ Ollama is not running.")
    st.info("Start it with: `ollama serve`  then refresh this page.")
    st.code("ollama serve\nollama pull qwen2.5:3b", language="bash")
    st.stop()

# ── Navigation tabs ──────────────────────────────────────────────
tab_analyse, tab_trend, tab_compare, tab_chat, tab_dash = st.tabs([
    "🔍 Analyse",
    "📈 Trend Analysis",
    "⚖️ Compare",
    "💬 Ask AI",
    "📋 Dashboard",
])

# ════════════════════════════════════════════════════════════════
# TAB 1 — ANALYSE
# ════════════════════════════════════════════════════════════════
with tab_analyse:

    st.markdown(f"""
    <div class="hero">
        <div class="ai-badge">Powered by Ollama · {model_name}</div>
        <div class="hero-title">🍽️ Zomato / Swiggy Review Analyser</div>
        <div class="hero-subtitle">
            Paste restaurant reviews — get an AI-powered business report, 100% local.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Restaurant name ──────────────────────────────────────────
    restaurant_name = st.text_input(
        "Restaurant Name (optional)",
        placeholder="e.g. Paradise Biryani, Bengaluru",
    )

    # ── Input mode toggle (FIX: radio instead of nested tabs) ───
    st.markdown("#### Reviews")
    input_mode = st.radio(
        "Input mode", ["✍️ Paste text", "📁 Upload file"],
        horizontal=True, label_visibility="collapsed",
    )

    if input_mode == "✍️ Paste text":
        # FIX: safe file open with fallback
        try:
            sample = open("sample_reviews.txt").read().strip()
        except FileNotFoundError:
            sample = ""

        pasted = st.text_area(
            "One review per line",
            value=st.session_state.reviews_text or sample,
            height=240,
            label_visibility="collapsed",
        )
        if pasted != st.session_state.reviews_text:
            st.session_state.reviews_text = pasted

    else:
        uploaded = st.file_uploader(
            "Upload a .txt or .csv file (one review per line)",
            type=["txt", "csv"],
        )
        if uploaded:
            raw = uploaded.read().decode("utf-8", errors="ignore")
            if uploaded.name.endswith(".csv"):
                reader = _csv.reader(io.StringIO(raw))
                rows   = [row[0] for row in reader if row and row[0].strip()]
                st.session_state.reviews_text = "\n".join(rows)
            else:
                st.session_state.reviews_text = raw
            st.success(f"Loaded reviews from {uploaded.name}")
        if st.session_state.reviews_text:
            st.text_area("Preview", st.session_state.reviews_text, height=160)

    reviews_text = st.session_state.reviews_text
    review_lines = [r.strip() for r in reviews_text.splitlines() if r.strip()]
    st.markdown(
        f'<div class="muted">Detected reviews: {len(review_lines)} '
        f'(min {MIN_REVIEWS} · max {MAX_REVIEWS})</div>',
        unsafe_allow_html=True,
    )

    # ── Review quality warnings (NEW) ────────────────────────────
    if review_lines:
        warnings = review_quality_warnings(reviews_text)
        for w in warnings:
            st.warning(w)

    # ── Analyse button ───────────────────────────────────────────
    st.markdown("")
    analyse_btn = st.button("🚀 Analyse Reviews", use_container_width=True, type="primary")

    if analyse_btn:
        valid, err = validate_reviews(reviews_text, MIN_REVIEWS, MAX_REVIEWS)
        if not valid:
            st.warning(err)
        else:
            stream_ph = st.empty()
            status_ph = st.empty()
            status_ph.info("⏳ Sending to Ollama... this may take 20–60 seconds.")
            collected  = ""
            start_time = time.time()
            try:
                messages = build_messages(reviews_text, output_language)
                for chunk in stream_chat(model_name, messages, temperature):
                    collected += chunk
                    elapsed = round(time.time() - start_time, 1)
                    stream_ph.code(collected[-800:], language="json")
                    status_ph.info(f"⏳ Generating... {elapsed}s elapsed")

                stream_ph.empty()
                status_ph.empty()

                result = extract_json(collected)
                result["_meta"] = {
                    "restaurant_name": restaurant_name or "Unnamed Restaurant",
                    "model":           model_name,
                    "language":        output_language,
                    "temperature":     temperature,
                    "elapsed_seconds": round(time.time() - start_time, 1),
                    "review_count":    len(review_lines),
                    "reviews_text":    reviews_text,
                    "timestamp":       datetime.now().strftime("%d %b %Y, %I:%M %p"),
                    "confidence":      compute_confidence(len(review_lines), reviews_text),
                }
                st.session_state.active_result = result
                st.session_state.per_review    = None
                st.session_state.replies       = None
                st.session_state.cat_scores    = None
                st.session_state.chat_history  = []
                st.session_state.history.append(result)
                save_history(st.session_state.history)   # FIX: persist immediately
                st.rerun()

            except requests.exceptions.HTTPError as e:
                stream_ph.empty(); status_ph.empty()
                st.error(f"HTTP Error: {e}")
                st.info(f"Model may not be downloaded. Run: `ollama pull {model_name}`")
            except ValueError as e:
                stream_ph.empty(); status_ph.empty()
                st.error(f"JSON parse error: {e}")
                st.info("Try lowering temperature to 0.1 or switching to qwen2.5:3b.")
            except Exception as e:
                stream_ph.empty(); status_ph.empty()
                st.error(f"Unexpected error: {e}")

    # ── Results ──────────────────────────────────────────────────
    result = st.session_state.active_result
    if result:
        meta       = result.get("_meta", {})
        restaurant = meta.get("restaurant_name", "Restaurant")
        elapsed    = meta.get("elapsed_seconds", "")
        model_used = meta.get("model", "")
        review_ct  = meta.get("review_count", "")
        timestamp  = meta.get("timestamp", "")
        confidence = meta.get("confidence", "")
        conf_css   = {"High": "confidence-high", "Medium": "confidence-medium",
                      "Low": "confidence-low"}.get(confidence, "muted")

        st.markdown("---")
        st.markdown(f"## 📊 Analysis — {restaurant}")
        conf_badge = f'&nbsp;&nbsp;<span class="{conf_css}">🎯 {confidence} Confidence</span>' if confidence else ""
        ts_str     = f" · {timestamp}" if timestamp else ""
        st.markdown(
            f'<div class="muted">Model: {model_used} · Reviews: {review_ct} · Time: {elapsed}s{ts_str}{conf_badge}</div>',
            unsafe_allow_html=True,
        )

        # top metrics
        sentiment  = result.get("overall_sentiment", "N/A")
        rating     = result.get("estimated_rating_out_of_5", "N/A")
        verdict    = result.get("one_line_verdict", "N/A")
        sent_color = {"Positive":"#86efac","Negative":"#fca5a5",
                      "Mixed":"#fde68a","Neutral":"#a5b4fc"}.get(sentiment, "#fff")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="metric-box"><div class="metric-label">Overall Sentiment</div>'
                        f'<div class="metric-value" style="color:{sent_color}">{sentiment}</div></div>',
                        unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-box"><div class="metric-label">Estimated Rating</div>'
                        f'<div class="metric-value">{rating} / 5</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-box"><div class="metric-label">Verdict</div>'
                        f'<div class="metric-value" style="font-size:15px;">{verdict}</div></div>',
                        unsafe_allow_html=True)

        # summary
        st.markdown(f'<div class="result-card"><div class="result-title">🧾 Summary</div>'
                    f'<div class="result-text">{result.get("summary","")}</div></div>',
                    unsafe_allow_html=True)

        # charts
        with st.expander("📈 Charts", expanded=True):
            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Positives vs Negatives vs Pain Points**")
                st.bar_chart(pd.DataFrame({
                    "Category": ["Positives", "Negatives", "Pain Points"],
                    "Count":    [len(result.get("top_positives",[])),
                                 len(result.get("top_negatives",[])),
                                 len(result.get("customer_pain_points",[]))],
                }).set_index("Category"))
            with ch2:
                st.markdown("**Rating Gauge**")
                rv = safe_float(result.get("estimated_rating_out_of_5", 0))
                st.bar_chart(pd.DataFrame(
                    {"Score": ["Rating","Remaining"], "Value": [rv, 5.0 - rv]}
                ).set_index("Score"))

        # positives / negatives / pain / suggestions / best-for / keywords
        left, right = st.columns(2)
        with left:
            st.markdown('<div class="result-card"><div class="result-title">✅ Top Positives</div>', unsafe_allow_html=True)
            for item in result.get("top_positives", []):
                st.markdown(f'<div class="pill tag-good">✓ {item}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="result-card"><div class="result-title">❌ Top Negatives</div>', unsafe_allow_html=True)
            for item in result.get("top_negatives", []):
                st.markdown(f'<div class="pill tag-bad">✗ {item}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="result-card"><div class="result-title">😟 Customer Pain Points</div>', unsafe_allow_html=True)
        for item in result.get("customer_pain_points", []):
            st.markdown(f'<div class="pill tag-warn">⚠ {item}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="result-card"><div class="result-title">💡 Business Suggestions</div>', unsafe_allow_html=True)
        for item in result.get("business_suggestions", []):
            st.markdown(f'<div class="pill tag-info">→ {item}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        bf_col, kw_col = st.columns(2)
        with bf_col:
            st.markdown('<div class="result-card"><div class="result-title">👥 Best For</div>', unsafe_allow_html=True)
            for item in result.get("best_for", []):
                st.markdown(f'<span class="pill">{item}</span>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with kw_col:
            st.markdown('<div class="result-card"><div class="result-title">🔑 Keywords</div>', unsafe_allow_html=True)
            for kw in result.get("keywords", []):
                st.markdown(f'<span class="pill">{kw}</span>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # ── NEW: Category Scoring ────────────────────────────────
        st.markdown("---")
        st.markdown("### 🏆 Category Scores")
        col_csb, col_csi = st.columns([1, 3])
        with col_csb:
            cat_btn = st.button("Score Categories", key="cat_btn")
        with col_csi:
            st.markdown('<div class="muted" style="padding-top:8px">Rates Food Quality · Service Speed · Ambience · Value for Money out of 5</div>',
                        unsafe_allow_html=True)

        if cat_btn:
            src = meta.get("reviews_text", "")
            if not src:
                st.warning("Re-run the main analysis to enable category scoring.")
            else:
                with st.spinner("Scoring categories..."):
                    try:
                        cats = score_categories(src, meta.get("language","English"), model_name, temperature)
                        st.session_state.cat_scores = cats
                    except Exception as e:
                        st.error(f"Error: {e}")

        if st.session_state.cat_scores:
            cats = st.session_state.cat_scores
            cat_labels = {
                "food_quality":    "🍛 Food Quality",
                "service_speed":   "⚡ Service Speed",
                "ambience":        "🏮 Ambience",
                "value_for_money": "💰 Value for Money",
            }
            cols = st.columns(4)
            chart_rows = []
            for idx, (key, label) in enumerate(cat_labels.items()):
                cat = cats.get(key, {})
                score   = safe_float(cat.get("score", 0))
                comment = cat.get("comment", "")
                pct     = int((score / 5.0) * 100)
                with cols[idx]:
                    st.markdown(
                        f'<div class="metric-box">'
                        f'<div class="metric-label">{label}</div>'
                        f'<div class="metric-value">{score}/5</div>'
                        f'<div class="cat-bar-bg"><div class="cat-bar-fg" style="width:{pct}%"></div></div>'
                        f'<div class="muted" style="margin-top:6px;font-size:12px">{comment}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                chart_rows.append({"Category": label, "Score": score})

            # radar-style bar chart
            st.markdown("")
            st.bar_chart(pd.DataFrame(chart_rows).set_index("Category"))

        # ── Star Rating Distribution (NEW) ───────────────────────
        st.markdown("---")
        st.markdown("### ⭐ Star Rating Distribution")
        col_sb, col_si = st.columns([1, 3])
        with col_sb:
            star_btn = st.button("Get Distribution", key="star_btn")
        with col_si:
            st.markdown('<div class="muted" style="padding-top:8px">Estimates how many reviews feel like 1★ 2★ 3★ 4★ 5★</div>',
                        unsafe_allow_html=True)

        if star_btn:
            src = meta.get("reviews_text", "")
            if not src:
                st.warning("Re-run the main analysis to enable star distribution.")
            else:
                with st.spinner("Estimating star distribution..."):
                    try:
                        star_data = get_star_distribution(src, meta.get("language", "English"), model_name, temperature)
                        st.session_state.star_dist = star_data
                    except Exception as e:
                        st.error(f"Error: {e}")

        if st.session_state.star_dist:
            sd = st.session_state.star_dist
            star_cols = st.columns(5)
            star_labels = ["1★", "2★", "3★", "4★", "5★"]
            star_keys   = ["star_1", "star_2", "star_3", "star_4", "star_5"]
            star_colors = ["#fca5a5", "#fdba74", "#fde68a", "#86efac", "#6ee7b7"]
            for idx, (col, label, key, color) in enumerate(zip(star_cols, star_labels, star_keys, star_colors)):
                count = int(sd.get(key, 0))
                with col:
                    st.markdown(
                        f'<div class="metric-box">'
                        f'<div class="metric-value" style="color:{color}">{label}</div>'
                        f'<div class="metric-label">{count} reviews</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            # bar chart
            st.markdown("")
            st.bar_chart(pd.DataFrame({
                "Stars":  star_labels,
                "Reviews": [int(sd.get(k, 0)) for k in star_keys],
            }).set_index("Stars"))
            if sd.get("reasoning"):
                st.markdown(f'<div class="muted" style="margin-top:4px">💬 {sd["reasoning"]}</div>',
                            unsafe_allow_html=True)

        # ── Social Media Post Generator (NEW) ────────────────────
        st.markdown("---")
        st.markdown("### 📱 Social Media Post Generator")
        col_smb, col_smi = st.columns([1, 3])
        with col_smb:
            social_btn = st.button("Generate Posts", key="social_btn")
        with col_smi:
            st.markdown('<div class="muted" style="padding-top:8px">Creates ready-to-post Instagram caption, Google response & WhatsApp message</div>',
                        unsafe_allow_html=True)

        if social_btn:
            positives = result.get("top_positives", [])
            keywords  = result.get("keywords", [])
            if not positives:
                st.warning("No positives found — run the main analysis first.")
            else:
                with st.spinner("Writing posts..."):
                    try:
                        posts = generate_social_media_posts(
                            restaurant, positives, keywords,
                            safe_float(result.get("estimated_rating_out_of_5", 0)),
                            meta.get("language", "English"), model_name, temperature,
                        )
                        st.session_state.social_posts = posts
                    except Exception as e:
                        st.error(f"Error: {e}")

        if st.session_state.social_posts:
            sp = st.session_state.social_posts
            for platform, icon, key in [
                ("Instagram", "📸", "instagram_caption"),
                ("Google Review Response", "🔍", "google_response"),
                ("WhatsApp", "💬", "whatsapp_message"),
            ]:
                text = sp.get(key, "")
                if text:
                    st.markdown(
                        f'<div class="social-card">'
                        f'<div class="social-platform">{icon} {platform}</div>'
                        f'<div class="social-text">{text}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.code(text, language=None)

        # ── Per-review sentiment breakdown ───────────────────────
        st.markdown("---")
        st.markdown("### 🔬 Per-Review Sentiment Breakdown")
        col_prb, col_pri = st.columns([1, 3])
        with col_prb:
            breakdown_btn = st.button("Analyse Each Review", key="breakdown_btn")
        with col_pri:
            st.markdown('<div class="muted" style="padding-top:8px">Classifies every individual review as Positive / Negative / Neutral</div>',
                        unsafe_allow_html=True)

        if breakdown_btn:
            src = meta.get("reviews_text", "")
            if not src:
                st.warning("Re-run the main analysis to enable per-review breakdown.")
            else:
                with st.spinner("Classifying each review..."):
                    try:
                        breakdown = per_review_sentiment(src, meta.get("language","English"), model_name, temperature)
                        st.session_state.per_review = breakdown
                    except Exception as e:
                        st.error(f"Error: {e}")

        if st.session_state.per_review:
            breakdown = st.session_state.per_review
            pos_n = sum(1 for r in breakdown if r.get("sentiment") == "Positive")
            neg_n = sum(1 for r in breakdown if r.get("sentiment") == "Negative")
            neu_n = sum(1 for r in breakdown if r.get("sentiment") == "Neutral")
            m1, m2, m3 = st.columns(3)
            m1.metric("✅ Positive", pos_n)
            m2.metric("❌ Negative", neg_n)
            m3.metric("➖ Neutral",  neu_n)

            # FIX: filterable table
            filter_opts = st.multiselect(
                "Filter by sentiment",
                ["Positive", "Negative", "Neutral"],
                default=["Positive", "Negative", "Neutral"],
                key="pr_filter",
            )
            emoji = {"Positive":"🟢","Negative":"🔴","Neutral":"🟡"}
            rows = [
                {
                    "Sentiment": f"{emoji.get(r.get('sentiment',''),'⚪')} {r.get('sentiment','')}",
                    "Review":    r.get("review",""),
                    "Reason":    r.get("reason",""),
                }
                for r in breakdown if r.get("sentiment","") in filter_opts
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # ── Owner Reply Generator ─────────────────────────────────
        st.markdown("---")
        st.markdown("### 💬 Owner Reply Generator")
        col_rb, col_ri = st.columns([1, 3])
        with col_rb:
            reply_btn = st.button("Generate Replies", key="reply_btn")
        with col_ri:
            st.markdown('<div class="muted" style="padding-top:8px">Drafts professional owner responses to each pain point</div>',
                        unsafe_allow_html=True)

        if reply_btn:
            pain_points = result.get("customer_pain_points", [])
            if not pain_points:
                st.warning("No pain points found in the current analysis.")
            else:
                with st.spinner("Drafting replies..."):
                    try:
                        replies = generate_review_replies(
                            pain_points, result.get("top_positives",[]),
                            meta.get("language","English"), model_name, temperature,
                        )
                        st.session_state.replies = replies
                    except Exception as e:
                        st.error(f"Error: {e}")

        if st.session_state.replies:
            rdata = st.session_state.replies
            if rdata.get("general_thank_you"):
                st.markdown(
                    f'<div class="result-card"><div class="result-title">🙏 General Thank-You</div>'
                    f'<div class="result-text">{rdata["general_thank_you"]}</div></div>',
                    unsafe_allow_html=True,
                )
            for item in rdata.get("replies", []):
                with st.expander(f"📌 {item.get('pain_point','')}", expanded=True):
                    st.markdown(f'<div class="result-text">{item.get("draft_reply","")}</div>',
                                unsafe_allow_html=True)

        # ── Downloads ─────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### ⬇️ Download Report")
        safe_name = restaurant.replace(" ", "_").lower()
        # FIX: compute exports once, store in session state to avoid re-generation on every render
        export_key = f"exports_{safe_name}_{meta.get('elapsed_seconds','')}"
        if export_key not in st.session_state:
            st.session_state[export_key] = {
                "json": to_json_bytes(result),
                "csv":  to_csv_bytes(result),
                "txt":  to_text_report(result).encode("utf-8"),
                "html": to_html_report(result),
            }
        ex = st.session_state[export_key]
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.download_button("📄 JSON", data=ex["json"],
                file_name=f"{safe_name}_analysis.json", mime="application/json", use_container_width=True)
        with d2:
            st.download_button("📊 CSV",  data=ex["csv"],
                file_name=f"{safe_name}_analysis.csv",  mime="text/csv",         use_container_width=True)
        with d3:
            st.download_button("📝 Text", data=ex["txt"],
                file_name=f"{safe_name}_analysis.txt",  mime="text/plain",       use_container_width=True)
        with d4:
            st.download_button("🌐 HTML", data=ex["html"],
                file_name=f"{safe_name}_report.html",   mime="text/html",        use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TAB 2 — TREND ANALYSIS
# ════════════════════════════════════════════════════════════════
with tab_trend:
    st.markdown("### 📈 Trend Analysis")
    st.markdown('<div class="muted">Compare two batches of reviews from different time periods for the same restaurant. Find out if you\'re improving or declining.</div>',
                unsafe_allow_html=True)
    st.markdown("")

    t1, t2 = st.columns(2)
    with t1:
        label_a = st.text_input("Period A label", value="Last Month",  key="trend_label_a")
        reviews_a = st.text_area("Period A Reviews", height=200, key="trend_a",
                                  placeholder="Paste older reviews here...")
        lines_a = [r for r in reviews_a.splitlines() if r.strip()]
        st.markdown(f'<div class="muted">{len(lines_a)} reviews</div>', unsafe_allow_html=True)
    with t2:
        label_b = st.text_input("Period B label", value="This Month",  key="trend_label_b")
        reviews_b = st.text_area("Period B Reviews", height=200, key="trend_b",
                                  placeholder="Paste recent reviews here...")
        lines_b = [r for r in reviews_b.splitlines() if r.strip()]
        st.markdown(f'<div class="muted">{len(lines_b)} reviews</div>', unsafe_allow_html=True)

    st.markdown("")
    trend_btn = st.button("🔍 Analyse Trend", use_container_width=True, type="primary", key="trend_btn")

    if trend_btn:
        if len(lines_a) < MIN_REVIEWS or len(lines_b) < MIN_REVIEWS:
            st.warning(f"Please paste at least {MIN_REVIEWS} reviews in each period.")
        else:
            with st.spinner("Comparing periods..."):
                try:
                    trend = analyse_trend(
                        reviews_a, label_a,
                        reviews_b, label_b,
                        output_language, model_name, temperature,
                    )
                    st.session_state["trend_result"] = trend
                except Exception as e:
                    st.error(f"Error: {e}")

    if "trend_result" in st.session_state and st.session_state.trend_result:
        tr = st.session_state.trend_result
        st.markdown("---")

        overall = tr.get("overall_trend", "N/A")
        trend_color = {"Improving":"#86efac","Declining":"#fca5a5","Stable":"#fde68a"}.get(overall,"#fff")

        ra = safe_float(tr.get("period_a_rating", 0))
        rb = safe_float(tr.get("period_b_rating", 0))

        tm1, tm2, tm3 = st.columns(3)
        with tm1:
            st.markdown(f'<div class="metric-box"><div class="metric-label">Overall Trend</div>'
                        f'<div class="metric-value" style="color:{trend_color}">{overall}</div></div>',
                        unsafe_allow_html=True)
        with tm2:
            st.markdown(f'<div class="metric-box"><div class="metric-label">{label_a} Rating</div>'
                        f'<div class="metric-value">{ra}/5</div></div>', unsafe_allow_html=True)
        with tm3:
            st.markdown(f'<div class="metric-box"><div class="metric-label">{label_b} Rating</div>'
                        f'<div class="metric-value">{rb}/5</div></div>', unsafe_allow_html=True)

        st.markdown(f'<div class="result-card"><div class="result-title">📝 Trend Summary</div>'
                    f'<div class="result-text">{tr.get("trend_summary","")}</div></div>',
                    unsafe_allow_html=True)

        tl, tr_col = st.columns(2)
        with tl:
            if tr.get("improved_areas"):
                st.markdown('<div class="result-card"><div class="result-title">⬆️ Improved Areas</div>', unsafe_allow_html=True)
                for item in tr.get("improved_areas", []):
                    st.markdown(f'<span class="pill tag-trend-up">↑ {item}</span>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
            if tr.get("stable_areas"):
                st.markdown('<div class="result-card"><div class="result-title">➡️ Stable Areas</div>', unsafe_allow_html=True)
                for item in tr.get("stable_areas", []):
                    st.markdown(f'<span class="pill tag-trend-same">→ {item}</span>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
        with tr_col:
            if tr.get("declined_areas"):
                st.markdown('<div class="result-card"><div class="result-title">⬇️ Declined Areas</div>', unsafe_allow_html=True)
                for item in tr.get("declined_areas", []):
                    st.markdown(f'<span class="pill tag-trend-down">↓ {item}</span>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

        if tr.get("recommendation"):
            st.markdown(f'<div class="result-card"><div class="result-title">🎯 Key Recommendation</div>'
                        f'<div class="result-text">{tr["recommendation"]}</div></div>',
                        unsafe_allow_html=True)

        # period comparison chart
        st.markdown("")
        st.bar_chart(pd.DataFrame({
            "Period":  [label_a, label_b],
            "Rating":  [ra, rb],
        }).set_index("Period"))


# ════════════════════════════════════════════════════════════════
# TAB 3 — COMPARE RESTAURANTS
# ════════════════════════════════════════════════════════════════
with tab_compare:
    st.markdown("### ⚖️ Compare Two Restaurants")
    st.markdown('<div class="muted">Pick two past analyses from history to compare side by side.</div>',
                unsafe_allow_html=True)
    st.markdown("")

    history = st.session_state.history
    if len(history) < 2:
        st.info("You need at least 2 analyses in history. Run the analysis for two different restaurants first.")
    else:
        names = [
            h.get("_meta", {}).get("restaurant_name", f"Analysis #{i+1}")
            for i, h in enumerate(history)
        ]
        col_a, col_b = st.columns(2)
        with col_a:
            choice_a = st.selectbox("Restaurant A", names, index=0, key="cmp_a")
        with col_b:
            choice_b = st.selectbox("Restaurant B", names, index=min(1, len(names)-1), key="cmp_b")

        if choice_a == choice_b:
            st.warning("Please select two different restaurants.")
        else:
            r_a = history[names.index(choice_a)]
            r_b = history[names.index(choice_b)]
            rating_a = safe_float(r_a.get("estimated_rating_out_of_5", 0))
            rating_b = safe_float(r_b.get("estimated_rating_out_of_5", 0))
            sent_score = {"Positive":3,"Mixed":2,"Neutral":1,"Negative":0}
            score_a = sent_score.get(r_a.get("overall_sentiment",""), 1)
            score_b = sent_score.get(r_b.get("overall_sentiment",""), 1)

            st.markdown("---")
            hdr_a, hdr_b = st.columns(2)
            with hdr_a:
                st.markdown(f"#### 🅰 {choice_a}")
            with hdr_b:
                st.markdown(f"#### 🅱 {choice_b}")

            for label, val_a, val_b, kind in [
                ("Overall Sentiment", r_a.get("overall_sentiment","N/A"), r_b.get("overall_sentiment","N/A"), "sentiment"),
                ("Estimated Rating",  f"{rating_a}/5",                    f"{rating_b}/5",                    "rating"),
                ("Verdict",           r_a.get("one_line_verdict","N/A"),  r_b.get("one_line_verdict","N/A"),  "text"),
            ]:
                fa, fb = st.columns(2)
                win_a = (rating_a > rating_b) if kind=="rating" else (score_a > score_b) if kind=="sentiment" else False
                win_b = (rating_b > rating_a) if kind=="rating" else (score_b > score_a) if kind=="sentiment" else False
                cls_a = "compare-win" if win_a else ("compare-lose" if win_b else "")
                cls_b = "compare-win" if win_b else ("compare-lose" if win_a else "")
                with fa:
                    st.markdown(f"**{label}**")
                    st.markdown(f'<span class="{cls_a}">{val_a}</span>' if cls_a else val_a, unsafe_allow_html=True)
                with fb:
                    st.markdown(f"**{label}**")
                    st.markdown(f'<span class="{cls_b}">{val_b}</span>' if cls_b else val_b, unsafe_allow_html=True)
                st.markdown("")

            st.markdown("---")
            for title, key, css, prefix in [
                ("✅ Top Positives",        "top_positives",        "tag-good","✓ "),
                ("❌ Top Negatives",        "top_negatives",        "tag-bad", "✗ "),
                ("😟 Customer Pain Points", "customer_pain_points", "tag-warn","⚠ "),
                ("💡 Business Suggestions", "business_suggestions", "tag-info","→ "),
                ("👥 Best For",             "best_for",             "pill",    ""),
                ("🔑 Keywords",             "keywords",             "pill",    ""),
            ]:
                ca, cb = st.columns(2)
                with ca:
                    st.markdown(f'<div class="result-card"><div class="result-title">{title}</div>', unsafe_allow_html=True)
                    for item in r_a.get(key, []):
                        st.markdown(f'<span class="{css}">{prefix}{item}</span>', unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                with cb:
                    st.markdown(f'<div class="result-card"><div class="result-title">{title}</div>', unsafe_allow_html=True)
                    for item in r_b.get(key, []):
                        st.markdown(f'<span class="{css}">{prefix}{item}</span>', unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("#### 📊 Rating Comparison")
            st.bar_chart(pd.DataFrame({
                "Restaurant": [choice_a, choice_b],
                "Rating":     [rating_a, rating_b],
            }).set_index("Restaurant"))


# ════════════════════════════════════════════════════════════════
# TAB 4 — ASK AI (CHAT MODE)
# ════════════════════════════════════════════════════════════════
with tab_chat:
    st.markdown("### 💬 Ask AI About Your Reviews")
    st.markdown('<div class="muted">Ask follow-up questions about the analysis. The AI uses the original reviews and the full report as context.</div>',
                unsafe_allow_html=True)
    st.markdown("")

    active = st.session_state.active_result
    if not active:
        st.info("Run an analysis first — then come back here to ask questions about it.")
    else:
        chat_meta = active.get("_meta", {})
        chat_restaurant = chat_meta.get("restaurant_name", "Restaurant")
        chat_reviews = chat_meta.get("reviews_text", "")

        st.markdown(f'<div class="muted">Context: **{chat_restaurant}** · {chat_meta.get("review_count","")} reviews</div>',
                    unsafe_allow_html=True)
        st.markdown("")

        # render chat history
        for turn in st.session_state.chat_history:
            with st.chat_message(turn["role"]):
                st.write(turn["content"])

        # suggested questions
        if not st.session_state.chat_history:
            st.markdown("**Try asking:**")
            suggestions = [
                "Which dish is mentioned most positively?",
                "What is the main reason customers give low ratings?",
                "Is delivery or food quality the bigger problem?",
                "What should the owner fix first to improve ratings?",
                "Are there any specific staff mentions in the reviews?",
            ]
            for q in suggestions:
                if st.button(q, key=f"sugg_{q[:20]}"):
                    st.session_state.chat_history.append({"role":"user","content":q})
                    with st.spinner("Thinking..."):
                        try:
                            msgs = build_chat_messages(chat_reviews, active,
                                                       st.session_state.chat_history[:-1], q)
                            answer = ""
                            for chunk in stream_chat(model_name, msgs, temperature):
                                answer += chunk
                            st.session_state.chat_history.append({"role":"assistant","content":answer})
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")

        # chat input
        user_q = st.chat_input("Ask anything about these reviews...")
        if user_q:
            st.session_state.chat_history.append({"role":"user","content":user_q})
            with st.chat_message("user"):
                st.write(user_q)

            with st.chat_message("assistant"):
                answer_ph = st.empty()
                answer = ""
                try:
                    msgs = build_chat_messages(
                        chat_reviews, active,
                        st.session_state.chat_history[:-1], user_q,
                    )
                    for chunk in stream_chat(model_name, msgs, temperature):
                        answer += chunk
                        answer_ph.write(answer)
                    st.session_state.chat_history.append({"role":"assistant","content":answer})
                except Exception as e:
                    st.error(f"Error: {e}")

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat", key="clear_chat"):
                st.session_state.chat_history = []
                st.rerun()


# ════════════════════════════════════════════════════════════════
# TAB 5 — DASHBOARD
# ════════════════════════════════════════════════════════════════
with tab_dash:
    st.markdown("### 📋 Restaurant Dashboard")
    st.markdown('<div class="muted">All analysed restaurants in one view — sortable, comparable at a glance.</div>',
                unsafe_allow_html=True)
    st.markdown("")

    history = st.session_state.history
    if not history:
        st.info("No analyses yet. Run the analysis for at least one restaurant to see the dashboard.")
    else:
        # Build summary table
        rows = []
        for h in history:
            meta = h.get("_meta", {})
            rows.append({
                "Restaurant":  meta.get("restaurant_name", "Unnamed"),
                "Rating":      safe_float(h.get("estimated_rating_out_of_5", 0)),
                "Sentiment":   h.get("overall_sentiment", "N/A"),
                "Confidence":  meta.get("confidence", "—"),
                "Reviews":     meta.get("review_count", 0),
                "Model":       meta.get("model", "—"),
                "Analysed At": meta.get("timestamp", "—"),
                "Verdict":     h.get("one_line_verdict", "—"),
            })

        df = pd.DataFrame(rows)

        # ── Summary metrics ──────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Restaurants", len(rows))
        if len(rows) > 0:
            best = df.loc[df["Rating"].idxmax()]
            worst = df.loc[df["Rating"].idxmin()]
            m2.metric("Highest Rated", f"{best['Restaurant']}", f"{best['Rating']}/5")
            m3.metric("Lowest Rated",  f"{worst['Restaurant']}", f"{worst['Rating']}/5")
            m4.metric("Avg Rating", f"{df['Rating'].mean():.1f}/5")

        st.markdown("")

        # ── Sortable table ───────────────────────────────────────
        sort_col = st.selectbox(
            "Sort by",
            ["Rating", "Restaurant", "Analysed At", "Reviews"],
            index=0, key="dash_sort",
        )
        sort_asc = st.checkbox("Ascending", value=False, key="dash_asc")
        df_sorted = df.sort_values(sort_col, ascending=sort_asc)
        st.dataframe(df_sorted, use_container_width=True, hide_index=True)

        # ── Rating comparison chart ──────────────────────────────
        if len(rows) > 1:
            st.markdown("")
            st.markdown("#### 📊 Rating Comparison")
            st.bar_chart(
                df.set_index("Restaurant")[["Rating"]]
            )

        # ── Sentiment breakdown across all restaurants ───────────
        st.markdown("#### 😊 Sentiment Breakdown")
        sent_counts = df["Sentiment"].value_counts().reset_index()
        sent_counts.columns = ["Sentiment", "Count"]
        st.bar_chart(sent_counts.set_index("Sentiment"))

        # ── Load any past result into main view ──────────────────
        st.markdown("---")
        st.markdown("**Load a past analysis:**")
        names = [h.get("_meta", {}).get("restaurant_name", f"#{i+1}") for i, h in enumerate(history)]
        selected = st.selectbox("Select restaurant", names, key="dash_load_select")
        if st.button("📂 Load This Analysis", key="dash_load_btn"):
            idx = names.index(selected)
            st.session_state.active_result = history[idx]
            st.session_state.per_review    = None
            st.session_state.replies       = None
            st.session_state.cat_scores    = None
            st.session_state.chat_history  = []
            st.session_state.star_dist     = None
            st.session_state.social_posts  = None
            st.success(f"Loaded '{selected}' — switch to the 🔍 Analyse tab to view.")
