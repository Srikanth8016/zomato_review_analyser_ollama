# ── Shared utilities ────────────────────────────────────────────
import json
from pathlib import Path

HISTORY_FILE = Path("history.json")


def safe_float(v, default: float = 0.0) -> float:
    """Safely convert any value to float, returning default on failure."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_history() -> list[dict]:
    """Load analysis history from local JSON file."""
    try:
        if HISTORY_FILE.exists():
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
    except Exception:
        pass
    return []


def save_history(history: list[dict]) -> None:
    """Persist analysis history to local JSON file."""
    try:
        HISTORY_FILE.write_text(
            json.dumps(history, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def review_quality_warnings(reviews_text: str) -> list[str]:
    """
    Analyse review text quality and return a list of warning strings.
    Pure Python — no AI needed.
    """
    lines = [r.strip() for r in reviews_text.splitlines() if r.strip()]
    warnings = []

    if not lines:
        return warnings

    # Short reviews
    short = [r for r in lines if len(r.split()) < 5]
    if len(short) >= len(lines) * 0.6:
        warnings.append(
            f"⚠ {len(short)} of {len(lines)} reviews are under 5 words — "
            "analysis depth may be limited."
        )

    # Duplicate detection
    seen, dupes = set(), 0
    for r in lines:
        key = r.lower().strip()
        if key in seen:
            dupes += 1
        seen.add(key)
    if dupes > 0:
        warnings.append(
            f"⚠ {dupes} possible duplicate review(s) detected — "
            "results may be skewed."
        )

    # Mixed language detection (basic heuristic: non-ASCII ratio)
    total_chars = sum(len(r) for r in lines)
    non_ascii   = sum(1 for r in lines for c in r if ord(c) > 127)
    ratio = non_ascii / total_chars if total_chars > 0 else 0
    if 0.05 < ratio < 0.6:
        warnings.append(
            "⚠ Reviews appear to be in mixed languages — "
            "select the matching output language for best results."
        )

    # Very few reviews
    if len(lines) < 5:
        warnings.append(
            f"⚠ Only {len(lines)} reviews provided — "
            "more reviews give more reliable analysis."
        )

    return warnings
