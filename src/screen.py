"""Resume screening, skill matching, candidate ranking, and CLI scoring."""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "category_classifier.pkl"
SKILLS_PATH = PROJECT_ROOT / "skills" / "skills_list.json"
DEFAULT_RESUMES_PATH = PROJECT_ROOT / "data" / "processed" / "resumes_clean.csv"

RANDOM_STATE = 42
COSINE_WEIGHT = 0.6
SKILL_WEIGHT = 0.4

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Linear non-backtracking phone matcher covering +country, 3-3-4 (with spaces/dots/hyphens/slashes/parens), STD, and 10+ consecutive digits
PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"(?:\(\s*\+\s*\d{1,3}\s*\)|\+\d{1,3})(?:[\s./-]+(?:\(\d{2,6}\)|\d{2,10})){2,4}"
    r"|(?:\(\s*\+\s*\d{1,3}\s*\)|\+\d{1,3})[\s./-]+\d{7,15}"
    r"|\+\d{10,15}"
    r"|(?:1[\s./-]*)?\(\d{3}\)[\s./-]*\d{3}[\s./-]*\d{4}"
    r"|(?:1[\s./-]+)?\d{3}\)?[\s./-]+\d{3}[\s./-]+\d{4}"
    r"|\d{3}[\s./-]+\d{7,8}"
    r"|\d{5}[\s./-]+\d{5}"
    r"|0\d{2,4}[\s./-]+\d{6,8}"
    r"|\d{10,15}"
    r")(?!\d)"
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_STREET_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.\s]{1,35}\b(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Way)\b\.?",
    re.IGNORECASE,
)
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_PHONE_MARKER = "[PHONE REDACTED]"
_PHONE_SENTINEL = "phoneredactedsentinel"

_STOP_WORDS: set[str] | None = None


def get_stop_words() -> set[str]:
    """Load and cache English stopwords once for fast repeated preprocessing."""
    global _STOP_WORDS
    if _STOP_WORDS is None:
        _STOP_WORDS = set(stopwords.words("english"))
    return _STOP_WORDS


def strip_pii_and_html(text: str) -> str:
    """Remove emails, URLs, HTML tags, street addresses, and redact phones in any format."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = str(text)
    cleaned = _HTML_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = PHONE_RE.sub(f" {_PHONE_MARKER} ", cleaned)
    cleaned = _STREET_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_resume_text(text: str) -> str:
    """Strip PII/HTML, normalize numbers, lowercase, tokenize with NLTK, and drop stopwords."""
    stripped = strip_pii_and_html(text)
    if not stripped:
        return ""
    # Preserve comma-grouped numbers (e.g. $200,000 -> 200000) and literal [PHONE REDACTED] markers
    stripped = _THOUSANDS_COMMA_RE.sub("", stripped)
    stripped = stripped.replace(_PHONE_MARKER, f" {_PHONE_SENTINEL} ").lower()
    # Preserve '+' and '#' so skills like C++ and C# remain distinct tokens
    stripped = re.sub(r"[^a-z0-9\s+#]", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if not stripped:
        return ""
    stop_words = get_stop_words()
    tokens = [tok for tok in word_tokenize(stripped) if tok not in stop_words and len(tok) > 1]
    cleaned = " ".join(tokens)
    # Catch any separated phone pattern exposed by punctuation cleanup and restore redaction marker
    cleaned = PHONE_RE.sub(f" {_PHONE_SENTINEL} ", cleaned)
    cleaned = re.sub(rf"\b{_PHONE_SENTINEL}\b", _PHONE_MARKER, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def compile_skill_patterns(skills: list[str]) -> list[tuple[str, re.Pattern]]:
    """Sort longest phrases first and compile whole-word/phrase boundary patterns."""
    ordered = sorted({s.strip().lower() for s in skills if s.strip()}, key=lambda s: (-len(s), s))
    return [(sk, re.compile(rf"(?<![a-z0-9+#]){re.escape(sk)}(?![a-z0-9+#])")) for sk in ordered]


def extract_skills(text: str, compiled_patterns: list[tuple[str, re.Pattern]]) -> list[str]:
    """Extract matched lexicon skills longest-first with span masking to prevent overlaps."""
    work = strip_pii_and_html(text).lower()
    if not work:
        return []
    found = []
    for sk, pat in compiled_patterns:
        if pat.search(work):
            found.append(sk)
            # Mask matched characters so shorter overlapping terms (e.g. 'java' in 'javascript') do not fire
            work = pat.sub(lambda m: " " * len(m.group(0)), work)
    return sorted(found)


def parse_jd_file(jd_path: Path) -> dict:
    """Read a sample JD file and parse job title, target category, and required skills."""
    raw_text = jd_path.read_text(encoding="utf-8")
    title = jd_path.stem.replace("_", " ").title()
    target_category = ""
    required_skills: list[str] = []

    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("job title:"):
            title = stripped.split(":", 1)[1].strip()
        elif stripped.lower().startswith("target category:"):
            target_category = stripped.split(":", 1)[1].strip()
        elif stripped.lower().startswith("required skills:"):
            skills_raw = stripped.split(":", 1)[1].strip()
            required_skills = [s.strip().lower() for s in skills_raw.split(",") if s.strip()]

    return {
        "jd_name": jd_path.stem,
        "title": title,
        "target_category": target_category,
        "required_skills": required_skills,
        "jd_text": raw_text,
    }


def load_category_model(model_path: Path = MODEL_PATH) -> object:
    """Load persisted Category classifier Pipeline from disk."""
    with open(model_path, "rb") as f_in:
        return pickle.load(f_in)


def score_resume(
    resume_text: str,
    jd_text: str,
    required_skills: list[str],
    cat_model: object | None = None,
) -> dict:
    """Score a single resume against a JD: category, fit score, cosine, and skill gaps."""
    safe_text = "" if resume_text is None else strip_pii_and_html(str(resume_text))
    if not safe_text or len(safe_text.split()) < 3:
        return {
            "predicted_category": "unknown",
            "category_confidence": 0.0,
            "fit_score": 0.0,
            "cosine_similarity": 0.0,
            "skill_match_pct": 0.0,
            "matched_skills": [],
            "missing_skills": list(required_skills),
            "note": "No resume text provided (empty or under 3 words).",
        }

    if cat_model is None:
        cat_model = load_category_model()

    pred_cat = str(cat_model.predict([safe_text])[0])
    if hasattr(cat_model, "predict_proba"):
        cat_conf: float | str = round(float(cat_model.predict_proba([safe_text]).max()), 4)
    else:
        cat_conf = "no probability"

    tfidf = cat_model.named_steps["tfidf"]
    jd_vec = tfidf.transform([jd_text])
    res_vec = tfidf.transform([safe_text])
    cos_sim = float(sklearn_cosine(jd_vec, res_vec)[0, 0])

    req_patterns = compile_skill_patterns(required_skills)
    matched = extract_skills(safe_text, req_patterns)
    missing = [sk for sk in required_skills if sk not in set(matched)]
    skill_ratio = (len(matched) / len(required_skills)) if required_skills else 0.0
    fit = COSINE_WEIGHT * cos_sim + SKILL_WEIGHT * skill_ratio

    return {
        "predicted_category": pred_cat,
        "category_confidence": cat_conf,
        "fit_score": round(fit, 4),
        "cosine_similarity": round(cos_sim, 4),
        "skill_match_pct": round(skill_ratio * 100.0, 2),
        "matched_skills": matched,
        "missing_skills": missing,
    }


def get_deterministic_test_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the exact stratified 15% test split (370 resumes) used in training."""
    indices = np.arange(len(df))
    _, tmp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=df["category"],
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    _, test_idx = train_test_split(
        tmp_idx,
        test_size=0.50,
        stratify=df["category"].iloc[tmp_idx],
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    return df.iloc[test_idx].reset_index(drop=True)


def rank_candidates(
    jd_file: Path,
    resumes_csv: Path = DEFAULT_RESUMES_PATH,
    top_n: int | None = 10,
    test_only: bool = True,
    cat_model: object | None = None,
) -> pd.DataFrame:
    """Rank resumes against a JD and return anonymized scores and skill-gap lists."""
    jd_info = parse_jd_file(jd_file)
    df = pd.read_csv(resumes_csv)
    if test_only and "category" in df.columns and len(df) >= 100:
        df = get_deterministic_test_subset(df)

    if cat_model is None:
        cat_model = load_category_model()

    texts = df["cleaned_text"].fillna("").astype(str).tolist()
    pred_cats = [str(x) for x in cat_model.predict(texts)]

    tfidf = cat_model.named_steps["tfidf"]
    jd_vec = tfidf.transform([jd_info["jd_text"]])
    res_vecs = tfidf.transform(texts)
    cos_scores = sklearn_cosine(jd_vec, res_vecs).ravel()

    req_skills = jd_info["required_skills"]
    req_patterns = compile_skill_patterns(req_skills)

    rows = []
    for idx_r, (txt, pred_cat, cos_val) in enumerate(zip(texts, pred_cats, cos_scores)):
        matched = extract_skills(txt, req_patterns)
        missing = [sk for sk in req_skills if sk not in set(matched)]
        skill_ratio = (len(matched) / len(req_skills)) if req_skills else 0.0
        fit = COSINE_WEIGHT * float(cos_val) + SKILL_WEIGHT * skill_ratio

        rows.append(
            {
                "resume_id": int(df["resume_id"].iloc[idx_r]) if "resume_id" in df.columns else idx_r + 1,
                "true_category": str(df["category"].iloc[idx_r]) if "category" in df.columns else "",
                "predicted_category": pred_cat,
                "fit_score": round(fit, 4),
                "cosine_similarity": round(float(cos_val), 4),
                "skill_match_pct": round(skill_ratio * 100.0, 2),
                "matched_skills": ", ".join(matched),
                "missing_skills": ", ".join(missing),
            }
        )

    ranked = (
        pd.DataFrame(rows)
        .sort_values(by=["fit_score", "cosine_similarity", "resume_id"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    if top_n is not None and top_n > 0:
        ranked = ranked.head(top_n).reset_index(drop=True)
    return ranked


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen and rank resumes against a sample JD.")
    parser.add_argument("--jd", type=str, required=True, help="Path to sample JD .txt file.")
    parser.add_argument("--text", nargs="?", const="", type=str, help="Single resume text to score.")
    parser.add_argument(
        "--resumes",
        type=str,
        default=str(DEFAULT_RESUMES_PATH),
        help="Path to anonymized resumes CSV.",
    )
    parser.add_argument("--top", type=int, default=10, help="Number of top candidates to output.")
    parser.add_argument("--out", type=str, help="Optional output CSV path for batch ranking.")
    parser.add_argument(
        "--all-rows",
        action="store_true",
        help="Rank all rows in --resumes instead of filtering to the held-out test split.",
    )
    args = parser.parse_args()

    jd_path = Path(args.jd)
    if not jd_path.is_absolute():
        jd_path = PROJECT_ROOT / jd_path

    cat_model = load_category_model()

    if args.text is not None:
        jd_info = parse_jd_file(jd_path)
        result = score_resume(
            args.text,
            jd_info["jd_text"],
            jd_info["required_skills"],
            cat_model=cat_model,
        )
        print(json.dumps(result, indent=2))
        return

    res_path = Path(args.resumes)
    if not res_path.is_absolute():
        res_path = PROJECT_ROOT / res_path

    ranked_df = rank_candidates(
        jd_file=jd_path,
        resumes_csv=res_path,
        top_n=args.top,
        test_only=not args.all_rows,
        cat_model=cat_model,
    )
    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ranked_df.to_csv(out_path, index=False)
        print(f"Wrote {len(ranked_df)} ranked candidates to {out_path.name}")
    else:
        print(ranked_df.to_string(index=False))


if __name__ == "__main__":
    main()
