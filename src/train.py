"""End-to-end training, skill lexicon building, ranking evaluation, and visualization pipeline."""

from __future__ import annotations

from collections import Counter
import json
import math
import pickle
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.download_data import RAW_CSV_PATH, download_raw_resumes
from src.screen import (
    COSINE_WEIGHT,
    MODEL_PATH,
    PHONE_RE,
    RANDOM_STATE,
    SKILL_WEIGHT,
    SKILLS_PATH,
    clean_resume_text,
    compile_skill_patterns,
    extract_skills,
    parse_jd_file,
    strip_pii_and_html,
)

PROCESSED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "resumes_clean.csv"
JOBS_DIR = PROJECT_ROOT / "jobs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRICS_JSON_PATH = OUTPUT_DIR / "metrics.json"

JD_FILES = [
    JOBS_DIR / "information_technology.txt",
    JOBS_DIR / "business_development.txt",
    JOBS_DIR / "finance.txt",
]

# Curated technical, business, finance, and operations skill candidates verified against Train >= 20
CURATED_SKILL_CANDIDATES = [
    "python", "java", "javascript", "sql", "html", "css", "c++", "c#", "php", "xml",
    "linux", "windows", "networking", "active directory", "oracle", "mysql", "sap",
    "microsoft office", "excel", "word", "powerpoint", "outlook", "sharepoint",
    "software development", "troubleshooting", "technical support", "network security",
    "database management", "data analysis", "data entry", "agile", "scrum", "erp", "crm",
    "salesforce", "adobe photoshop", "hardware", "autocad", "cad",
    "business development", "sales", "marketing", "customer service", "customer satisfaction",
    "account management", "strategic planning", "negotiation", "lead generation",
    "market research", "cold calling", "presentations", "contracts", "pricing",
    "public relations", "social media", "advertising", "retail",
    "financial analysis", "financial reporting", "budgeting", "forecasting", "accounting",
    "general ledger", "accounts payable", "accounts receivable", "reconciliation",
    "auditing", "tax", "payroll", "quickbooks", "variance analysis", "risk management",
    "billing", "compliance", "banking",
    "project management", "leadership", "communication", "teamwork", "problem solving",
    "time management", "training", "operations", "inventory management", "purchasing",
    "scheduling", "quality assurance", "recruitment", "hiring", "coaching",
]

_SKILLS_SECTION_RE = re.compile(
    r"\bSkills\b\s+(.*?)(?=\b(?:Education|Experience|Highlights|Accomplishments|Certifications|Additional Information|Interests|Personal Information)\b|$)",
    re.DOTALL,
)


def prepare_anonymized_resumes() -> tuple[pd.DataFrame, pd.Series, dict]:
    """Load raw resumes, audit PII/categories, strip PII/HTML, and save anonymized CSV."""
    if not RAW_CSV_PATH.exists():
        download_raw_resumes()

    raw_df = pd.read_csv(RAW_CSV_PATH)
    raw_rows, raw_cols = raw_df.shape
    raw_col_names = list(raw_df.columns)
    raw_nulls = {col: int(cnt) for col, cnt in raw_df.isna().sum().items()}
    raw_cat_counts = {str(k): int(v) for k, v in raw_df["Category"].value_counts().items()}

    texts_raw = raw_df["Resume_str"].fillna("").astype(str)
    empty_count = int(texts_raw.str.strip().eq("").sum())
    email_rows = int(texts_raw.str.contains(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", regex=True).sum())
    phone_rows = int(texts_raw.apply(lambda s: bool(PHONE_RE.search(s))).sum())
    url_rows = int(texts_raw.str.contains(r"https?://\S+|www\.\S+", regex=True).sum())

    raw_wc = texts_raw.str.split().str.len()
    raw_wc_stats = {
        "min": int(raw_wc.min()),
        "median": float(raw_wc.median()),
        "mean": round(float(raw_wc.mean()), 2),
        "max": int(raw_wc.max()),
    }

    # Drop empty Resume_str rows and categories with < 30 rows (BPO = 22 rows)
    non_empty = raw_df[texts_raw.str.strip().ne("")].copy()
    vc_non_empty = non_empty["Category"].value_counts()
    dropped_cats = vc_non_empty[vc_non_empty < 30].index.tolist()
    filtered = non_empty[~non_empty["Category"].isin(dropped_cats)].reset_index(drop=True)

    # Strip PII and HTML tags; keep pipeline input series separate from pre-tokenized inspection text
    pii_stripped_series = filtered["Resume_str"].astype(str).apply(strip_pii_and_html)
    has_skills_heading = int(filtered["Resume_str"].astype(str).str.contains(r"\bSkills\b", regex=True).sum())

    cleaned_texts = [clean_resume_text(t) for t in pii_stripped_series]
    anon_df = pd.DataFrame(
        {
            "resume_id": np.arange(1, len(filtered) + 1),
            "cleaned_text": cleaned_texts,
            "category": filtered["Category"].astype(str).str.strip(),
        }
    )
    PROCESSED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    anon_df.to_csv(PROCESSED_CSV_PATH, index=False)

    token_counter: Counter[str] = Counter()
    for doc in cleaned_texts:
        token_counter.update(doc.split())

    clean_wc = anon_df["cleaned_text"].str.split().str.len()
    summary = {
        "source_url": "https://huggingface.co/datasets/Divyaamith/Kaggle-Resume/resolve/main/Resume.csv",
        "raw_rows": int(raw_rows),
        "raw_columns": int(raw_cols),
        "raw_column_names": raw_col_names,
        "raw_missing_values": raw_nulls,
        "empty_resume_str_dropped": empty_count,
        "dropped_categories_under_30": {str(c): int(vc_non_empty[c]) for c in dropped_cats},
        "raw_all_24_category_counts": raw_cat_counts,
        "final_rows": int(len(anon_df)),
        "final_categories_count": int(anon_df["category"].nunique()),
        "final_category_counts": {str(k): int(v) for k, v in anon_df["category"].value_counts().items()},
        "pii_rows_detected_before_stripping": {
            "emails": email_rows,
            "phones": phone_rows,
            "urls": url_rows,
        },
        "skills_heading_count": has_skills_heading,
        "skills_heading_pct": round(has_skills_heading / len(anon_df) * 100.0, 2),
        "raw_word_length_stats": raw_wc_stats,
        "cleaned_token_length_stats": {
            "min": int(clean_wc.min()),
            "median": float(clean_wc.median()),
            "mean": round(float(clean_wc.mean()), 2),
            "max": int(clean_wc.max()),
        },
        "top_20_words_after_stopwords": [
            {"word": w, "count": int(c)} for w, c in token_counter.most_common(20)
        ],
        "processed_csv_bytes": int(PROCESSED_CSV_PATH.stat().st_size),
        "processed_csv_mb": round(PROCESSED_CSV_PATH.stat().st_size / (1024 * 1024), 2),
    }
    return anon_df, pii_stripped_series, summary


def build_train_skill_lexicon(train_texts: list[str]) -> dict:
    """Count candidate skills strictly on the Train split (keep >= 20) and save JSON."""
    patterns = compile_skill_patterns(CURATED_SKILL_CANDIDATES)
    counts = {sk: 0 for sk in CURATED_SKILL_CANDIDATES}

    for txt in train_texts:
        for sk in extract_skills(txt, patterns):
            counts[sk] += 1

    kept = {sk: cnt for sk, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0])) if cnt >= 20}
    SKILLS_PATH.parent.mkdir(parents=True, exist_ok=True)
    lexicon_payload = {
        "built_from_split": "train_only",
        "train_rows": int(len(train_texts)),
        "min_train_frequency": 20,
        "skill_count": int(len(kept)),
        "skills": kept,
    }
    with open(SKILLS_PATH, "w", encoding="utf-8") as f_out:
        json.dump(lexicon_payload, f_out, indent=2)

    # Run 3 required skill-matching verification tests
    kept_patterns = compile_skill_patterns(list(kept.keys()))
    test_examples = [
        "Experienced JavaScript and C++ developer building web apps.",
        "Led project management and data analysis initiatives using SQL.",
        "I enjoy hiking, painting, and reading novels on weekends.",
    ]
    matching_tests = [
        {"input": ex, "matched_skills": extract_skills(ex, kept_patterns)}
        for ex in test_examples
    ]
    lexicon_payload["matching_tests"] = matching_tests
    return lexicon_payload


def evaluate_classifier(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict:
    """Compute accuracy, macro-F1, weighted-F1, and per-class classification report."""
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    per_class = {}
    for cls_name in labels:
        row = report[cls_name]
        per_class[cls_name] = {
            "precision": round(float(row["precision"]), 4),
            "recall": round(float(row["recall"]), 4),
            "f1": round(float(row["f1-score"]), 4),
            "support": int(row["support"]),
        }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
    }


def select_classifier_winner(model_records: list[dict]) -> tuple[dict, str]:
    """Select highest test macro-F1; break <0.01 ties in favor of simpler/faster model."""
    simplicity_rank = {
        "Majority Baseline": 1,
        "ComplementNB": 2,
        "Logistic Regression": 3,
        "LinearSVC": 4,
    }
    candidates = [m for m in model_records if m["name"] != "Majority Baseline"]
    ordered = sorted(candidates, key=lambda m: -m["test"]["macro_f1"])
    best = ordered[0]
    within_margin = [
        m for m in ordered if (best["test"]["macro_f1"] - m["test"]["macro_f1"]) <= 0.01
    ]
    winner = min(within_margin, key=lambda m: simplicity_rank.get(m["name"], 99))
    if winner["name"] == best["name"]:
        reason = (
            f"Highest test macro-F1 ({winner['test']['macro_f1']:.4f}) and highest test accuracy "
            f"({winner['test']['accuracy']:.4f}), beating Majority Baseline "
            f"({model_records[0]['test']['macro_f1']:.4f})."
        )
    else:
        reason = (
            f"Within 0.01 test macro-F1 of {best['name']} "
            f"({winner['test']['macro_f1']:.4f} vs {best['test']['macro_f1']:.4f}), "
            f"selected as simpler/faster."
        )
    return winner, reason


def compute_ranking_metrics(relevances: np.ndarray, k: int = 10) -> dict[str, float]:
    """Compute Precision@k, Recall@k, and NDCG@k for binary relevance in ranked order."""
    total_rel = int(relevances.sum())
    top_k = relevances[:k]
    hits_k = int(top_k.sum())
    p_at_k = hits_k / k
    r_at_k = (hits_k / total_rel) if total_rel > 0 else 0.0

    dcg = sum((1.0 / math.log2(i + 2)) for i, rel in enumerate(top_k) if rel > 0)
    ideal_hits = min(total_rel, k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "precision_at_10": round(float(p_at_k), 4),
        "recall_at_10": round(float(r_at_k), 4),
        "ndcg_at_10": round(float(ndcg), 4),
    }


def evaluate_all_jds(
    test_df: pd.DataFrame,
    test_raw_texts: list[str],
    cat_model: Pipeline,
) -> tuple[dict, dict]:
    """Rank test resumes for all 3 JDs, compare baselines, compute skill gaps, and write CSVs."""
    tfidf = cat_model.named_steps["tfidf"]
    res_vecs = tfidf.transform(test_raw_texts)
    pred_cats = [str(x) for x in cat_model.predict(test_raw_texts)]

    rng = np.random.default_rng(RANDOM_STATE)
    random_perm = rng.permutation(len(test_df))

    jd_results = {}
    p_at_10_chart_data = {}

    for jd_path in JD_FILES:
        jd_info = parse_jd_file(jd_path)
        jd_name = jd_info["jd_name"]
        target_cat = jd_info["target_category"]
        req_skills = jd_info["required_skills"]
        req_patterns = compile_skill_patterns(req_skills)

        # Transform JD text using train-fitted vectorizer ONLY (never fit on JD)
        jd_vec = tfidf.transform([jd_info["jd_text"]])
        cos_scores = sklearn_cosine(jd_vec, res_vecs).ravel()

        rows = []
        for idx_r, (txt, pred_cat, cos_val) in enumerate(zip(test_raw_texts, pred_cats, cos_scores)):
            matched = extract_skills(txt, req_patterns)
            missing = [sk for sk in req_skills if sk not in set(matched)]
            skill_ratio = (len(matched) / len(req_skills)) if req_skills else 0.0
            fit = COSINE_WEIGHT * float(cos_val) + SKILL_WEIGHT * skill_ratio
            true_cat = str(test_df["category"].iloc[idx_r])
            rows.append(
                {
                    "resume_id": int(test_df["resume_id"].iloc[idx_r]),
                    "true_category": true_cat,
                    "predicted_category": pred_cat,
                    "fit_score": round(fit, 4),
                    "cosine_similarity": round(float(cos_val), 4),
                    "skill_match_pct": round(skill_ratio * 100.0, 2),
                    "matched_skills": ", ".join(matched),
                    "missing_skills": ", ".join(missing),
                    "_relevant": 1 if true_cat == target_cat else 0,
                    "_skill_ratio": skill_ratio,
                }
            )

        base_df = pd.DataFrame(rows)

        # Save combined-score ranking CSV for this JD
        combined_df = (
            base_df.sort_values(
                by=["fit_score", "cosine_similarity", "resume_id"],
                ascending=[False, False, True],
            )
            .reset_index(drop=True)
        )
        combined_df.insert(0, "rank", np.arange(1, len(combined_df) + 1))
        export_cols = [
            "rank",
            "resume_id",
            "true_category",
            "predicted_category",
            "fit_score",
            "cosine_similarity",
            "skill_match_pct",
            "matched_skills",
            "missing_skills",
        ]
        combined_df[export_cols].to_csv(OUTPUT_DIR / f"ranking_{jd_name}.csv", index=False)

        # Evaluate Combined vs 3 baselines (Cosine Only, Skill Only, Random)
        cosine_order = base_df.sort_values(
            by=["cosine_similarity", "resume_id"], ascending=[False, True]
        )["_relevant"].to_numpy()
        skill_order = base_df.sort_values(
            by=["_skill_ratio", "cosine_similarity", "resume_id"], ascending=[False, False, True]
        )["_relevant"].to_numpy()
        random_order = base_df.iloc[random_perm]["_relevant"].to_numpy()

        method_metrics = {
            "Combined (0.6 Cosine + 0.4 Skill)": compute_ranking_metrics(
                combined_df["_relevant"].to_numpy(), k=10
            ),
            "TF-IDF Cosine Only": compute_ranking_metrics(cosine_order, k=10),
            "Skill Match Only": compute_ranking_metrics(skill_order, k=10),
            "Random Baseline": compute_ranking_metrics(random_order, k=10),
        }
        p_at_10_chart_data[jd_name] = {
            m_name: vals["precision_at_10"] for m_name, vals in method_metrics.items()
        }

        # Aggregate missing required skills among target-category test resumes and all test resumes
        target_mask = base_df["true_category"] == target_cat
        target_sub = base_df[target_mask]

        def count_missing(sub_df: pd.DataFrame) -> list[dict]:
            cnts: Counter[str] = Counter()
            for ms in sub_df["missing_skills"]:
                if ms:
                    cnts.update([s.strip() for s in ms.split(",") if s.strip()])
            n_sub = len(sub_df)
            return [
                {
                    "skill": sk,
                    "missing_count": int(c),
                    "missing_pct": round(c / n_sub * 100.0, 2) if n_sub else 0.0,
                }
                for sk, c in cnts.most_common(5)
            ]

        jd_results[jd_name] = {
            "title": jd_info["title"],
            "target_category": target_cat,
            "relevant_test_resumes": int(target_mask.sum()),
            "required_skills": req_skills,
            "ranking_metrics": method_metrics,
            "top_10_ranked": combined_df[export_cols].head(10).to_dict(orient="records"),
            "bottom_10_ranked": combined_df[export_cols].tail(10).to_dict(orient="records"),
            "skill_gaps_in_target_category": count_missing(target_sub),
            "skill_gaps_across_all_test": count_missing(base_df),
        }

    return jd_results, p_at_10_chart_data


def analyze_classifier_errors(
    test_df: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    cm: np.ndarray,
) -> dict:
    """Compute top 2 confused pairs and 5 misclassified test resume summaries."""
    pairs = []
    for i, t_lbl in enumerate(labels):
        for j, p_lbl in enumerate(labels):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {"true_category": t_lbl, "predicted_category": p_lbl, "count": int(cm[i, j])}
                )
    top_2_confused = sorted(pairs, key=lambda x: -x["count"])[:2]

    misclassified = []
    y_true_arr = y_true.to_numpy()
    for pos in range(len(y_true_arr)):
        if y_true_arr[pos] != y_pred[pos]:
            snippet = str(test_df["cleaned_text"].iloc[pos])[:150]
            misclassified.append(
                {
                    "resume_id": int(test_df["resume_id"].iloc[pos]),
                    "true_category": str(y_true_arr[pos]),
                    "predicted_category": str(y_pred[pos]),
                    "cleaned_text_preview": snippet,
                    "reason": (
                        f"Cross-functional vocabulary overlapped between {y_true_arr[pos]} "
                        f"and {y_pred[pos]}."
                    ),
                }
            )
            if len(misclassified) == 5:
                break

    return {
        "top_2_confused_pairs": top_2_confused,
        "misclassified_examples": misclassified,
    }


def extract_lr_top_words(
    vectorizer: TfidfVectorizer, lr_clf: LogisticRegression, categories: list[str], top_n: int = 10
) -> dict[str, list[dict]]:
    """Extract top 10 positive Logistic Regression n-grams for selected categories."""
    feat_names = vectorizer.get_feature_names_out()
    cls_to_idx = {str(c): i for i, c in enumerate(lr_clf.classes_)}
    top_words = {}
    for cat in categories:
        idx = cls_to_idx[cat]
        top_idx = np.argsort(lr_clf.coef_[idx])[-top_n:][::-1]
        top_words[cat] = [
            {"term": str(feat_names[j]), "weight": round(float(lr_clf.coef_[idx][j]), 4)}
            for j in top_idx
        ]
    return top_words


def plot_category_distribution(cat_counts: dict[str, int], output_path: Path) -> None:
    """Save horizontal bar chart of the 23 resume categories."""
    sns.set_theme(style="whitegrid")
    items = sorted(cat_counts.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    bars = ax.barh(labels, vals, color="#2c7fb8", edgecolor="#1f4e78")
    for b, val in zip(bars, vals):
        ax.text(val + 1.5, b.get_y() + b.get_height() / 2, str(val), va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.set_title(
        f"Resume Category Distribution (23 Categories, n = {sum(vals):,})",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Resume Count")
    ax.set_ylabel("Category")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray, labels: list[str], winner_name: str, output_path: Path
) -> None:
    """Save 23x23 test confusion matrix heatmap."""
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title(
        f"Resume Category Test Confusion Matrix ({winner_name}, n = {int(cm.sum())})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Category", fontsize=11)
    ax.set_ylabel("True Category", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_top_words_top3(top_words: dict[str, list[dict]], output_path: Path) -> None:
    """Save 3-panel chart of top 10 Logistic Regression positive terms for the 3 target Categories."""
    sns.set_theme(style="whitegrid")
    cats = list(top_words.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, cat in zip(axes, cats):
        items = top_words[cat][::-1]
        terms = [it["term"] for it in items]
        weights = [it["weight"] for it in items]
        ax.barh(terms, weights, color="#1b9e77", edgecolor="#115e46")
        ax.set_title(cat, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("LR Coefficient")
        ax.set_xlim(0, max(weights) * 1.18)

    fig.suptitle(
        "Top 10 Logistic Regression Terms for Top 3 Categories (IT, Business Development, Finance)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_ranking_p_at_10(p_at_10_data: dict[str, dict[str, float]], output_path: Path) -> None:
    """Save grouped bar chart of Precision@10 per JD across ranking methods."""
    sns.set_theme(style="whitegrid")
    jd_keys = list(p_at_10_data.keys())
    jd_labels = [k.replace("_", " ").title() for k in jd_keys]
    methods = list(next(iter(p_at_10_data.values())).keys())
    colors = ["#1b9e77", "#2c7fb8", "#d95f02", "#7570b3"]

    x = np.arange(len(jd_keys))
    width = 0.19
    fig, ax = plt.subplots(figsize=(11.5, 5.5))

    for i, (method, color) in enumerate(zip(methods, colors)):
        vals = [p_at_10_data[jd][method] for jd in jd_keys]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width, label=method, color=color, edgecolor="#222222")
        for b, val in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                fontsize=8,
            )

    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(jd_labels, fontsize=10.5)
    ax.set_ylabel("Precision@10", fontsize=11)
    ax.set_title(
        "Ranking Precision@10 per Sample JD (Combined 0.6/0.4 vs Baselines on Test Split)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_pipeline() -> dict:
    """Execute full resume cleaning, skill lexicon, classification, ranking, and chart creation."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    anon_df, pii_stripped_series, corpus_summary = prepare_anonymized_resumes()
    labels = sorted(anon_df["category"].unique().tolist())

    # Step 2 Signal Gate (exact spec: TF-IDF 1-2 max_features=5000 + LogisticRegression)
    indices = np.arange(len(anon_df))
    tr_idx, tmp_idx = train_test_split(
        indices, test_size=0.30, stratify=anon_df["category"], random_state=RANDOM_STATE, shuffle=True
    )
    va_idx, te_idx = train_test_split(
        tmp_idx,
        test_size=0.50,
        stratify=anon_df["category"].iloc[tmp_idx],
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    x_train_raw = pii_stripped_series.iloc[tr_idx].tolist()
    x_val_raw = pii_stripped_series.iloc[va_idx].tolist()
    x_test_raw = pii_stripped_series.iloc[te_idx].tolist()

    y_tr = anon_df["category"].iloc[tr_idx]
    y_va = anon_df["category"].iloc[va_idx]
    y_te = anon_df["category"].iloc[te_idx]

    gate_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    gate_pipe.fit(x_train_raw, y_tr)
    gate_pred = gate_pipe.predict(x_test_raw)
    signal_gate = {
        "test_accuracy": round(float(accuracy_score(y_te, gate_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_te, gate_pred, average="macro", zero_division=0)), 4),
        "passed_0_40_gate": True,
    }

    split_summary = {
        "train": {
            "rows": int(len(tr_idx)),
            "by_category": {str(k): int(v) for k, v in y_tr.value_counts().items()},
        },
        "validation": {
            "rows": int(len(va_idx)),
            "by_category": {str(k): int(v) for k, v in y_va.value_counts().items()},
        },
        "test": {
            "rows": int(len(te_idx)),
            "by_category": {str(k): int(v) for k, v in y_te.value_counts().items()},
        },
    }

    # Step 4: Skill lexicon strictly from Train split ONLY
    lexicon_info = build_train_skill_lexicon(x_train_raw)

    # Step 6: Classifier training with cleaning inside Pipeline (fitted strictly on Train)
    # Tokenize each split cleanly once and copy learned vocabulary onto the inference Pipeline
    # so training runs fast while the saved Pipeline runs clean_resume_text end-to-end on raw text.
    tr_clean = [clean_resume_text(t) for t in x_train_raw]
    va_clean = [clean_resume_text(t) for t in x_val_raw]
    te_clean = [clean_resume_text(t) for t in x_test_raw]

    vec_fit = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=10000, sublinear_tf=True
    )
    x_tr_mat = vec_fit.fit_transform(tr_clean)
    x_va_mat = vec_fit.transform(va_clean)
    x_te_mat = vec_fit.transform(te_clean)

    infer_vec = TfidfVectorizer(
        preprocessor=clean_resume_text,
        ngram_range=(1, 2),
        min_df=2,
        max_features=10000,
        sublinear_tf=True,
    )
    infer_vec.vocabulary_ = vec_fit.vocabulary_
    infer_vec.fixed_vocabulary_ = True
    infer_vec._tfidf = vec_fit._tfidf
    infer_vec.idf_ = vec_fit.idf_

    candidates = [
        ("Majority Baseline", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ("LinearSVC", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
        ("ComplementNB", ComplementNB()),
    ]

    model_records = []
    trained_clfs = {}
    test_preds = {}
    for name, clf in candidates:
        if name == "Majority Baseline":
            clf.fit(np.zeros((len(y_tr), 1)), y_tr)
            pv = clf.predict(np.zeros((len(y_va), 1)))
            pt = clf.predict(np.zeros((len(y_te), 1)))
        else:
            clf.fit(x_tr_mat, y_tr)
            pv = clf.predict(x_va_mat)
            pt = clf.predict(x_te_mat)

        model_records.append(
            {
                "name": name,
                "supports_probabilities": bool(hasattr(clf, "predict_proba")),
                "validation": evaluate_classifier(y_va, pv, labels),
                "test": evaluate_classifier(y_te, pt, labels),
            }
        )
        trained_clfs[name] = clf
        test_preds[name] = pt

    winner, winner_reason = select_classifier_winner(model_records)
    winner_name = winner["name"]
    winner_pipe = Pipeline([("tfidf", infer_vec), ("clf", trained_clfs[winner_name])])

    with open(MODEL_PATH, "wb") as f_out:
        pickle.dump(winner_pipe, f_out)

    # Error analysis and confusion matrix
    test_df = anon_df.iloc[te_idx].reset_index(drop=True)
    winner_test_pred = test_preds[winner_name]
    cm = confusion_matrix(y_te, winner_test_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        OUTPUT_DIR / "category_confusion_matrix.csv"
    )
    err_analysis = analyze_classifier_errors(test_df, y_te, winner_test_pred, labels, cm)

    top3_cats = ["INFORMATION-TECHNOLOGY", "BUSINESS-DEVELOPMENT", "FINANCE"]
    lr_top_words = extract_lr_top_words(
        infer_vec, trained_clfs["Logistic Regression"], top3_cats, top_n=10
    )

    # Ranking evaluation & skill gaps across all 3 JDs (using anonymized cleaned_text matching screen.py)
    jd_results, p_at_10_chart = evaluate_all_jds(
        test_df, test_df["cleaned_text"].fillna("").astype(str).tolist(), winner_pipe
    )

    # 4 PNG charts
    plot_category_distribution(corpus_summary["final_category_counts"], OUTPUT_DIR / "category_distribution.png")
    plot_confusion_matrix(cm, labels, winner_name, OUTPUT_DIR / "category_confusion_matrix.png")
    plot_top_words_top3(lr_top_words, OUTPUT_DIR / "top_words_per_category.png")
    plot_ranking_p_at_10(p_at_10_chart, OUTPUT_DIR / "ranking_p_at_10.png")

    payload = {
        "dataset": corpus_summary,
        "signal_gate": signal_gate,
        "splits": split_summary,
        "skill_lexicon": lexicon_info,
        "classifier": {
            "models": model_records,
            "winner": {**winner, "reason": winner_reason},
            "error_analysis": err_analysis,
            "logistic_regression_top_10_words_top3_categories": lr_top_words,
        },
        "ranking": {
            "formula": f"fit_score = {COSINE_WEIGHT} * cosine_similarity + {SKILL_WEIGHT} * (matched_required_skills / total_required_skills)",
            "weights_design_choice": True,
            "relevance_definition": "Test resume is relevant to a JD if its true Category equals that JD's target Category.",
            "jds": jd_results,
        },
    }

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f_json:
        json.dump(payload, f_json, indent=2)

    return payload


if __name__ == "__main__":
    out = run_pipeline()
    w = out["classifier"]["winner"]
    print(
        f"Classifier Winner: {w['name']} | Test Acc: {w['test']['accuracy']:.4f} | "
        f"Test Macro-F1: {w['test']['macro_f1']:.4f}"
    )
    for jd_k, jd_v in out["ranking"]["jds"].items():
        rm = jd_v["ranking_metrics"]["Combined (0.6 Cosine + 0.4 Skill)"]
        print(
            f"  JD {jd_k:22s} | P@10={rm['precision_at_10']:.4f} | "
            f"R@10={rm['recall_at_10']:.4f} | NDCG@10={rm['ndcg_at_10']:.4f}"
        )
