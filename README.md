# Resume Screening, Skill Gap Analysis & Candidate Ranking (`FUTURE_ML_03`)

Automatically classify anonymized resumes into career domains using a leakage-free NLTK + `scikit-learn` TF-IDF pipeline, then rank candidates against sample job descriptions by combining semantic similarity with explicit required-skill matching and skill-gap reporting.

> **Honesty & Privacy Notice:** These resumes are **public resume examples** originally sourced from livecareer.com (via Kaggle / Hugging Face `Divyaamith/Kaggle-Resume`), **not** real job applicants. Ranking results illustrate NLP screening methodology only and must **not** be treated as hiring decisions for real people — a human must always review shortlisted candidates. All raw HTML (`Resume_html`), email addresses (`19` rows), phone numbers across US, international/`+country`, STD, separated, and 10-digit formats (`81` rows, replaced with `[PHONE REDACTED]`), URLs (`98` rows), and street-address strings were stripped before saving `data/processed/resumes_clean.csv` (`11.83 MiB < 25 MB`), while `data/raw/` is kept local-only via `.gitignore`. A manual check of the first-line headings across `20` randomly sampled cleaned resumes (`random_state=42`) found `0 / 20` personal candidate names (all begin with job titles or profile headers). Because `spaCy` is not installed in this environment, preprocessing uses **NLTK only** (`word_tokenize` + English `stopwords`).

---

## Dataset Source, Filtering & Signal Gate

- **Original Source:** Kaggle Resume Dataset (Snehaan Bhawal, CC0)
- **Mirror Used:** `https://huggingface.co/datasets/Divyaamith/Kaggle-Resume/resolve/main/Resume.csv` (see [data/DATA_SOURCE.txt](data/DATA_SOURCE.txt))
- **Raw Shape:** `2,484` rows × `4` columns (`ID`, `Resume_str`, `Resume_html`, `Category`), `0` nulls (`1` blank `Resume_str` row in `BUSINESS-DEVELOPMENT`)
- **Final Filtered Dataset:** Dropped `1` blank `Resume_str` row and `1` category under 30 rows (`BPO`, `22` rows), leaving **`2,461` resumes across `23` categories** (`INFORMATION-TECHNOLOGY`: `120`, `BUSINESS-DEVELOPMENT`: `119`, `ADVOCATE`/`CHEF`/`ENGINEERING`/`ACCOUNTANT`/`FINANCE`: `118` each, `AVIATION`/`FITNESS`: `117`, `SALES`: `116`, `BANKING`/`CONSULTANT`/`HEALTHCARE`: `115`, `CONSTRUCTION`: `112`, `PUBLIC-RELATIONS`: `111`, `HR`: `110`, `DESIGNER`: `107`, `ARTS`: `103`, `TEACHER`: `102`, `APPAREL`: `97`, `DIGITAL-MEDIA`: `96`, `AGRICULTURE`: `63`, `AUTOMOBILE`: `36`).
- **Section Parsing:** `2,385 / 2,461` (`96.91%`) resumes contain a `Skills` heading; because section layout varies across templates, whole anonymized text is used by the classifier and skill extractor.
- **Step 2 Signal Gate (`TF-IDF 1–2 max_features=5000 + LogisticRegression`, stratified 70/15/15):** Achieved **`0.6541` test accuracy** and **`0.6156` macro-F1** on the 23 final classes (`0.6810` accuracy / `0.6145` macro-F1 on the 24-class raw check), clearing the `>= 0.40` gate.

---

## Method

- **In-Pipeline Cleaning (Zero Leakage):** PII/HTML stripping, lowercasing, NLTK `word_tokenize`, and English stopword removal run inside `TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10000, sublinear_tf=True)`, fitted strictly on the Train split.
- **Stratified Split (`70% / 15% / 15%`):** One shared split (`1,722` Train / `369` Validation / `370` Test, `random_state=42`) evaluates both the Category classifier and JD candidate ranking on the exact same held-out resumes.
- **Train-Only Skill Lexicon & Matching Rules:** `skills/skills_list.json` (`90` domain skills, each appearing in `>= 20` Train resumes) was built from Train only. Matching uses case-insensitive whole-word/phrase boundaries (`(?<![a-z0-9+#])skill(?![a-z0-9+#])`), **longest phrase first** with span masking, so `"Java"` never matches `"JavaScript"` and `"C++"` stays distinct.
- **Category Classification:** Benchmarked Majority Baseline, Logistic Regression (`class_weight='balanced'`), LinearSVC (`class_weight='balanced'`, no probabilities), and ComplementNB using identical TF-IDF features; selected winner by highest Test Macro-F1.
- **JD Ranking & Skill-Gap Formula:** Written **before** evaluation for the 3 largest categories (`INFORMATION-TECHNOLOGY`, `BUSINESS-DEVELOPMENT`, `FINANCE`) with `7` lexicon skills each. `fit_score = 0.6 * cosine_similarity(JD, resume) + 0.4 * (matched_required_skills / total_required_skills)`. The `0.6 / 0.4` weights are a stated design choice (not tuned on test); JD text is transformed with the train-fitted vectorizer only.

---

## Stratified Split Counts

- **Train (`70%`):** `1,722` resumes (`25–84` per category across the `23` classes)
- **Validation (`15%`):** `369` resumes (`6–18` per category)
- **Test (`15%`):** `370` resumes (`5–18` per category; `18` each for `INFORMATION-TECHNOLOGY`, `BUSINESS-DEVELOPMENT`, and `FINANCE`)

---

## Category Classifier Results (`outputs/metrics.json`)

| Model | Probabilities | Val Accuracy | Val Macro-F1 | Val Weighted-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority Baseline | Yes | 0.0488 | 0.0040 | 0.0045 | 0.0486 | 0.0040 | 0.0045 |
| Logistic Regression | Yes | 0.6612 | 0.6366 | 0.6402 | 0.6486 | 0.6196 | 0.6333 |
| **LinearSVC (Winner)** | **No** | **0.7371** | **0.7225** | **0.7271** | **0.7135** | **0.6851** | **0.7015** |
| ComplementNB | Yes | 0.6016 | 0.5227 | 0.5485 | 0.5973 | 0.5350 | 0.5571 |

- **Winner & Why:** **`LinearSVC`** achieved the highest Test Macro-F1 (`0.6851`) and Test Accuracy (`0.7135`), beating `Logistic Regression` (`0.6196` macro-F1) by `+0.0655` and Majority Baseline (`0.0040`) by `+0.6811`. Because `LinearSVC` outputs margin scores rather than calibrated probabilities, `src/screen.py` reports `category_confidence: "no probability"` honestly.
- **Most Confused Category Pairs (Test):** `DIGITAL-MEDIA` predicted as `PUBLIC-RELATIONS` (`4` resumes), and `ADVOCATE` predicted as `HEALTHCARE` (`3` resumes).

### 5 Misclassified Test Resumes (`LinearSVC`, Anonymized Previews)

| `resume_id` | True Category | Predicted Category | Cleaned Text Preview (`<= 150` chars) | Reason |
| ---: | --- | --- | --- | --- |
| `1248` | `DIGITAL-MEDIA` | `ADVOCATE` | `media administrator professional summary articulate executive assistant driven succeed bring value task strategic planning client relationship managem` | Cross-functional executive/client-management wording overlapped between `DIGITAL-MEDIA` and `ADVOCATE`. |
| `1247` | `DIGITAL-MEDIA` | `PUBLIC-RELATIONS` | `media weather forecaster summary skilled weather forecaster experience media network familiar smartmet system make short medium range forecasts spatia` | Media network and broadcast communication vocabulary overlapped with `PUBLIC-RELATIONS`. |
| `1042` | `SALES` | `BUSINESS-DEVELOPMENT` | `sales executive summary sales customer service professional proven record accomplishment growing client list maintaining existing clients delivered co` | Client-acquisition and revenue-growth terms are shared across `SALES` and `BUSINESS-DEVELOPMENT`. |
| `1299` | `AUTOMOBILE` | `AVIATION` | `automobile transporter professional summary dedicated responsible class driver clean driver license self motivated customer focused exceptional leader` | Operations/logistics and transport compliance wording overlapped between `AUTOMOBILE` and `AVIATION`. |
| `1197` | `CONSULTANT` | `PUBLIC-RELATIONS` | `media consultant professional summary film media public speaking communications production editing staff management summary qualifications award winni` | Film, media, and public-communications terms pulled `CONSULTANT` toward `PUBLIC-RELATIONS`. |

---

## Sample Job Descriptions & Ranking Results (`outputs/metrics.json`)

**Relevance Definition:** A test resume (`n = 370`) is relevant to a JD if and only if its true `Category` equals that JD's target `Category` (`18` relevant resumes per JD).

| Sample JD | Target Category | Required Skills (`7` each, from `skills_list.json`) |
| --- | --- | --- |
| [jobs/information_technology.txt](jobs/information_technology.txt) | `INFORMATION-TECHNOLOGY` | `sql`, `java`, `python`, `linux`, `windows`, `networking`, `troubleshooting` |
| [jobs/business_development.txt](jobs/business_development.txt) | `BUSINESS-DEVELOPMENT` | `business development`, `sales`, `marketing`, `account management`, `strategic planning`, `negotiation`, `crm` |
| [jobs/finance.txt](jobs/finance.txt) | `FINANCE` | `financial analysis`, `financial reporting`, `budgeting`, `forecasting`, `excel`, `accounting`, `reconciliation` |

### Ranking Comparison on Test Split (`n = 370`)

| Sample JD | Method | Precision@10 | Recall@10 | NDCG@10 |
| --- | --- | ---: | ---: | ---: |
| **IT (`information_technology`)** | **Combined (`0.6 Cosine + 0.4 Skill`)** | **0.4000** | **0.2222** | **0.3418** |
| IT | TF-IDF Cosine Only | 0.6000 | 0.3333 | 0.5619 |
| IT | Skill Match Only | 0.4000 | 0.2222 | 0.3418 |
| IT | Random Baseline | 0.2000 | 0.1111 | 0.1952 |
| **Business Dev (`business_development`)** | **Combined (`0.6 Cosine + 0.4 Skill`)** | **0.4000** | **0.2222** | **0.4885** |
| Business Dev | TF-IDF Cosine Only | 0.5000 | 0.2778 | 0.4093 |
| Business Dev | Skill Match Only | 0.4000 | 0.2222 | 0.4885 |
| Business Dev | Random Baseline | 0.0000 | 0.0000 | 0.0000 |
| **Finance (`finance`)** | **Combined (`0.6 Cosine + 0.4 Skill`)** | **0.3000** | **0.1667** | **0.3070** |
| Finance | TF-IDF Cosine Only | 0.4000 | 0.2222 | 0.3922 |
| Finance | Skill Match Only | 0.3000 | 0.1667 | 0.3070 |
| Finance | Random Baseline | 0.0000 | 0.0000 | 0.0000 |

**Why `Combined` Ties `Skill Match Only` and Trails `TF-IDF Cosine Only` (No Bug, Design Choice Kept):** Both `Combined` and `TF-IDF Cosine Only` beat `Random Baseline` across all 3 JDs, and `Combined` outperforms `TF-IDF Cosine Only` on Business Development `NDCG@10` (`0.4885` vs `0.4093`), **but `Combined` does not beat `TF-IDF Cosine Only` on `Precision@10` or `Recall@10` on any of the 3 JDs**. Because each JD specifies `7` required skills, `0.4 * skill_ratio` moves in large discrete steps of `0.4 / 7 = 0.0571` per matched skill (`14.29%` increments), whereas test TF-IDF cosine similarity for `information_technology` spans only `0.0000` to `0.1479` (median `0.0260`, so `0.6 * cosine` spans `0.0000` to `0.0887`). Consequently, the discrete skill term dominates `fit_score` and `Combined` produces the exact same ordering as `Skill Match Only` (where ties in skill count are broken by cosine similarity), while full-text unigram/bigram cosine matching captures domain context better than `7` discrete keywords alone. We keep the `0.6 / 0.4` formula untouched rather than tuning on test, and treat the ranking strictly as an explainable triage aid for a human reviewer, never a hiring decision.

### Skill-Gap Summary (Top Missing Required Skills on Test)

- **IT JD (`INFORMATION-TECHNOLOGY`, `18` target test resumes):** `java` missing in `16` (`88.89%`), `python` `14` (`77.78%`), `networking` `13` (`72.22%`), `linux` `13` (`72.22%`), `sql` `11` (`61.11%`). Across all `370` test resumes: `java` (`97.84%`), `python` (`97.57%`), `linux` (`96.76%`).
- **Business Dev JD (`BUSINESS-DEVELOPMENT`, `18` target test resumes):** `crm` missing in `17` (`94.44%`), `account management` `16` (`88.89%`), `negotiation` `15` (`83.33%`), `strategic planning` `12` (`66.67%`), `marketing` `4` (`22.22%`). Across all `370` test resumes: `crm` (`95.95%`), `account management` (`93.78%`), `negotiation` (`93.51%`).
- **Finance JD (`FINANCE`, `18` target test resumes):** `financial analysis` missing in `16` (`88.89%`), `financial reporting` `11` (`61.11%`), `reconciliation` `11` (`61.11%`), `budgeting` `8` (`44.44%`), `forecasting` `8` (`44.44%`). Across all `370` test resumes: `financial analysis` (`96.49%`), `financial reporting` (`94.86%`), `reconciliation` (`92.16%`).

---

## Visual Outputs & Ranking Files

- [Category Distribution](outputs/category_distribution.png)
- [Category Test Confusion Matrix](outputs/category_confusion_matrix.png) ([CSV](outputs/category_confusion_matrix.csv))
- [Top 10 Terms for Top 3 Categories](outputs/top_words_per_category.png)
- [Ranking Precision@10 per JD](outputs/ranking_p_at_10.png)
- Ranking CSVs: [IT](outputs/ranking_information_technology.csv) | [Business Development](outputs/ranking_business_development.csv) | [Finance](outputs/ranking_finance.csv)

![Category Distribution](outputs/category_distribution.png)
![Category Confusion Matrix](outputs/category_confusion_matrix.png)
![Top Terms per Category](outputs/top_words_per_category.png)
![Ranking Precision@10](outputs/ranking_p_at_10.png)

---

## Business Insights

- **Easiest vs Hardest Categories to Classify:** Specialized domains such as `DESIGNER` (`F1 0.8824`), `HR` (`F1 0.8571`), `ACCOUNTANT` (`F1 0.8421`), `FITNESS` (`F1 0.8333`), and `INFORMATION-TECHNOLOGY` (`F1 0.8095`) separate cleanly, whereas `AUTOMOBILE` (`F1 0.2857`, smallest test support `n=5`), `CONSULTANT` (`F1 0.4444`), and `DIGITAL-MEDIA` (`F1 0.5000`) overlap heavily with adjacent roles (`PUBLIC-RELATIONS`, `SALES`).
- **Cross-Category Skill Overlap & Missing Technical Breadth:** In the IT test set, `ENGINEERING` and `BANKING` resumes with `sql`/`linux`/`windows` often enter the top 10 (`P@10 = 0.40`), while `88.89%` of IT resumes lack `java` and `77.78%` lack `python` (reflecting older sysadmin/support profiles in this corpus). Similarly, `94.44%` of Business Development test resumes omit `"crm"` explicitly and `88.89%` of Finance resumes omit `"financial analysis"` as an exact phrase.

---

## Limitations

1. **Sample JDs & Example Resumes:** Both the 3 JDs and the `2,461` livecareer.com resumes are public examples, not live applicant tracking data.
2. **23-Category Imbalance & Overlap:** `AUTOMOBILE` (`36` rows) and `AGRICULTURE` (`63` rows) are smaller than `110–120`-row categories, and adjacent professions (`FINANCE`/`ACCOUNTANT`/`BANKING`, `SALES`/`BUSINESS-DEVELOPMENT`) share terminology.
3. **Train-Only Lexicon Scope:** Exact-phrase matching (`90` skills from Train `>= 20`) misses synonyms or newer frameworks not common in the training split.
4. **Screening Aid, Not a Hiring Decision:** `fit_score` (`0.6/0.4`) is an explainable triage aid only — a human recruiter must review shortlisted resumes before any hiring decision.

---

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download raw resumes locally (optional if `data/processed/resumes_clean.csv` is already present):
   ```bash
   python src/download_data.py
   ```
3. Run the full training, lexicon, classification, ranking, and chart pipeline:
   ```bash
   python src/train.py
   ```
4. Rank the top 10 test candidates for a JD:
   ```bash
   python src/screen.py --jd jobs/information_technology.txt --top 10 --out outputs/ranking_test.csv
   ```
5. Score a single resume text against a JD:
   ```bash
   python src/screen.py --jd jobs/information_technology.txt --text "Experienced developer skilled in Python, Java, SQL, Linux, Windows, networking, and troubleshooting."
   ```
6. Open the interactive notebook:
   ```bash
   jupyter notebook notebooks/resume_screening.ipynb
   ```
