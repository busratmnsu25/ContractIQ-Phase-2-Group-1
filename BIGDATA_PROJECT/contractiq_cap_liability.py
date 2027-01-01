"""
ContractIQ: Enterprise risk intelligence platform
Company: Tech Consulting company

Find Cap on Liability language in commercial contracts and review how much
money the business could lose if a contractor messes up.

The clause labels come from the Contract Understanding Atticus Dataset (CUAD) v1,
created by The Atticus Project and released under CC BY 4.0.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20
MIN_PARAGRAPH_CHARS = 40
TITLE = "ContractIQ: Enterprise risk intelligence platform"
COMPANY = "Tech Consulting company"

CAP_QUESTION = "Cap On Liability"

_REDACT_RE = re.compile(r"\[\s*\*+\s*\]|\*{2,}|_{2,}")
_DOLLAR_TOKEN_RE = re.compile(
    r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|thousand))?",
    re.IGNORECASE,
)
_PERCENT_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent)\b", re.IGNORECASE)
_NONWORD_RE = re.compile(r"[^a-z\s]+")
_SPACE_RE = re.compile(r"\s+")

_DOLLAR_RE = re.compile(
    r"\$\s?\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|\$\s?\d+(?:\.\d+)?\s*(?:million|billion|thousand)"
    r"|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*(?:u\.?s\.?\s*)?dollars?\b"
    r"|\b(?:usd|us\$)\s?\d[\d,]*(?:\.\d+)?\b",
    re.IGNORECASE,
)
_FEE_MULTIPLE_RE = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|\d+)\s*"
    r"(?:\(\s*\d+\s*\))?\s*(?:times|x)\s+(?:the\s+)?(?:aggregate\s+)?"
    r"(?:fees?|amounts?|charges?|payments?|consideration)\b",
    re.IGNORECASE,
)
_FEES_PAID_RE = re.compile(
    r"\b(?:fees?|amounts?|charges?|payments?|consideration)\b"
    r"(?:\s+\w+){0,5}\s+(?:paid|payable|received)\b",
    re.IGNORECASE,
)
_CONSEQUENTIAL_RE = re.compile(
    r"consequential|incidental damages|lost profits|loss of profits|"
    r"indirect damages|special damages|punitive damages",
    re.IGNORECASE,
)
_CLAIM_TIME_RE = re.compile(
    r"(?:claim|action|suit|proceeding).{0,80}?\b\d+\s*"
    r"(?:\(\s*\d+\s*\))?\s*(?:days?|months?|years?)\b"
    r"|\b\d+\s*(?:\(\s*\d+\s*\))?\s*(?:days?|months?|years?)\b"
    r".{0,50}?(?:claim|action|suit|proceeding)",
    re.IGNORECASE | re.DOTALL,
)
_CARVEOUT_PATTERNS = (
    ("confidentiality", re.compile(r"confidential", re.IGNORECASE)),
    (
        "intellectual property",
        re.compile(r"intellectual property|infring", re.IGNORECASE),
    ),
    ("gross negligence", re.compile(r"gross negligence", re.IGNORECASE)),
    (
        "willful misconduct",
        re.compile(r"willful misconduct|wilful misconduct", re.IGNORECASE),
    ),
    (
        "data protection",
        re.compile(r"data breach|personal data|data protection", re.IGNORECASE),
    ),
    (
        "bodily injury",
        re.compile(r"bodily injury|personal injury|\bdeath\b", re.IGNORECASE),
    ),
)
_KEYWORD_LIABILITY_RE = re.compile(r"\b(liability|liable)\b", re.IGNORECASE)
_KEYWORD_CAP_RE = re.compile(
    r"\b(exceed|limited|limitation|aggregate|consequential|cap)\b",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Normalize clause text before TF-IDF.

    Dollar amounts and redactions become stable tokens so the model learns the
    pattern of a cap instead of a specific number that appears in one contract.
    """
    text = str(text).lower()
    text = _REDACT_RE.sub(" redacted ", text)
    text = _DOLLAR_TOKEN_RE.sub(" dollar_amount ", text)
    text = _PERCENT_TOKEN_RE.sub(" percent_amount ", text)
    text = _NONWORD_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def norm_key(name: str) -> str:
    name = name.lower().strip()
    name = re.sub(r"\.pdf$", "", name)
    name = re.sub(r"[^a-z0-9]+", "", name)
    name = re.sub(r"pdf$", "", name)
    return name


def split_paragraphs(text: str, min_chars: int = MIN_PARAGRAPH_CHARS):
    """Split a contract on blank lines and keep character offsets."""
    regions = []
    cursor = 0
    for match in re.finditer(r"\n\s*\n", text):
        regions.append((cursor, match.start()))
        cursor = match.end()
    regions.append((cursor, len(text)))

    paragraphs = []
    for start, end in regions:
        raw = text[start:end]
        if not raw.strip():
            continue
        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        paragraph_start = start + lead
        paragraph_end = end - trail
        if paragraph_end - paragraph_start >= min_chars:
            paragraphs.append(
                (paragraph_start, paragraph_end, text[paragraph_start:paragraph_end])
            )
    return paragraphs


def _cap_answers(paragraph: dict):
    for qa in paragraph["qas"]:
        if CAP_QUESTION in qa["question"]:
            spans = []
            for answer in qa.get("answers") or []:
                start = int(answer["answer_start"])
                end = start + len(answer["text"])
                spans.append((start, end, answer["text"]))
            return spans
    return []


def load_master_labels(csv_path: Path) -> pd.DataFrame:
    master = pd.read_csv(csv_path)
    master["contract_key"] = master["Filename"].map(norm_key)
    keep = master[
        [
            "contract_key",
            "Filename",
            "Cap On Liability-Answer",
            "Uncapped Liability-Answer",
            "Cap On Liability",
            "Uncapped Liability",
        ]
    ].copy()
    keep = keep.rename(
        columns={
            "Cap On Liability-Answer": "annotated_cap",
            "Uncapped Liability-Answer": "annotated_uncapped",
            "Cap On Liability": "annotated_cap_text",
            "Uncapped Liability": "annotated_uncapped_text",
        }
    )
    return keep.drop_duplicates("contract_key")


def build_paragraph_table(json_path: Path, csv_path: Path) -> pd.DataFrame:
    with json_path.open(encoding="utf-8") as handle:
        cuad = json.load(handle)
    labels = load_master_labels(csv_path)
    label_by_key = labels.set_index("contract_key").to_dict(orient="index")

    rows = []
    for document in cuad["data"]:
        title = document["title"]
        context = document["paragraphs"][0]["context"]
        spans = _cap_answers(document["paragraphs"][0])
        annotated_text = "\n".join(text for _, _, text in spans)
        meta = label_by_key.get(norm_key(title), {})
        for start, end, paragraph in split_paragraphs(context):
            is_cap = any(not (span_end <= start or span_start >= end) for span_start, span_end, _ in spans)
            rows.append(
                {
                    "contract": title,
                    "contract_key": norm_key(title),
                    "paragraph_start": start,
                    "paragraph_end": end,
                    "text": paragraph,
                    "label": int(is_cap),
                    "annotated_cap": meta.get("annotated_cap", "Unknown"),
                    "annotated_uncapped": meta.get("annotated_uncapped", "Unknown"),
                    "annotated_cap_text": annotated_text,
                    "annotated_uncapped_text": meta.get("annotated_uncapped_text", ""),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No paragraphs were built from CUAD_v1.json.")
    return frame


def split_by_contract(frame: pd.DataFrame):
    contract_labels = (
        frame.groupby("contract", sort=False)["label"].max().astype(int)
    )
    rng = np.random.RandomState(RANDOM_STATE)
    train_ids = []
    test_ids = []
    for label in (0, 1):
        pool = contract_labels.index[contract_labels.to_numpy() == label].to_numpy()
        rng.shuffle(pool)
        n_test = max(1, int(round(len(pool) * TEST_SIZE)))
        test_ids.extend(pool[:n_test].tolist())
        train_ids.extend(pool[n_test:].tolist())
    train_set = set(train_ids)
    test_set = set(test_ids)
    train = frame[frame["contract"].isin(train_set)].reset_index(drop=True)
    test = frame[frame["contract"].isin(test_set)].reset_index(drop=True)
    return train, test


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=40000,
                    token_pattern=r"(?u)\b[a-z]{2,}\b",
                    dtype=np.float32,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_param_grid():
    """Compare linear and Naive Bayes models on the TF-IDF representation.

    Tree models are left out because a random forest densifies this matrix and
    does not fit the sparse text representation used here.
    """
    logistic = LogisticRegression(
        solver="liblinear",
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    svm = LinearSVC(
        class_weight="balanced",
        dual=True,
        max_iter=4000,
        random_state=RANDOM_STATE,
    )
    sgd_log = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        class_weight="balanced",
        max_iter=40,
        tol=1e-3,
        random_state=RANDOM_STATE,
    )
    sgd_hinge = SGDClassifier(
        loss="hinge",
        penalty="l2",
        class_weight="balanced",
        max_iter=40,
        tol=1e-3,
        random_state=RANDOM_STATE,
    )
    return [
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__min_df": [3, 5],
            "clf": [logistic],
            "clf__C": [0.1, 1.0, 10.0],
        },
        {
            "tfidf__ngram_range": [(1, 2)],
            "tfidf__min_df": [3, 5],
            "clf": [svm],
            "clf__C": [0.1, 1.0, 10.0],
        },
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__min_df": [3],
            "clf": [ComplementNB()],
            "clf__alpha": [0.1, 0.5, 1.0],
        },
        {
            "tfidf__ngram_range": [(1, 2)],
            "tfidf__min_df": [3],
            "clf": [sgd_log],
            "clf__alpha": [1e-5, 1e-4, 1e-3],
        },
        {
            "tfidf__ngram_range": [(1, 2)],
            "tfidf__min_df": [3],
            "clf": [sgd_hinge],
            "clf__alpha": [1e-5, 1e-4],
        },
    ]


def format_params(params: dict) -> str:
    parts = []
    for key, value in params.items():
        if key == "clf":
            parts.append(f"model={type(value).__name__}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def model_name(params: dict) -> str:
    clf = params["clf"]
    name = type(clf).__name__
    loss = getattr(clf, "loss", None)
    if name == "SGDClassifier" and loss:
        return f"SGDClassifier ({loss})"
    return name


def positive_scores(estimator, documents) -> np.ndarray:
    classifier = estimator.named_steps["clf"]
    if hasattr(classifier, "decision_function"):
        return np.asarray(estimator.decision_function(documents), dtype=float)
    probabilities = estimator.predict_proba(documents)
    return np.asarray(probabilities[:, 1], dtype=float)


def best_f1_threshold(y_true, scores) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.0
    precision = precision[:-1]
    recall = recall[:-1]
    f1 = np.zeros_like(thresholds, dtype=float)
    denom = precision + recall
    valid = denom > 0
    f1[valid] = 2 * precision[valid] * recall[valid] / denom[valid]
    return float(thresholds[int(np.argmax(f1))])


def binary_metrics(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="binary", zero_division=0
    )
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "aupr": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "support_positive": int(y_true.sum()),
        "support_negative": int((y_true == 0).sum()),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "prevalence": float(y_true.mean()),
    }


def contract_scores(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    scored = frame[["contract", "label"]].copy()
    scored["score"] = scores
    grouped = (
        scored.groupby("contract", sort=False)
        .agg(label=("label", "max"), score=("score", "max"), n_paragraphs=("label", "size"))
        .reset_index()
    )
    return grouped


def keyword_scores(texts: pd.Series) -> np.ndarray:
    scores = []
    for text in texts:
        liability = len(_KEYWORD_LIABILITY_RE.findall(text))
        cap_word = len(_KEYWORD_CAP_RE.findall(text))
        scores.append(float(liability * cap_word))
    return np.asarray(scores, dtype=float)


def top_features(estimator, limit: int = 20) -> list[tuple[str, float]]:
    vectorizer = estimator.named_steps["tfidf"]
    classifier = estimator.named_steps["clf"]
    names = np.asarray(vectorizer.get_feature_names_out())
    if hasattr(classifier, "coef_"):
        weights = np.asarray(classifier.coef_).ravel()
    elif hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    else:
        return []
    order = np.argsort(weights)[-limit:][::-1]
    return [(str(names[index]), float(weights[index])) for index in order]


def _unique(items: list[str]) -> list[str]:
    seen = []
    for item in items:
        cleaned = " ".join(item.split())
        if cleaned and cleaned.lower() not in {value.lower() for value in seen}:
            seen.append(cleaned)
    return seen


def review_exposure(clause_text: str) -> dict:
    """Read a retrieved clause for the money the business may not recover."""
    text = clause_text or ""
    dollars = _unique(_DOLLAR_RE.findall(text))
    fee_multiples = _unique(_FEE_MULTIPLE_RE.findall(text))
    fees_paid = bool(_FEES_PAID_RE.search(text))
    consequential = bool(_CONSEQUENTIAL_RE.search(text))
    claim_time = _unique(_CLAIM_TIME_RE.findall(text))
    carveouts = [name for name, pattern in _CARVEOUT_PATTERNS if pattern.search(text)]
    redacted = bool(_REDACT_RE.search(text))
    return {
        "dollar_amounts": dollars,
        "fee_multiples": fee_multiples,
        "fees_paid": fees_paid,
        "consequential_damages_limited": consequential,
        "claim_deadlines": claim_time[:3],
        "carveouts": carveouts,
        "amount_redacted": redacted and not dollars,
    }


def assign_risk(predicted: bool, exposure: dict) -> tuple[str, str]:
    """Explain retained loss for a tech consulting company.

    The business question is how much money the company could still lose when a
    contractor causes the damage. A cap limits what the contractor has to pay
    back, so the excess stays with the business.
    """
    dollars = exposure["dollar_amounts"]
    multiples = exposure["fee_multiples"]
    fees_paid = exposure["fees_paid"]
    consequential = exposure["consequential_damages_limited"]
    carveouts = exposure["carveouts"]
    deadlines = exposure["claim_deadlines"]
    has_ceiling = bool(dollars or multiples or fees_paid)

    if not predicted:
        summary = (
            "No Cap on Liability clause was identified. The contract does not "
            "state a maximum the contractor must pay if they mess up. The "
            "business can pursue the damages this contract still allows, but "
            "collection depends on the contractor's ability to pay, and any "
            "separate waiver of indirect damages would still block lost profits."
        )
        return "No cap located", summary

    ceiling_bits = []
    if dollars:
        ceiling_bits.append("a stated amount of " + "; ".join(dollars[:4]))
    if multiples:
        ceiling_bits.append("a multiple of fees (" + "; ".join(multiples[:3]) + ")")
    elif fees_paid:
        ceiling_bits.append("the fees paid under the contract")
    if not ceiling_bits and exposure["amount_redacted"]:
        ceiling_bits.append("a redacted amount that is not readable in the text")

    if has_ceiling:
        ceiling = " and ".join(ceiling_bits)
        summary = (
            f"A Cap on Liability was found. If the contractor messes up, "
            f"recovery from the contractor is limited to {ceiling}. "
            f"Any larger loss stays with the business."
        )
        if consequential:
            summary += (
                " The clause also limits consequential, indirect, special, or "
                "lost-profit damages, so those losses are not recoverable even "
                "when they are below a dollar ceiling."
            )
        if carveouts:
            summary += (
                " The cap has carve-outs for "
                + ", ".join(carveouts)
                + ". A contractor mistake in one of those categories may sit "
                "outside the cap, which changes how much the business can recover."
            )
        if deadlines:
            summary += (
                " The clause also sets a claim deadline ("
                + deadlines[0]
                + "), so a loss raised too late may not be recoverable."
            )
        serious = {"confidentiality", "intellectual property", "data protection", "gross negligence"}
        tight_cap = (fees_paid or multiples) and consequential and not (set(carveouts) & serious)
        if tight_cap:
            level = "High retained loss"
            summary += (
                " Risk factor: high. A tech consulting engagement can lose more "
                "than the fees if delivery fails, and this cap leaves that excess, "
                "including lost profits, with the business."
            )
        elif dollars:
            level = "Dollar cap"
        elif fees_paid or multiples:
            level = "Fee-based cap"
        else:
            level = "Cap found, ceiling not quantified"
        return level, summary

    if consequential or deadlines:
        summary = (
            "Cap language was found, but it does not state a dollar or fee ceiling. "
        )
        if consequential:
            summary += (
                "It limits consequential, indirect, or lost-profit damages. Direct "
                "damage from a contractor mistake may still be open-ended, while "
                "lost client revenue is not recoverable. "
            )
        if deadlines:
            summary += f"A claim deadline is present ({deadlines[0]}). "
        if carveouts:
            summary += "Carve-outs apply to " + ", ".join(carveouts) + ". "
        summary += (
            "Risk factor: the money at stake is not a fixed number. The business "
            "can still face a large direct loss, and it cannot count on recovering "
            "indirect losses from the contractor."
        )
        return "Damages-type limit only", summary.strip()

    summary = (
        "A Cap on Liability clause was found, but the text does not state a "
        "readable dollar amount, fee multiple, or damages waiver. Counsel needs "
        "to read the flagged clause before the contractor starts, because the "
        "ceiling on what the business can recover is not quantified."
    )
    return "Cap found, ceiling not quantified", summary


def plot_pr_curve(y_true, scores, baseline: float, title: str, path: Path):
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    axis.plot(recall, precision, color="#0f4c5c", linewidth=2.2, label=f"Selected model (AUPR = {ap:.3f})")
    axis.hlines(
        baseline,
        0,
        1,
        colors="#c1121f",
        linestyles="--",
        linewidth=1.4,
        label=f"Positive prevalence ({baseline:.3f})",
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(title)
    axis.legend(loc="upper right", frameon=False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def build_contract_reviews(test: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    scored = test.copy()
    scored["score"] = scores
    scored["predicted_paragraph"] = scored["score"] >= threshold
    reviews = []
    for contract, group in scored.groupby("contract", sort=False):
        flagged = group[group["predicted_paragraph"]].sort_values("score", ascending=False)
        source = flagged if not flagged.empty else group.nlargest(1, "score")
        clause = "\n\n".join(source["text"].head(3).tolist())
        exposure = review_exposure(clause if not flagged.empty else "")
        predicted = bool(group["predicted_paragraph"].any())
        level, summary = assign_risk(predicted, exposure)
        if not predicted:
            exposure = review_exposure("")
        uncapped = str(group["annotated_uncapped"].iloc[0]).strip()
        if uncapped.lower() == "yes":
            summary += (
                " CUAD also annotates uncapped liability for at least one kind of "
                "breach. That can mean a confidentiality, IP, or similar mistake "
                "is not limited by the cap. Check which party carries that "
                "uncapped duty: if it is the contractor, the business may recover "
                "more; if it is the consulting company, the business itself can "
                "face an unlimited claim."
            )
        reviews.append(
            {
                "contract": contract,
                "annotated_cap": group["annotated_cap"].iloc[0],
                "annotated_uncapped": uncapped,
                "predicted_cap": predicted,
                "contract_score": float(group["score"].max()),
                "n_flagged_paragraphs": int(flagged.shape[0]),
                "risk_level": level,
                "dollar_amounts": "; ".join(exposure["dollar_amounts"]),
                "fee_multiples": "; ".join(exposure["fee_multiples"]),
                "fees_paid_cap": bool(exposure["fees_paid"]) and predicted,
                "consequential_damages_limited": bool(exposure["consequential_damages_limited"]) and predicted,
                "carveouts": "; ".join(exposure["carveouts"]),
                "claim_deadlines": "; ".join(exposure["claim_deadlines"]),
                "risk_summary": summary,
                "flagged_clause": " ".join(clause.split())[:1200],
            }
        )
    return pd.DataFrame(reviews)


def dataframe_to_grid_table(search: GridSearchCV) -> pd.DataFrame:
    rows = []
    means = search.cv_results_["mean_test_score"]
    stds = search.cv_results_["std_test_score"]
    for params, mean_score, std_score in zip(search.cv_results_["params"], means, stds):
        rows.append(
            {
                "model": model_name(params),
                "mean_cv_aupr": float(mean_score),
                "std_cv_aupr": float(std_score),
                "params": format_params(params),
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["mean_cv_aupr", "model"], ascending=[False, True]
    )
    return table.reset_index(drop=True)


def best_by_family(grid_table: pd.DataFrame) -> pd.DataFrame:
    return (
        grid_table.sort_values("mean_cv_aupr", ascending=False)
        .groupby("model", as_index=False)
        .first()
        .sort_values("mean_cv_aupr", ascending=False)
        .reset_index(drop=True)
    )


def write_report(path: Path, lines: list[str]):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def metric_block(title: str, metrics: dict) -> list[str]:
    return [
        title,
        f"  AUPR:      {metrics['aupr']:.4f}",
        f"  ROC-AUC:   {metrics['roc_auc']:.4f}",
        f"  Threshold: {metrics['threshold']:.4f} (chosen on training out-of-fold scores to maximize F1)",
        f"  Precision: {metrics['precision']:.4f}",
        f"  Recall:    {metrics['recall']:.4f}",
        f"  F1:        {metrics['f1']:.4f}",
        f"  Positive support: {metrics['support_positive']}",
        f"  Negative support: {metrics['support_negative']}",
        f"  Confusion matrix [tn fp; fn tp]: [{metrics['tn']} {metrics['fp']}; {metrics['fn']} {metrics['tp']}]",
        f"  Prevalence baseline AUPR: {metrics['prevalence']:.4f}",
    ]


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    json_path = DATA_DIR / "CUAD_v1.json"
    csv_path = DATA_DIR / "master_clauses.csv"
    if not json_path.exists() or not csv_path.exists():
        raise FileNotFoundError(
            "Expected data/CUAD_v1.json and data/master_clauses.csv in the project folder."
        )

    print("Loading CUAD contracts and building Cap on Liability paragraphs...")
    paragraphs = build_paragraph_table(json_path, csv_path)
    paragraphs["text_clean"] = paragraphs["text"].map(clean_text)
    paragraphs = paragraphs[paragraphs["text_clean"].str.len() > 0].reset_index(drop=True)
    train, test = split_by_contract(paragraphs)

    print(
        f"Paragraphs: {len(paragraphs):,} | positive rate: {paragraphs['label'].mean():.4f} | "
        f"train contracts: {train['contract'].nunique()} | test contracts: {test['contract'].nunique()}"
    )

    x_train = train["text_clean"].tolist()
    y_train = train["label"].to_numpy()
    groups_train = train["contract"].to_numpy()
    x_test = test["text_clean"].tolist()
    y_test = test["label"].to_numpy()

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=build_param_grid(),
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        refit=True,
        verbose=1,
        error_score="raise",
    )
    print("Running grid search. Selection metric: mean cross-validated AUPR.")
    search.fit(x_train, y_train, groups=groups_train)

    grid_table = dataframe_to_grid_table(search)
    family_table = best_by_family(grid_table)
    best = search.best_estimator_
    best_params = format_params(search.best_params_)
    best_model = model_name(search.best_params_)
    print(f"Selected {best_model} with CV AUPR {search.best_score_:.4f}")

    score_method = (
        "decision_function"
        if hasattr(best.named_steps["clf"], "decision_function")
        else "predict_proba"
    )
    print("Tuning the decision threshold on out-of-fold training scores...")
    oof_scores = cross_val_predict(
        best,
        x_train,
        y_train,
        cv=cv,
        groups=groups_train,
        method=score_method,
        n_jobs=1,
    )
    if score_method == "predict_proba":
        oof_scores = oof_scores[:, 1]
    paragraph_threshold = best_f1_threshold(y_train, oof_scores)

    oof_contracts = contract_scores(train, oof_scores)
    contract_threshold = best_f1_threshold(
        oof_contracts["label"].to_numpy(), oof_contracts["score"].to_numpy()
    )

    test_scores = positive_scores(best, x_test)
    paragraph_metrics = binary_metrics(y_test, test_scores, paragraph_threshold)
    test_contracts = contract_scores(test, test_scores)
    contract_metrics = binary_metrics(
        test_contracts["label"].to_numpy(),
        test_contracts["score"].to_numpy(),
        contract_threshold,
    )
    keyword = keyword_scores(test["text"])
    keyword_aupr = float(average_precision_score(y_test, keyword))

    features = top_features(best, limit=20)
    reviews = build_contract_reviews(test, test_scores, paragraph_threshold)
    risk_counts = reviews["risk_level"].value_counts()

    model_path = MODEL_DIR / "contractiq_cap_liability.joblib"
    joblib.dump(
        {
            "model": best,
            "paragraph_threshold": paragraph_threshold,
            "contract_threshold": contract_threshold,
            "best_params": search.best_params_,
            "cv_aupr": float(search.best_score_),
            "title": TITLE,
            "company": COMPANY,
        },
        model_path,
        compress=3,
    )

    grid_table.to_csv(REPORT_DIR / "grid_search_results.csv", index=False)
    reviews.sort_values(["risk_level", "contract_score"], ascending=[True, False]).to_csv(
        REPORT_DIR / "contract_risk_review.csv", index=False
    )
    plot_pr_curve(
        y_test,
        test_scores,
        paragraph_metrics["prevalence"],
        "ContractIQ paragraph PR curve: Cap on Liability",
        REPORT_DIR / "pr_curve_paragraph.png",
    )
    plot_pr_curve(
        test_contracts["label"].to_numpy(),
        test_contracts["score"].to_numpy(),
        contract_metrics["prevalence"],
        "ContractIQ contract PR curve: Cap on Liability",
        REPORT_DIR / "pr_curve_contract.png",
    )

    metrics_payload = {
        "title": TITLE,
        "company": COMPANY,
        "selected_model": best_model,
        "selected_params": best_params,
        "cv_aupr": float(search.best_score_),
        "paragraph_test": paragraph_metrics,
        "contract_test": contract_metrics,
        "keyword_baseline_aupr": keyword_aupr,
        "top_features": features,
        "risk_level_counts": risk_counts.to_dict(),
    }
    (REPORT_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    lines = [
        TITLE,
        f"Company: {COMPANY}",
        "",
        "Question",
        "  Cap on Liability: how much money could the business lose if a contractor messes up?",
        "",
        "Dataset",
        "  Contract Understanding Atticus Dataset (CUAD) v1, The Atticus Project, CC BY 4.0.",
        "  510 commercial contracts. The training target is the attorney label for Cap on Liability.",
        f"  Paragraphs: {len(paragraphs):,}. Positive paragraphs: {int(paragraphs['label'].sum()):,} "
        f"({paragraphs['label'].mean():.2%}).",
        f"  Contracts with a cap: {int((paragraphs.groupby('contract')['label'].max() == 1).sum())} of "
        f"{paragraphs['contract'].nunique()}.",
        f"  Train paragraphs: {len(train):,} across {train['contract'].nunique()} contracts.",
        f"  Test paragraphs: {len(test):,} across {test['contract'].nunique()} contracts.",
        "  The split is by contract, so paragraphs from the same agreement stay on one side.",
        "",
        "Preprocessing",
        "  Contracts are split into paragraphs on blank lines, keeping offsets.",
        "  A paragraph is positive when it overlaps an attorney-labeled Cap on Liability span.",
        "  Text is lowercased. Redactions, dollar amounts, and percents are normalized to tokens.",
        "  Features are TF-IDF word and bigram weights. English stop words are kept because",
        "  negation in phrases such as 'shall not exceed' is part of the signal.",
        "",
        "Model selection",
        "  Grid search over logistic regression, linear SVM, complement Naive Bayes,",
        "  and linear SGD (log loss and hinge). Scoring metric: average precision (AUPR).",
        "  Cross-validation: 3-fold StratifiedGroupKFold grouped by contract.",
        f"  Candidates evaluated: {len(grid_table)}.",
        f"  Selected model: {best_model}",
        f"  Selected parameters: {best_params}",
        f"  Cross-validated AUPR: {search.best_score_:.4f}",
        "",
        "Best AUPR inside each model family (cross-validation)",
    ]
    for row in family_table.itertuples(index=False):
        lines.append(f"  {row.model}: {row.mean_cv_aupr:.4f} (+/- {row.std_cv_aupr:.4f})")
    lines.extend(["", *metric_block("Held-out paragraph performance (finding the clause)", paragraph_metrics)])
    lines.append(
        f"  Keyword baseline AUPR (liability words x cap words): {keyword_aupr:.4f}"
    )
    lines.extend(
        ["", *metric_block("Held-out contract performance (does this agreement contain a cap?)", contract_metrics)]
    )
    lines.extend(
        [
            "",
            "Terms that push a paragraph toward Cap on Liability",
        ]
    )
    for term, weight in features:
        lines.append(f"  {term}: {weight:.4f}")

    lines.extend(
        [
            "",
            "Risk-factor review on the held-out contracts",
            "  Perspective: a tech consulting company reading a contractor agreement.",
            "  A cap limits what the contractor must pay. Money above that ceiling is a",
            "  loss the business keeps if the contractor messes up.",
            f"  Contracts reviewed: {len(reviews)}",
        ]
    )
    for level, count in risk_counts.items():
        lines.append(f"  {level}: {int(count)}")

    interesting = []
    for level in (
        "High retained loss",
        "Dollar cap",
        "Fee-based cap",
        "Damages-type limit only",
        "Cap found, ceiling not quantified",
        "No cap located",
    ):
        subset = reviews[reviews["risk_level"] == level].sort_values(
            "contract_score", ascending=False
        )
        interesting.extend(subset.head(2).to_dict(orient="records"))

    lines.append("")
    lines.append("Example reviews")
    if not interesting:
        lines.append("  No test contracts were available to review.")
    for record in interesting:
        lines.extend(
            [
                "",
                f"  Contract: {record['contract']}",
                f"  Model score: {record['contract_score']:.3f}",
                f"  Predicted cap: {'yes' if record['predicted_cap'] else 'no'}",
                f"  Attorney cap label: {record['annotated_cap']}",
                f"  Attorney uncapped-liability label: {record['annotated_uncapped']}",
                f"  Risk level: {record['risk_level']}",
                f"  Review: {record['risk_summary']}",
                f"  {'Flagged clause' if record['predicted_cap'] else 'Closest paragraph'}: {record['flagged_clause'][:500]}",
            ]
        )

    lines.extend(
        [
            "",
            "Artifacts",
            f"  Model: {model_path}",
            f"  Grid search: {REPORT_DIR / 'grid_search_results.csv'}",
            f"  Contract risk review: {REPORT_DIR / 'contract_risk_review.csv'}",
            f"  Paragraph PR curve: {REPORT_DIR / 'pr_curve_paragraph.png'}",
            f"  Contract PR curve: {REPORT_DIR / 'pr_curve_contract.png'}",
            "",
            "This review is a contract-intelligence aid for a tech consulting company.",
            "It is not a legal opinion. A lawyer should confirm the party who carries",
            "the cap and any carve-outs before the business relies on the ceiling.",
        ]
    )
    report_path = REPORT_DIR / "ContractIQ_cap_liability_report.txt"
    write_report(report_path, lines)
    print("\n".join(lines))
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()
