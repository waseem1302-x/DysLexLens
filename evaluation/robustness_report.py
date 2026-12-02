"""Repeatable checks for the repository's recorded robustness measurements.

This harness turns a one-off observation into a repeatable regression check
that guards the system's weakest measured behaviour; it does NOT fix retrieval.

The thresholds are design choices, not paper facts: a keyword-perturbed Answer
Relevancy drop greater than 0.20 against the same-file original is a
regression, a follow-up Yes rate more than 0.20 below the main Yes rate is a
regression, and an original Answer Relevancy gap above 0.05 between the RAGAS
CSV and the variants CSV raises a cross-file flag.

The existing query robustness summary mixes sources from different runs: its
Original row matches the RAGAS CSV, while its Paraphrased and Keyword-perturbed
rows match the variants CSV. It is not a single-run comparison. This report
shows both original sets of means and compares variants within their own file.
"""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, replace
from fractions import Fraction


METRICS = (
    "Answer Relevancy",
    "Faithfulness",
    "Context Relevance",
    "Response Groundedness",
)
VARIANTS = ("original", "paraphrased", "keyword-perturbed")


@dataclass(frozen=True)
class RobustnessReport:
    """Computed measurements and threshold findings for the supplied files."""

    variant_means: dict
    ragas_means: dict
    accuracy_split: dict
    keyword_relevancy_drop: float
    followup_yes_rate_gap: float
    cross_file_relevancy_gap: float
    regressions: list
    cross_file_flag: bool


def _read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_variant_wordings(path):
    """Map each exact question wording to its base ID and variant."""
    columns = (("original_question", "original"),
               ("paraphrased_question", "paraphrased"),
               ("keyword_perturbed_question", "keyword-perturbed"))
    wordings = {}
    for row in _read_csv(path):
        for column, variant in columns:
            wording = row[column] or ""
            if not wording.strip():
                raise ValueError(
                    f"Blank {variant} wording for question {row['question_base_id']!r}")
            if wording in wordings:
                raise ValueError(f"Duplicate question wording: {wording!r}")
            wordings[wording] = (row["question_base_id"], variant)
    return wordings


def classify_rows(variant_rows, wordings):
    """Group sentence rows by the exact question wording's base ID and variant."""
    groups = defaultdict(list)
    for row in variant_rows:
        query = row["query"]
        try:
            key = wordings[query]
        except KeyError as error:
            raise ValueError(f"Unclassifiable query text: {query!r}") from error
        groups[key].append(row)
    return dict(groups)


def _exact_means(rows):
    rows = list(rows)
    result = {}
    for metric in METRICS:
        values = [Fraction(row[metric]) for row in rows if row[metric].strip()]
        result[metric] = (sum(values, Fraction()) / len(values) if values else None, len(values))
    return result


def _float_means(means):
    return {metric: (float(mean) if mean is not None else None, count)
            for metric, (mean, count) in means.items()}


def _variant_exact_means(groups):
    """Take one row per question group, after checking scores agree in it.

    Scores are constant within a question group on this data, so the first
    row stands for the group; if any metric differs between rows of the same
    group, or some rows are blank while others are scored, that assumption
    fails and the report must not silently pick one row.
    """
    by_variant = defaultdict(list)
    for (base, variant), rows in groups.items():
        for metric in METRICS:
            values = {Fraction(row[metric]) for row in rows if row[metric].strip()}
            blank = any(not row[metric].strip() for row in rows)
            if len(values) > 1 or (values and blank):
                raise ValueError(
                    f"Scores differ within question group {base!r} ({variant}), "
                    f"metric {metric!r}")
        by_variant[variant].append(rows[0])
    return {variant: _exact_means(rows) for variant, rows in by_variant.items()}


def variant_means(groups):
    """Calculate each metric once per question group, excluding blank scores."""
    return {variant: _float_means(means)
            for variant, means in _variant_exact_means(groups).items()}


def ragas_means(rows):
    """Calculate per-question RAGAS means, excluding blank scores."""
    return _float_means(_exact_means(rows))


def accuracy_split(audit_rows):
    """Count accuracy labels separately for main and follow-up responses."""
    split = {"main": Counter(), "followup": Counter()}
    for row in audit_rows:
        result_type = row["result_type"]
        if result_type not in split:
            raise ValueError(f"Unknown result type: {result_type!r}")
        label = row["accuracy_present_in_original_source"].strip()
        if label not in ("Yes", "Partial", "No"):
            raise ValueError(f"Unknown accuracy label: {label!r}")
        split[result_type][label] += 1
    return split


def check_thresholds(report):
    """Return findings for the two strictly greater than 0.20 regressions."""
    regressions = []
    if report.keyword_relevancy_drop > 0.20:
        regressions.append(
            f"Keyword-perturbed Answer Relevancy dropped by "
            f"{report.keyword_relevancy_drop:.3f} (threshold > 0.20)."
        )
    if report.followup_yes_rate_gap > 0.20:
        regressions.append(
            f"Follow-up Yes rate is lower by {report.followup_yes_rate_gap:.3f} "
            f"(threshold > 0.20)."
        )
    return regressions


def build_report(variants_path, wordings_path, ragas_path, audit_path):
    """Read the supplied CSVs and build a question-level robustness report."""
    wordings = load_variant_wordings(wordings_path)
    groups = classify_rows(_read_csv(variants_path), wordings)
    # Preserve exact decimal scores until after the threshold gaps are calculated.
    exact_variants = _variant_exact_means(groups)
    exact_ragas = _exact_means(_read_csv(ragas_path))
    variants = {variant: _float_means(means) for variant, means in exact_variants.items()}
    ragas = _float_means(exact_ragas)
    audit = accuracy_split(_read_csv(audit_path))

    for variant in VARIANTS:
        if variant not in exact_variants:
            raise ValueError(f"Missing variant in variants file: {variant!r}")
    original_relevancy = exact_variants["original"]["Answer Relevancy"][0]
    paraphrased_relevancy = exact_variants["paraphrased"]["Answer Relevancy"][0]
    keyword_relevancy = exact_variants["keyword-perturbed"]["Answer Relevancy"][0]
    ragas_relevancy = exact_ragas["Answer Relevancy"][0]
    if any(value is None for value in (original_relevancy, paraphrased_relevancy,
                                       keyword_relevancy, ragas_relevancy)):
        raise ValueError("Answer Relevancy needs at least one score in each compared source")
    main_total = sum(audit["main"].values())
    followup_total = sum(audit["followup"].values())
    if not main_total or not followup_total:
        raise ValueError("The audit needs both main and follow-up responses")

    keyword_drop = float(original_relevancy - keyword_relevancy)
    yes_rate_gap = float(Fraction(audit["main"]["Yes"], main_total)
                         - Fraction(audit["followup"]["Yes"], followup_total))
    exact_cross_file_gap = ragas_relevancy - original_relevancy
    cross_file_gap = float(exact_cross_file_gap)
    report = RobustnessReport(
        variant_means=variants,
        ragas_means=ragas,
        accuracy_split=audit,
        keyword_relevancy_drop=keyword_drop,
        followup_yes_rate_gap=yes_rate_gap,
        cross_file_relevancy_gap=cross_file_gap,
        regressions=[],
        cross_file_flag=abs(cross_file_gap) > 0.05,
    )
    return replace(report, regressions=check_thresholds(report))


def _format_mean(value):
    mean, count = value
    return f"{mean:.3f} (n={count})" if mean is not None else f"n/a (n={count})"


def render_text_summary(report):
    """Render measurements and findings without printing or writing files."""
    lines = []
    for variant in VARIANTS:
        metrics = "; ".join(
            f"{metric}: {_format_mean(report.variant_means[variant][metric])}"
            for metric in METRICS
        )
        lines.append(f"{variant} (variants file): {metrics}")

    for metric in METRICS:
        variants_value = _format_mean(report.variant_means["original"][metric])
        ragas_value = _format_mean(report.ragas_means[metric])
        lines.append(f"Original {metric}: variants file {variants_value}; RAGAS file {ragas_value}")

    lines.append(
        "Repository query robustness summary mixes runs: its Original row matches "
        "the RAGAS CSV, while its variant rows match the variants CSV; it is not "
        "a single-run comparison."
    )
    lines.append(
        f"Cross-file Answer Relevancy gap: {report.cross_file_relevancy_gap:.3f}; "
        f"flag: {report.cross_file_flag} (threshold > 0.05)."
    )
    lines.append(f"Keyword-perturbed Answer Relevancy drop: {report.keyword_relevancy_drop:.3f}.")
    for response_type in ("main", "followup"):
        counts = report.accuracy_split[response_type]
        total = sum(counts.values())
        lines.append(
            f"{response_type} accuracy: Yes {counts.get('Yes', 0)}, "
            f"Partial {counts.get('Partial', 0)}, No {counts.get('No', 0)} "
            f"(n={total}); Yes rate {counts.get('Yes', 0) / total:.3f}."
        )
    lines.append(f"Follow-up Yes rate gap: {report.followup_yes_rate_gap:.3f}.")
    lines.extend(f"Regression: {finding}" for finding in report.regressions)
    if not report.regressions:
        lines.append("Regressions: none.")
    return "\n".join(lines)
