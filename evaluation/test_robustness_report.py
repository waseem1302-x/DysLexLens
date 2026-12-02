"""Tests for the repository's repeatable robustness report."""

from collections import Counter
import csv
from dataclasses import FrozenInstanceError, replace
import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parent))

METRICS = (
    "Answer Relevancy",
    "Faithfulness",
    "Context Relevance",
    "Response Groundedness",
)
ROOT = Path(__file__).resolve().parent.parent
VARIANTS_PATH = ROOT / "evaluation/quantitative_query_robustness_assessment/query_robustness_all30_variants.csv"
WORDINGS_PATH = ROOT / "questions/query_robustness_variants.csv"
RAGAS_PATH = ROOT / "evaluation/quantitative_ragas_assessment/ragas_results_main_and_followups.csv"
AUDIT_PATH = ROOT / "evaluation/qualitative_audit/human_audit_completed.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class RobustnessReportTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("robustness_report"),
            "the robustness report module must be available",
        )
        self.report = importlib.import_module("robustness_report")
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)

    def write_csv(self, name, columns, rows):
        path = self.directory / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def fixture_paths(self, ragas_relevancy="0.55", original_relevancy="0.5",
                      keyword_relevancy="0.29"):
        wordings = self.write_csv(
            "wordings.csv",
            ["question_base_id", "original_question", "paraphrased_question",
             "keyword_perturbed_question"],
            [{"question_base_id": "Q1", "original_question": "Original?",
              "paraphrased_question": "Paraphrase?",
              "keyword_perturbed_question": "Keywords?"}],
        )
        variants = self.write_csv(
            "variants.csv", ["query", *METRICS],
            [
                {"query": "Original?", "Answer Relevancy": original_relevancy, "Faithfulness": "0.6",
                 "Context Relevance": "0.7", "Response Groundedness": "0.8"},
                {"query": "Paraphrase?", "Answer Relevancy": "0.4", "Faithfulness": "0.5",
                 "Context Relevance": "0.6", "Response Groundedness": "0.7"},
                {"query": "Keywords?", "Answer Relevancy": keyword_relevancy, "Faithfulness": "0.4",
                 "Context Relevance": "0.5", "Response Groundedness": "0.6"},
            ],
        )
        ragas = self.write_csv(
            "ragas.csv", METRICS,
            [{"Answer Relevancy": ragas_relevancy, "Faithfulness": "0.6",
              "Context Relevance": "0.7", "Response Groundedness": "0.8"}],
        )
        audit = self.write_csv(
            "audit.csv", ["result_type", "accuracy_present_in_original_source"],
            [{"result_type": "main", "accuracy_present_in_original_source": "Yes"},
             {"result_type": "followup", "accuracy_present_in_original_source": "No"}],
        )
        return variants, wordings, ragas, audit

    def two_question_paths(self, originals, keywords, ragas_scores):
        _, _, _, audit = self.fixture_paths()
        wording_rows = [
            {"question_base_id": f"Q{i}", "original_question": f"O{i}",
             "paraphrased_question": f"P{i}", "keyword_perturbed_question": f"K{i}"}
            for i in (1, 2)
        ]
        wordings = self.write_csv(
            "two_wordings.csv",
            ["question_base_id", "original_question", "paraphrased_question",
             "keyword_perturbed_question"], wording_rows,
        )
        def score_row(query, score):
            return {"query": query, "Answer Relevancy": score, "Faithfulness": "0.5",
                    "Context Relevance": "0.5", "Response Groundedness": "0.5"}
        rows = []
        for i in (1, 2):
            rows.extend([score_row(f"O{i}", originals[i - 1]),
                         score_row(f"P{i}", "0.5"), score_row(f"K{i}", keywords[i - 1])])
        variants = self.write_csv("two_variants.csv", ["query", *METRICS], rows)
        ragas = self.write_csv(
            "two_ragas.csv", METRICS,
            [{key: value for key, value in score_row("", score).items() if key != "query"}
             for score in ragas_scores],
        )
        return variants, wordings, ragas, audit

    def test_load_variant_wordings_maps_each_exact_question_text(self):
        path = self.fixture_paths()[1]
        self.assertEqual(
            self.report.load_variant_wordings(path),
            {"Original?": ("Q1", "original"),
             "Paraphrase?": ("Q1", "paraphrased"),
             "Keywords?": ("Q1", "keyword-perturbed")},
        )

    def test_load_variant_wordings_rejects_a_duplicate_wording(self):
        path = self.write_csv(
            "duplicate_wordings.csv",
            ["question_base_id", "original_question", "paraphrased_question",
             "keyword_perturbed_question"],
            [{"question_base_id": "Q1", "original_question": "Same?",
              "paraphrased_question": "P1?", "keyword_perturbed_question": "K1?"},
             {"question_base_id": "Q2", "original_question": "Same?",
              "paraphrased_question": "P2?", "keyword_perturbed_question": "K2?"}],
        )
        with self.assertRaises(ValueError):
            self.report.load_variant_wordings(path)

    def test_load_variant_wordings_rejects_a_blank_wording(self):
        path = self.write_csv(
            "blank_wordings.csv",
            ["question_base_id", "original_question", "paraphrased_question",
             "keyword_perturbed_question"],
            [{"question_base_id": "Q1", "original_question": "",
              "paraphrased_question": "P1?", "keyword_perturbed_question": "K1?"}],
        )
        with self.assertRaises(ValueError):
            self.report.load_variant_wordings(path)

    def test_classifies_each_wording_into_its_question_group(self):
        variants, wordings, _, _ = self.fixture_paths()
        rows = read_csv(variants)
        groups = self.report.classify_rows(rows, self.report.load_variant_wordings(wordings))
        self.assertEqual(groups, {("Q1", "original"): [rows[0]],
                                  ("Q1", "paraphrased"): [rows[1]],
                                  ("Q1", "keyword-perturbed"): [rows[2]]})

    def test_unclassifiable_query_raises_value_error(self):
        wordings = self.report.load_variant_wordings(self.fixture_paths()[1])
        with self.assertRaises(ValueError):
            self.report.classify_rows([{"query": "original?"}], wordings)

    def test_variant_means_weight_questions_once_not_sentences(self):
        path = self.write_csv("repeated.csv", METRICS, [
            {"Answer Relevancy": "0.2", "Faithfulness": "", "Context Relevance": "0.3",
             "Response Groundedness": "0.1"},
            {"Answer Relevancy": "0.8", "Faithfulness": "0.6", "Context Relevance": "0.7",
             "Response Groundedness": "0.9"},
        ])
        rows = read_csv(path)
        groups = {("Q1", "original"): [rows[0]] * 7,
                  ("Q2", "original"): [rows[1]]}
        means = self.report.variant_means(groups)["original"]
        self.assertEqual(means["Answer Relevancy"], (0.5, 2))
        self.assertEqual(means["Faithfulness"], (0.6, 1))
        self.assertEqual(means["Context Relevance"], (0.5, 2))
        self.assertEqual(means["Response Groundedness"], (0.5, 2))

    def test_variant_means_rejects_scores_that_differ_within_a_group(self):
        rows = read_csv(self.write_csv("differing.csv", METRICS, [
            {"Answer Relevancy": "0.9", "Faithfulness": "0.6", "Context Relevance": "0.7",
             "Response Groundedness": "0.8"},
            {"Answer Relevancy": "0.1", "Faithfulness": "0.6", "Context Relevance": "0.7",
             "Response Groundedness": "0.8"},
        ]))
        with self.assertRaises(ValueError):
            self.report.variant_means({("Q1", "original"): rows})

    def test_variant_means_rejects_a_group_with_mixed_blank_scores(self):
        rows = read_csv(self.write_csv("mixed_blank.csv", METRICS, [
            {"Answer Relevancy": "0.9", "Faithfulness": "0.6", "Context Relevance": "0.7",
             "Response Groundedness": "0.8"},
            {"Answer Relevancy": "", "Faithfulness": "0.6", "Context Relevance": "0.7",
             "Response Groundedness": "0.8"},
        ]))
        with self.assertRaises(ValueError):
            self.report.variant_means({("Q1", "original"): rows})

    def test_blank_values_are_skipped_in_ragas_means(self):
        path = self.write_csv(
            "ragas_blanks.csv", METRICS,
            [{"Answer Relevancy": "", "Faithfulness": "0.8", "Context Relevance": "0.0",
              "Response Groundedness": " "},
             {"Answer Relevancy": "0.4", "Faithfulness": "", "Context Relevance": "",
              "Response Groundedness": ""}],
        )
        means = self.report.ragas_means(read_csv(path))
        self.assertEqual(means["Answer Relevancy"], (0.4, 1))
        self.assertEqual(means["Faithfulness"], (0.8, 1))
        self.assertEqual(means["Context Relevance"], (0.0, 1))
        self.assertEqual(means["Response Groundedness"], (None, 0))

    def test_ragas_means_accepts_a_csv_iterator(self):
        path = self.fixture_paths()[2]
        with path.open(encoding="utf-8", newline="") as stream:
            means = self.report.ragas_means(csv.DictReader(stream))
        self.assertEqual(means["Answer Relevancy"], (0.55, 1))
        self.assertEqual(means["Faithfulness"], (0.6, 1))
        self.assertEqual(means["Context Relevance"], (0.7, 1))
        self.assertEqual(means["Response Groundedness"], (0.8, 1))

    def test_accuracy_split_counts_each_response_type_and_label(self):
        path = self.write_csv(
            "small_audit.csv", ["result_type", "accuracy_present_in_original_source"],
            [{"result_type": "main", "accuracy_present_in_original_source": "Yes"},
             {"result_type": "main", "accuracy_present_in_original_source": "Partial"},
             {"result_type": "followup", "accuracy_present_in_original_source": "Yes"},
             {"result_type": "followup", "accuracy_present_in_original_source": "No"},
             {"result_type": "followup", "accuracy_present_in_original_source": "No"}],
        )
        self.assertEqual(self.report.accuracy_split(read_csv(path)),
                         {"main": Counter({"Yes": 1, "Partial": 1}),
                          "followup": Counter({"Yes": 1, "No": 2})})

    def test_accuracy_split_rejects_an_unknown_label(self):
        path = self.write_csv(
            "bad_label_audit.csv", ["result_type", "accuracy_present_in_original_source"],
            [{"result_type": "main", "accuracy_present_in_original_source": "yes"},
             {"result_type": "main", "accuracy_present_in_original_source": "Yes"}],
        )
        with self.assertRaises(ValueError):
            self.report.accuracy_split(read_csv(path))

    def test_accuracy_split_rejects_a_blank_label(self):
        path = self.write_csv(
            "blank_label_audit.csv", ["result_type", "accuracy_present_in_original_source"],
            [{"result_type": "main", "accuracy_present_in_original_source": " "}],
        )
        with self.assertRaises(ValueError):
            self.report.accuracy_split(read_csv(path))

    def test_keyword_threshold_is_strictly_greater_than_point_two(self):
        report = self.report.build_report(*self.fixture_paths())
        at_boundary = replace(report, keyword_relevancy_drop=0.20, followup_yes_rate_gap=0.20)
        self.assertEqual(self.report.check_thresholds(at_boundary), [])
        above = replace(at_boundary, keyword_relevancy_drop=0.21)
        regressions = self.report.check_thresholds(above)
        self.assertEqual(len(regressions), 1)
        self.assertIn("keyword", regressions[0].lower())

    def test_followup_threshold_is_strictly_greater_than_point_two(self):
        report = self.report.build_report(*self.fixture_paths())
        at_boundary = replace(report, keyword_relevancy_drop=0.20, followup_yes_rate_gap=0.20)
        self.assertEqual(self.report.check_thresholds(at_boundary), [])
        above = replace(at_boundary, followup_yes_rate_gap=0.21)
        regressions = self.report.check_thresholds(above)
        self.assertEqual(len(regressions), 1)
        self.assertIn("follow", regressions[0].lower())

    def test_negative_gaps_do_not_trigger_regressions(self):
        report = self.report.build_report(*self.fixture_paths())
        report = replace(report, keyword_relevancy_drop=-0.21, followup_yes_rate_gap=-0.21)
        self.assertEqual(self.report.check_thresholds(report), [])

    def test_computed_keyword_gap_at_boundary_does_not_fire(self):
        paths = self.fixture_paths(original_relevancy="0.8", keyword_relevancy="0.6")
        report = self.report.build_report(*paths)
        self.assertAlmostEqual(report.keyword_relevancy_drop, 0.20)
        self.assertFalse(any("keyword" in item.lower() for item in report.regressions))

    def test_mean_rounding_does_not_trigger_keyword_boundary(self):
        paths = self.two_question_paths(["0.2", "0.4"], ["0.0", "0.2"], ["0.3", "0.4"])
        report = self.report.build_report(*paths)
        self.assertAlmostEqual(report.keyword_relevancy_drop, 0.20)
        self.assertFalse(any("keyword" in item.lower() for item in report.regressions))

    def test_build_report_raises_when_a_variant_is_missing(self):
        _, wordings, ragas, audit = self.fixture_paths()
        variants = self.write_csv("missing_variant.csv", ["query", *METRICS], [
            {"query": "Original?", "Answer Relevancy": "0.5", "Faithfulness": "0.6",
             "Context Relevance": "0.7", "Response Groundedness": "0.8"},
            {"query": "Keywords?", "Answer Relevancy": "0.29", "Faithfulness": "0.4",
             "Context Relevance": "0.5", "Response Groundedness": "0.6"},
        ])
        with self.assertRaises(ValueError):
            self.report.build_report(variants, wordings, ragas, audit)

    def test_build_report_raises_when_paraphrased_relevancy_is_blank(self):
        _, wordings, ragas, audit = self.fixture_paths()
        variants = self.write_csv("blank_paraphrased.csv", ["query", *METRICS], [
            {"query": "Original?", "Answer Relevancy": "0.5", "Faithfulness": "0.6",
             "Context Relevance": "0.7", "Response Groundedness": "0.8"},
            {"query": "Paraphrase?", "Answer Relevancy": "", "Faithfulness": "0.5",
             "Context Relevance": "0.6", "Response Groundedness": "0.7"},
            {"query": "Keywords?", "Answer Relevancy": "0.29", "Faithfulness": "0.4",
             "Context Relevance": "0.5", "Response Groundedness": "0.6"},
        ])
        with self.assertRaises(ValueError):
            self.report.build_report(variants, wordings, ragas, audit)

    def test_mean_rounding_does_not_trigger_cross_file_boundary(self):
        paths = self.two_question_paths(["0.0", "0.2"], ["0.0", "0.2"], ["0.1", "0.2"])
        report = self.report.build_report(*paths)
        self.assertAlmostEqual(report.cross_file_relevancy_gap, 0.05)
        self.assertFalse(report.cross_file_flag)

    def test_computed_followup_gap_at_boundary_does_not_fire(self):
        variants, wordings, ragas, _ = self.fixture_paths()
        rows = ([{"result_type": "main", "accuracy_present_in_original_source": "Yes"}] * 4
                + [{"result_type": "main", "accuracy_present_in_original_source": "No"}]
                + [{"result_type": "followup", "accuracy_present_in_original_source": "Yes"}] * 3
                + [{"result_type": "followup", "accuracy_present_in_original_source": "No"}] * 2)
        audit = self.write_csv("boundary_audit.csv",
                               ["result_type", "accuracy_present_in_original_source"], rows)
        report = self.report.build_report(variants, wordings, ragas, audit)
        self.assertAlmostEqual(report.followup_yes_rate_gap, 0.20)
        self.assertFalse(any("follow" in item.lower() for item in report.regressions))

    def test_cross_file_flag_fires_on_a_gap_in_either_direction(self):
        at_boundary = self.report.build_report(*self.fixture_paths("0.55"))
        self.assertAlmostEqual(at_boundary.cross_file_relevancy_gap, 0.05)
        self.assertFalse(at_boundary.cross_file_flag)
        above = self.report.build_report(*self.fixture_paths("0.56"))
        self.assertAlmostEqual(above.cross_file_relevancy_gap, 0.06)
        self.assertTrue(above.cross_file_flag)
        below = self.report.build_report(*self.fixture_paths("0.40"))
        self.assertAlmostEqual(below.cross_file_relevancy_gap, -0.10)
        self.assertTrue(below.cross_file_flag)

    def test_report_is_frozen(self):
        report = self.report.build_report(*self.fixture_paths())
        with self.assertRaises(FrozenInstanceError):
            report.cross_file_flag = False

    def test_summary_shows_sources_means_and_cross_file_flag(self):
        report = self.report.build_report(*self.fixture_paths("0.56"))
        summary = self.report.render_text_summary(report)
        self.assertIn("original", summary.lower())
        self.assertIn("paraphrased", summary.lower())
        self.assertIn("keyword-perturbed", summary.lower())
        self.assertIn("0.500", summary)
        self.assertIn("0.560", summary)
        self.assertIn("0.400", summary)
        self.assertIn("0.290", summary)
        self.assertTrue(any("cross-file" in line.lower() and "true" in line.lower()
                            for line in summary.splitlines()))
        self.assertTrue(any("mix" in line.lower() and "run" in line.lower()
                            for line in summary.splitlines()))
        self.assertNotIn("\u2013", summary)
        self.assertNotIn("\u2014", summary)

    def test_real_data_classifies_all_271_rows_into_90_question_groups(self):
        rows = read_csv(VARIANTS_PATH)
        groups = self.report.classify_rows(rows, self.report.load_variant_wordings(WORDINGS_PATH))
        self.assertEqual(len(rows), 271)
        self.assertEqual(len(groups), 90)
        self.assertEqual(Counter(variant for _, variant in groups),
                         Counter({"original": 30, "paraphrased": 30, "keyword-perturbed": 30}))
        self.assertEqual(Counter({variant: sum(len(rows) for (_, v), rows in groups.items()
                                              if v == variant)
                                  for variant in ("original", "paraphrased", "keyword-perturbed")}),
                         Counter({"original": 101, "paraphrased": 87, "keyword-perturbed": 83}))

    def test_real_question_level_variant_means(self):
        report = self.report.build_report(VARIANTS_PATH, WORDINGS_PATH, RAGAS_PATH, AUDIT_PATH)
        expected = {
            "original": [(0.608, 30), (0.516, 28), (0.350, 30), (0.292, 30)],
            "paraphrased": [(0.581, 30), (0.548, 30), (0.308, 30), (0.250, 30)],
            "keyword-perturbed": [(0.342, 30), (0.657, 27), (0.333, 30), (0.283, 30)],
        }
        for variant, values in expected.items():
            for metric, (want_mean, want_n) in zip(METRICS, values):
                with self.subTest(variant=variant, metric=metric):
                    mean, n = report.variant_means[variant][metric]
                    self.assertAlmostEqual(mean, want_mean, delta=0.005)
                    self.assertEqual(n, want_n)

    def test_real_ragas_means(self):
        report = self.report.build_report(VARIANTS_PATH, WORDINGS_PATH, RAGAS_PATH, AUDIT_PATH)
        for metric, (want_mean, want_n) in zip(METRICS,
                [(0.749, 30), (0.517, 29), (0.400, 30), (0.433, 30)]):
            with self.subTest(metric=metric):
                mean, n = report.ragas_means[metric]
                self.assertAlmostEqual(mean, want_mean, delta=0.005)
                self.assertEqual(n, want_n)

    def test_real_original_scores_disagree_across_sources(self):
        groups = self.report.classify_rows(read_csv(VARIANTS_PATH),
                                           self.report.load_variant_wordings(WORDINGS_PATH))
        variants = {base: float(rows[0]["Answer Relevancy"])
                    for (base, variant), rows in groups.items() if variant == "original"}
        ragas = {row["question_label"]: float(row["Answer Relevancy"])
                 for row in read_csv(RAGAS_PATH)}
        self.assertEqual(variants.keys(), ragas.keys())
        self.assertEqual(sum(abs(variants[base] - ragas[base]) > 0.005 for base in variants), 27)
        self.assertAlmostEqual(variants["RQ1_F3"], 0.000, delta=0.005)
        self.assertAlmostEqual(ragas["RQ1_F3"], 0.850, delta=0.005)
        self.assertAlmostEqual(variants["RQ2_F4"], 0.907, delta=0.005)
        self.assertAlmostEqual(ragas["RQ2_F4"], 0.000, delta=0.005)

    def test_real_audit_counts_and_yes_rates(self):
        report = self.report.build_report(VARIANTS_PATH, WORDINGS_PATH, RAGAS_PATH, AUDIT_PATH)
        self.assertEqual(report.accuracy_split["main"], Counter({"Yes": 10, "Partial": 1, "No": 0}))
        self.assertEqual(report.accuracy_split["followup"], Counter({"Yes": 29, "Partial": 54, "No": 6}))
        self.assertEqual(sum(report.accuracy_split["main"].values()), 11)
        self.assertEqual(sum(report.accuracy_split["followup"].values()), 89)
        self.assertAlmostEqual(report.accuracy_split["main"]["Yes"] / 11, 0.909, delta=0.005)
        self.assertAlmostEqual(report.accuracy_split["followup"]["Yes"] / 89, 0.326, delta=0.005)
        self.assertAlmostEqual(report.followup_yes_rate_gap, 0.583, delta=0.005)

    def test_real_threshold_findings_and_cross_file_gap(self):
        report = self.report.build_report(VARIANTS_PATH, WORDINGS_PATH, RAGAS_PATH, AUDIT_PATH)
        self.assertAlmostEqual(report.keyword_relevancy_drop, 0.266, delta=0.005)
        self.assertAlmostEqual(report.cross_file_relevancy_gap, 0.141, delta=0.005)
        self.assertTrue(report.cross_file_flag)
        self.assertEqual(len(report.regressions), 2)
        self.assertTrue(any("keyword" in finding.lower() for finding in report.regressions))
        self.assertTrue(any("follow" in finding.lower() for finding in report.regressions))
        self.assertEqual(report.regressions, self.report.check_thresholds(report))

    def test_real_summary_compares_all_original_means_from_both_files(self):
        report = self.report.build_report(VARIANTS_PATH, WORDINGS_PATH, RAGAS_PATH, AUDIT_PATH)
        summary = self.report.render_text_summary(report)
        for metric in METRICS:
            with self.subTest(metric=metric):
                self.assertIn(metric, summary)
        for number in ("0.608", "0.749", "0.516", "0.517", "0.350", "0.400", "0.292", "0.433"):
            with self.subTest(number=number):
                self.assertIn(number, summary)
        self.assertTrue(any("0.608" in line and "0.749" in line for line in summary.splitlines()))


if __name__ == "__main__":
    unittest.main()
