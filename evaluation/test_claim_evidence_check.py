import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv
from dataclasses import FrozenInstanceError
import unittest

import claim_evidence_check


class ClaimEvidenceTests(unittest.TestCase):
    def check(self, claim, *chunks):
        return claim_evidence_check.check_claims([claim], chunks)[0]

    def test_normalisation_strips_punctuation_and_collapses_whitespace(self):
        self.assertEqual(
            claim_evidence_check.normalise_text("Hello, WORLD!\nReading-tools"),
            "hello world readingtools",
        )

    def test_content_words_remove_stopwords(self):
        self.assertEqual(
            claim_evidence_check.content_words("The reading-TOOLS and learners"),
            ["reading", "tools", "learners"],
        )

    def test_unicode_punctuation_is_stripped(self):
        self.assertEqual(claim_evidence_check.normalise_text("Hello\u2019there"), "hellothere")

    def test_punctuation_inside_exact_substring_maps_to_source(self):
        result = self.check("alphabeta", "alpha-beta")
        self.assertEqual((result.verdict, result.coverage, result.matched_span), ("exact", 0.0, "alpha-beta"))

    def test_verbatim_substring_is_exact_with_original_span(self):
        result = self.check("Reading with tools helps", "Many say Reading with tools helps today.")
        self.assertEqual(result.verdict, "exact")
        self.assertEqual(result.coverage, 1.0)
        self.assertEqual(result.matched_span, "Reading with tools helps")

    def test_normalised_substring_is_exact_despite_punctuation_and_case(self):
        result = self.check("Reading, TOOLS!", "A: reading -- tools; work.")
        self.assertEqual(result.verdict, "exact")
        self.assertEqual(result.matched_span, "reading -- tools")

    def test_literal_substring_can_start_inside_a_word(self):
        result = self.check("cat", "education")
        self.assertEqual(result.verdict, "exact")
        self.assertEqual(result.coverage, 0.0)
        self.assertEqual(result.matched_span, "cat")

    def test_reworded_claim_with_most_words_is_partial(self):
        result = self.check(
            "reading tools improve comprehension",
            "Comprehension improves when tools support reading.",
        )
        self.assertEqual(result.verdict, "partial")
        self.assertEqual(result.coverage, 0.75)
        self.assertEqual(result.matched_span, "Comprehension improves when tools support reading")

    def test_no_overlap_is_absent_with_no_span(self):
        result = self.check("reading tools improve comprehension", "Purple zebras dance outside.")
        self.assertEqual(result.verdict, "absent")
        self.assertEqual(result.coverage, 0.0)
        self.assertEqual(result.matched_span, "")

    def test_empty_claim_is_absent(self):
        result = self.check("", "Anything could appear here.")
        self.assertEqual((result.verdict, result.coverage, result.matched_span), ("absent", 0.0, ""))

    def test_punctuation_only_claim_is_absent(self):
        result = self.check("...!", "Some source text.")
        self.assertEqual((result.verdict, result.coverage, result.matched_span), ("absent", 0.0, ""))

    def test_empty_chunk_list_is_absent(self):
        result = self.check("reading tools")
        self.assertEqual((result.verdict, result.coverage, result.matched_span), ("absent", 0.0, ""))

    def test_all_empty_chunks_are_absent(self):
        result = self.check("reading tools", "", " \n ")
        self.assertEqual((result.verdict, result.coverage, result.matched_span), ("absent", 0.0, ""))

    def test_exact_span_prefers_the_substring_over_an_earlier_run(self):
        result = self.check("alpha the beta", "alpha beta alpha the beta")
        self.assertEqual(result.verdict, "exact")
        self.assertEqual(result.matched_span, "alpha the beta")

    def test_exact_span_keeps_a_leading_stopword(self):
        result = self.check("the alpha beta", "xx the alpha beta yy")
        self.assertEqual(result.verdict, "exact")
        self.assertEqual(result.matched_span, "the alpha beta")

    def test_stopword_only_substring_is_exact_with_zero_coverage(self):
        result = self.check("and the", "Read and the text appears.")
        self.assertEqual((result.verdict, result.coverage, result.matched_span), ("exact", 0.0, "and the"))

    def test_best_chunk_wins(self):
        result = self.check("reading tools help learners", "Purple zebras.", "Reading tools help learners.")
        self.assertEqual(result.verdict, "exact")
        self.assertEqual(result.coverage, 1.0)
        self.assertEqual(result.matched_span, "Reading tools help learners")

    def test_higher_coverage_wins_over_lower_coverage_exact(self):
        claim = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        result = self.check(claim, "alpha beta gamma delta epsilon zeta eta theta iota", "kappa iota theta eta zeta epsilon delta gamma beta alpha")
        self.assertEqual(result.verdict, "partial")
        self.assertEqual(result.coverage, 1.0)
        self.assertEqual(result.matched_span, "kappa iota theta eta zeta epsilon delta gamma beta alpha")

    def test_exact_wins_a_coverage_tie(self):
        result = self.check("alpha beta gamma", "gamma beta alpha", "alpha beta gamma")
        self.assertEqual(result.verdict, "exact")
        self.assertEqual(result.matched_span, "alpha beta gamma")

    def test_consecutive_content_run_at_nine_tenths_is_exact(self):
        claim = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        result = self.check(claim, "alpha beta gamma delta epsilon zeta eta theta iota other")
        self.assertEqual((result.verdict, result.coverage), ("exact", 0.9))
        self.assertEqual(result.matched_span, "alpha beta gamma delta epsilon zeta eta theta iota")

    def test_consecutive_content_run_below_nine_tenths_is_partial(self):
        claim = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        result = self.check(claim, "alpha beta gamma delta epsilon zeta eta theta other")
        self.assertEqual((result.verdict, result.coverage), ("partial", 0.8))

    def test_stopwords_do_not_interrupt_a_consecutive_content_run(self):
        claim = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        source = "alpha beta gamma delta epsilon the zeta eta theta iota other"
        result = self.check(claim, source)
        self.assertEqual(result.verdict, "exact")
        self.assertEqual(result.matched_span, "alpha beta gamma delta epsilon the zeta eta theta iota")

    def test_half_coverage_is_partial(self):
        result = self.check("alpha beta gamma delta", "beta alpha")
        self.assertEqual((result.verdict, result.coverage, result.matched_span), ("partial", 0.5, "beta alpha"))

    def test_coverage_below_half_is_absent(self):
        result = self.check("alpha beta gamma delta", "beta")
        self.assertEqual((result.verdict, result.coverage, result.matched_span), ("absent", 0.25, ""))

    def test_repeated_claim_words_need_repeated_source_words(self):
        result = self.check("alpha alpha beta gamma", "alpha beta")
        self.assertEqual((result.verdict, result.coverage), ("partial", 0.5))

    def test_partial_span_is_smallest_window_with_all_available_matches(self):
        result = self.check("alpha beta gamma delta", "alpha filler beta noise alpha beta")
        self.assertEqual((result.verdict, result.matched_span), ("partial", "alpha beta"))

    def test_claim_order_and_reusable_chunk_iterator(self):
        results = claim_evidence_check.check_claims(
            ["alpha beta", "gamma delta"], iter(["alpha beta", "gamma delta"])
        )
        self.assertEqual([result.claim for result in results], ["alpha beta", "gamma delta"])
        self.assertEqual([result.verdict for result in results], ["exact", "exact"])

    def test_result_is_frozen(self):
        result = self.check("alpha", "alpha")
        self.assertIsInstance(result, claim_evidence_check.ClaimCheck)
        with self.assertRaises(FrozenInstanceError):
            result.verdict = "absent"


class AuditAgreementTests(unittest.TestCase):
    def test_human_audit_confusion_table(self):
        audit_path = Path(__file__).resolve().parent / "qualitative_audit" / "human_audit_completed.csv"
        table = {label: {verdict: 0 for verdict in ("exact", "partial", "absent")}
                 for label in ("Yes", "Partial", "No")}
        skipped = 0
        with audit_path.open(encoding="utf-8-sig", newline="") as audit_file:
            rows = list(csv.DictReader(audit_file))
        self.assertEqual(len(rows), 100)
        for row in rows:
            claim = row["claim_candidate"]
            chunk = row["source_chunk"]
            if not claim.strip() or not chunk.strip():
                skipped += 1
                continue
            human = row["accuracy_present_in_original_source"].strip()
            self.assertIn(human, table)
            result = claim_evidence_check.check_claims([claim], [chunk])[0]
            table[human][result.verdict] += 1

        print("\nHuman audit confusion table (exact, partial, absent):")
        for human, counts in table.items():
            print(f"{human}: {counts['exact']}, {counts['partial']}, {counts['absent']}")
        print(f"Skipped rows: {skipped}")

        # Pin the full measured table, not just the rates: a changed audit
        # file must not pass by keeping the same ratios on different counts.
        self.assertEqual(table, {
            "Yes": {"exact": 0, "partial": 4, "absent": 33},
            "Partial": {"exact": 0, "partial": 4, "absent": 45},
            "No": {"exact": 0, "partial": 0, "absent": 3},
        })
        self.assertEqual(skipped, 11)
        # Measured: 4 of 37 human Yes rows returned exact or partial.
        self.assertAlmostEqual(
            (table["Yes"]["exact"] + table["Yes"]["partial"]) / sum(table["Yes"].values()),
            4 / 37,
        )
        # Measured: 3 of 3 human No rows returned absent.
        self.assertAlmostEqual(table["No"]["absent"] / sum(table["No"].values()), 3 / 3)


if __name__ == "__main__":
    unittest.main()
