"""
Unit tests for custom evaluation metrics.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from src.evaluation.metrics import (
    FactInclusionRate,
    ToneAlignmentScore,
    StructuralFluencyIndex,
)


class TestFactInclusionRate:
    """Tests for FactInclusionRate metric."""

    def test_all_facts_exact_match(self):
        metric = FactInclusionRate(threshold=80.0)
        email = "The project deadline is Friday. We need SOC2 compliance."
        facts = ["deadline is Friday", "need SOC2 compliance"]
        reference = {"facts": facts}

        score = metric.compute(email, reference)
        assert score == 1.0

    def test_partial_fuzzy_match(self):
        metric = FactInclusionRate(threshold=80.0)
        email = "We discussed integration timeline of six weeks."
        facts = ["integration timeline of 6 weeks"]
        reference = {"facts": facts}

        score = metric.compute(email, reference)
        assert score == 1.0  # "six" vs "6" should fuzzy match above threshold

    def test_missing_fact(self):
        metric = FactInclusionRate(threshold=80.0)
        email = "The meeting went well."
        facts = ["discussed budget", "need SOC2 compliance"]
        reference = {"facts": facts}

        score = metric.compute(email, reference)
        assert score == 0.0

    def test_empty_facts_returns_one(self):
        metric = FactInclusionRate()
        email = "Any content"
        reference = {"facts": []}
        score = metric.compute(email, reference)
        assert score == 1.0

    def test_batch_compute(self):
        metric = FactInclusionRate()
        emails = ["Email with fact A", "Email with fact B"]
        references = [{"facts": ["fact A"]}, {"facts": ["fact B"]}]
        scores = metric.batch_compute(emails, references)
        assert scores == [1.0, 1.0]


class TestToneAlignmentScore:
    """Tests for ToneAlignmentScore metric (mocked LLM)."""

    def test_parses_llm_response_correctly(self):
        mock_llm = Mock()
        mock_llm.generate.return_value = "5"
        metric = ToneAlignmentScore(mock_llm)
        email = "Urgent: Need response ASAP"
        reference = {"tone": "urgent"}

        score = metric.compute(email, reference)
        # 5 maps to (5-1)/4 = 1.0
        assert score == 1.0

    def test_handles_non_numeric_llm_response(self):
        mock_llm = Mock()
        mock_llm.generate.return_value = "The tone is perfect, score 4"
        metric = ToneAlignmentScore(mock_llm)
        email = "Polite request"
        reference = {"tone": "formal"}

        score = metric.compute(email, reference)
        assert score == 0.75  # (4-1)/4

    def test_defaults_to_three_on_parse_failure(self):
        mock_llm = Mock()
        mock_llm.generate.return_value = "I cannot determine"
        metric = ToneAlignmentScore(mock_llm)
        email = "Whatever"
        reference = {"tone": "casual"}

        score = metric.compute(email, reference)
        assert score == 0.5  # (3-1)/4

    def test_missing_tone_returns_one(self):
        mock_llm = Mock()
        metric = ToneAlignmentScore(mock_llm)
        email = "Any email"
        reference = {}
        score = metric.compute(email, reference)
        assert score == 1.0


class TestStructuralFluencyIndex:
    """Tests for StructuralFluencyIndex metric."""

    @pytest.fixture
    def sample_email(self):
        return """Subject: Meeting Follow-up

Hi Team,

Thanks for the productive discussion today. I've attached the meeting notes. Please review by Friday.

Best,
John"""

    def test_all_components_present(self, sample_email):
        metric = StructuralFluencyIndex()
        # Mock LanguageTool to avoid actual grammar check
        with patch.object(metric, "_grammar_penalty", return_value=1.0):
            score = metric.compute(sample_email, {})
        # Should be high (subject, salutation, closing all present)
        assert score > 0.8

    def test_missing_subject_line(self):
        metric = StructuralFluencyIndex()
        email = "Hi there,\n\nBody text.\n\nBest,\nJohn"
        with patch.object(metric, "_grammar_penalty", return_value=1.0):
            score = metric.compute(email, {})
        # Subject check fails
        assert score < 0.8

    def test_sentence_length_fitness(self):
        metric = StructuralFluencyIndex()
        # Ideal sentence lengths
        ideal = "This sentence has exactly ten words in it. This one is also perfect length."
        score = metric._sentence_length_fitness(ideal)
        assert score == 1.0

        # Too short sentences
        short = "Hi. Hello. Bye."
        score_short = metric._sentence_length_fitness(short)
        assert score_short < 0.5

        # Too long sentence
        long_sent = "This is a very long sentence that goes on and on and on and on and on and on and on and on and on and on and on and on and on and on and on."
        score_long = metric._sentence_length_fitness(long_sent)
        assert score_long < 0.5