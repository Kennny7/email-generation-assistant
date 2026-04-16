"""
Custom evaluation metrics for email generation quality.
"""

import re
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional

from rapidfuzz import fuzz
import language_tool_python

from src.logger import get_logger
from src.utils.llm_client import BaseLLMClient

logger = get_logger(__name__)


class BaseMetric(ABC):
    """Abstract base class for all evaluation metrics."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def compute(self, generated_email: str, reference: Dict[str, Any]) -> float:
        """
        Compute the metric score for a single generated email.

        Args:
            generated_email: The full generated email text.
            reference: Dictionary containing reference data (e.g., facts, tone).

        Returns:
            Score between 0.0 and 1.0 (higher is better).
        """
        pass

    def batch_compute(
        self, generated_emails: List[str], references: List[Dict[str, Any]]
    ) -> List[float]:
        """
        Compute metric for a batch of emails.

        Args:
            generated_emails: List of generated email strings.
            references: List of corresponding reference dicts.

        Returns:
            List of scores.
        """
        if len(generated_emails) != len(references):
            raise ValueError("Length of generated_emails and references must match.")
        return [self.compute(email, ref) for email, ref in zip(generated_emails, references)]


class FactInclusionRate(BaseMetric):
    """
    Measures what percentage of required facts are present in the generated email.
    Uses fuzzy string matching with a configurable threshold.
    """

    def __init__(self, threshold: float = 80.0, name: str = "Fact Inclusion Rate"):
        super().__init__(name)
        self.threshold = threshold

    def _fact_included(self, fact: str, email_text: str) -> bool:
        """
        Check if a fact appears in the email text using fuzzy partial ratio.
        """
        # Normalize both for better matching
        fact_lower = fact.lower().strip()
        email_lower = email_text.lower()

        # Check for exact substring (fast path)
        if fact_lower in email_lower:
            return True

        # Fuzzy partial match
        score = fuzz.partial_ratio(fact_lower, email_lower)
        return score >= self.threshold

    def compute(self, generated_email: str, reference: Dict[str, Any]) -> float:
        facts = reference.get("facts", [])
        if not facts:
            logger.warning("No facts provided in reference; returning 1.0")
            return 1.0

        included_count = sum(1 for fact in facts if self._fact_included(fact, generated_email))
        score = included_count / len(facts)
        logger.debug(f"{self.name}: {included_count}/{len(facts)} facts included -> {score:.3f}")
        return score


class ToneAlignmentScore(BaseMetric):
    """
    Assesses how well the generated email matches the requested tone.
    Uses LLM-as-a-judge with a 1-5 Likert scale, normalized to 0-1.
    """

    TONE_JUDGE_PROMPT = """You are an expert in business communication and tone analysis.
Given a generated email and the intended tone, rate how well the email's tone aligns with the request.

Use a 1-5 scale:
1 - Tone is completely off or opposite of requested
2 - Tone somewhat matches but with noticeable inconsistencies
3 - Tone is acceptable but not fully aligned
4 - Tone is very close to requested with minor issues
5 - Tone perfectly matches the requested style

Output ONLY the integer score (1-5), nothing else.

Intended Tone: {tone}

Generated Email:
{email}

Your score (1-5):"""

    def __init__(self, llm_client: BaseLLMClient, name: str = "Tone Alignment Score"):
        super().__init__(name)
        self.llm_client = llm_client

    def compute(self, generated_email: str, reference: Dict[str, Any]) -> float:
        tone = reference.get("tone", "")
        if not tone:
            logger.warning("No tone specified in reference; returning 1.0")
            return 1.0

        prompt = self.TONE_JUDGE_PROMPT.format(tone=tone, email=generated_email)
        try:
            response = self.llm_client.generate(prompt)
            # Extract integer from response
            match = re.search(r"\b([1-5])\b", response)
            if match:
                raw_score = int(match.group(1))
            else:
                logger.warning(f"Could not parse score from LLM response: '{response}'. Defaulting to 3.")
                raw_score = 3
        except Exception as e:
            logger.error(f"LLM judge call failed: {e}. Defaulting to score 3.")
            raw_score = 3

        normalized = (raw_score - 1) / 4.0  # Convert 1-5 to 0-1
        logger.debug(f"{self.name}: raw={raw_score} -> normalized={normalized:.3f}")
        return normalized


class StructuralFluencyIndex(BaseMetric):
    """
    Evaluates professional polish through structural checks and readability metrics.
    Components:
    - Subject line present (0/1)
    - Salutation present (0/1)
    - Closing present (0/1)
    - Grammar error count (inverse penalty)
    - Sentence length appropriateness (0-1)
    """

    def __init__(self, name: str = "Structural Fluency Index"):
        super().__init__(name)
        # Initialize LanguageTool once (expensive operation)
        try:
            self.language_tool = language_tool_python.LanguageTool("en-US")
        except Exception as e:
            logger.error(f"Failed to initialize LanguageTool: {e}")
            self.language_tool = None

    def _has_subject_line(self, email: str) -> bool:
        """Check if email contains a subject line (common pattern)."""
        patterns = [
            r"^Subject:\s*.+",  # Starts with "Subject:"
            r"(?i)subject:?\s*.+",  # Case-insensitive with optional colon
        ]
        return any(re.search(p, email, re.MULTILINE) for p in patterns)

    def _has_salutation(self, email: str) -> bool:
        """Check for common salutations."""
        salutations = [
            r"\b(Dear|Hi|Hello|Greetings|Good morning|Good afternoon|Good evening)\b",
        ]
        return any(re.search(p, email, re.IGNORECASE) for p in salutations)

    def _has_closing(self, email: str) -> bool:
        """Check for common closings."""
        closings = [
            r"\b(Best|Sincerely|Regards|Cheers|Thanks|Thank you|Yours)\b",
        ]
        return any(re.search(p, email, re.IGNORECASE) for p in closings)

    def _grammar_penalty(self, email: str) -> float:
        """Return penalty factor (0-1) based on grammar errors per 100 words."""
        if self.language_tool is None:
            return 1.0  # No penalty if tool unavailable

        try:
            matches = self.language_tool.check(email)
            # Count words
            words = len(re.findall(r"\b\w+\b", email))
            if words == 0:
                return 1.0
            errors = len(matches)
            errors_per_100 = (errors / words) * 100
            # Exponential penalty: 0 errors = 1.0, 5 errors/100w = ~0.6, 10 errors = ~0.36
            penalty = max(0.0, min(1.0, 2.0 ** (-errors_per_100 / 5.0)))
            return penalty
        except Exception as e:
            logger.error(f"Grammar check failed: {e}")
            return 1.0

    def _sentence_length_fitness(self, email: str) -> float:
        """
        Compute how many sentences fall within ideal length (10-25 words).
        Returns average fitness per sentence.
        """
        # Extract sentences roughly (split on .!?)
        sentences = re.split(r"[.!?]+", email)
        if not sentences:
            return 0.0

        fitness_scores = []
        for sent in sentences:
            words = len(re.findall(r"\b\w+\b", sent))
            if words == 0:
                continue
            if 10 <= words <= 25:
                fitness = 1.0
            elif words < 10:
                fitness = words / 10.0
            else:  # words > 25
                fitness = max(0.0, 1.0 - (words - 25) / 50.0)  # Linear decay
            fitness_scores.append(fitness)

        if not fitness_scores:
            return 0.0
        return sum(fitness_scores) / len(fitness_scores)

    def compute(self, generated_email: str, reference: Dict[str, Any]) -> float:
        # Structural checks (0 or 1)
        subject_score = 1.0 if self._has_subject_line(generated_email) else 0.0
        salutation_score = 1.0 if self._has_salutation(generated_email) else 0.0
        closing_score = 1.0 if self._has_closing(generated_email) else 0.0

        # Grammar penalty (0-1)
        grammar_score = self._grammar_penalty(generated_email)

        # Sentence length fitness (0-1)
        sentence_score = self._sentence_length_fitness(generated_email)

        # Combine equally
        components = [subject_score, salutation_score, closing_score, grammar_score, sentence_score]
        avg_score = sum(components) / len(components)

        logger.debug(
            f"{self.name}: subject={subject_score}, salutation={salutation_score}, "
            f"closing={closing_score}, grammar={grammar_score:.3f}, "
            f"sentence={sentence_score:.3f} -> final={avg_score:.3f}"
        )
        return avg_score