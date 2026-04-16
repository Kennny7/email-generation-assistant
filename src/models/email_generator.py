"""
Email generation orchestrator for Model A and Model B strategies.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.config import (
    TEST_SCENARIOS_PATH,
    MODEL_A_OUTPUT_PATH,
    MODEL_B_OUTPUT_PATH,
    MODEL_A_CONFIG,
    MODEL_B_CONFIG,
)
from src.utils.llm_client import get_llm_client, BaseLLMClient
from src.utils.file_handler import load_json, save_json
from src.models.prompt_templates import (
    MODEL_A_SYSTEM_PROMPT,
    format_model_a_user_prompt,
    MODEL_B_SYSTEM_PROMPT,
    format_model_b_user_prompt,
)
from src.logger import get_logger

logger = get_logger(__name__)


class EmailGenerationError(Exception):
    """Custom exception for email generation failures."""
    pass


class EmailGenerator:
    """
    Handles email generation for a specific model/strategy configuration.
    """

    def __init__(
        self,
        model_config: Dict[str, Any],
        system_prompt: str,
        user_prompt_formatter: callable,
        output_path: Path,
    ):
        """
        Initialize the email generator.

        Args:
            model_config: Dictionary with provider, model_name, temperature, max_tokens.
            system_prompt: The system prompt to use for this strategy.
            user_prompt_formatter: Function that formats user prompt from intent, facts, tone.
            output_path: Where to save the generated emails.
        """
        self.model_config = model_config
        self.system_prompt = system_prompt
        self.format_user_prompt = user_prompt_formatter
        self.output_path = output_path
        self.llm_client: Optional[BaseLLMClient] = None

    def initialize_client(self) -> None:
        """Create and configure the LLM client based on model_config."""
        provider = self.model_config["provider"]
        model_name = self.model_config["model_name"]
        temperature = self.model_config["temperature"]
        max_tokens = self.model_config["max_tokens"]

        logger.info(
            f"Initializing LLM client for provider={provider}, model={model_name}"
        )
        self.llm_client = get_llm_client(
            provider=provider,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def generate_single_email(self, scenario: Dict[str, Any]) -> str:
        """
        Generate one email from a scenario dict.

        Args:
            scenario: Dict with keys 'id', 'intent', 'facts', 'tone'.

        Returns:
            Generated email text.

        Raises:
            EmailGenerationError: If generation fails.
        """
        if not self.llm_client:
            raise EmailGenerationError("LLM client not initialized. Call initialize_client().")

        intent = scenario["intent"]
        facts = scenario["facts"]
        tone = scenario["tone"]
        scenario_id = scenario["id"]

        user_prompt = self.format_user_prompt(intent, facts, tone)

        logger.info(f"Generating email for scenario {scenario_id} - Intent: {intent}")
        logger.debug(f"User prompt length: {len(user_prompt)} chars")

        try:
            email = self.llm_client.generate(
                prompt=user_prompt,
                system_prompt=self.system_prompt,
            )
            logger.info(f"Successfully generated email for scenario {scenario_id}")
            return email
        except Exception as e:
            logger.exception(f"Failed to generate email for scenario {scenario_id}")
            raise EmailGenerationError(f"Scenario {scenario_id} generation failed: {e}") from e

    def generate_all_emails(self, scenarios: List[Dict[str, Any]]) -> List[str]:
        """
        Generate emails for all provided scenarios.

        Args:
            scenarios: List of scenario dicts.

        Returns:
            List of generated email strings in the same order.
        """
        emails = []
        total = len(scenarios)
        for idx, scenario in enumerate(scenarios, 1):
            logger.info(f"Processing scenario {idx}/{total} (ID: {scenario['id']})")
            email = self.generate_single_email(scenario)
            emails.append(email)
        return emails

    def run_and_save(self, scenarios: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """
        High-level method: load scenarios, generate all emails, save to output path.

        Args:
            scenarios: Optional pre-loaded list of scenarios. If None, load from TEST_SCENARIOS_PATH.

        Returns:
            List of generated emails.
        """
        if scenarios is None:
            logger.info(f"Loading test scenarios from {TEST_SCENARIOS_PATH}")
            scenarios = load_json(TEST_SCENARIOS_PATH)

        self.initialize_client()
        emails = self.generate_all_emails(scenarios)

        # Save as a simple list of strings (order preserved)
        logger.info(f"Saving generated emails to {self.output_path}")
        save_json(emails, self.output_path)

        return emails


def create_model_a_generator() -> EmailGenerator:
    """Factory function for Model A generator (Few-Shot + CoT)."""
    return EmailGenerator(
        model_config=MODEL_A_CONFIG,
        system_prompt=MODEL_A_SYSTEM_PROMPT,
        user_prompt_formatter=format_model_a_user_prompt,
        output_path=MODEL_A_OUTPUT_PATH,
    )


def create_model_b_generator() -> EmailGenerator:
    """Factory function for Model B generator (Role-Playing with Constraints)."""
    return EmailGenerator(
        model_config=MODEL_B_CONFIG,
        system_prompt=MODEL_B_SYSTEM_PROMPT,
        user_prompt_formatter=format_model_b_user_prompt,
        output_path=MODEL_B_OUTPUT_PATH,
    )


# ------------------------------------------------------------------------------
# Standalone runner for manual execution
# ------------------------------------------------------------------------------
def main():
    """Run both generators sequentially (useful for testing or full pipeline)."""
    logger.info("Starting Model A email generation...")
    gen_a = create_model_a_generator()
    emails_a = gen_a.run_and_save()
    logger.info(f"Model A generated {len(emails_a)} emails.")

    logger.info("Starting Model B email generation...")
    gen_b = create_model_b_generator()
    emails_b = gen_b.run_and_save()
    logger.info(f"Model B generated {len(emails_b)} emails.")


if __name__ == "__main__":
    main()