"""
Unified LLM client interface with provider-specific implementations.
Supports OpenAI, Anthropic, and Google (Gemini) with retry logic.
"""

import time
import logging
from abc import ABC, abstractmethod
from typing import Dict, Optional, Any

from src.config import (
    OPENAI_API_KEY,
    ANTHROPIC_API_KEY,
    GOOGLE_API_KEY,
    MAX_RETRIES,
    RETRY_DELAY_SECONDS,
)
from src.logger import get_logger

logger = get_logger(__name__)


class LLMClientError(Exception):
    """Custom exception for LLM client errors."""
    pass


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, api_key: Optional[str], model_name: str, temperature: float, max_tokens: int):
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._validate_credentials()

    @abstractmethod
    def _validate_credentials(self) -> None:
        """Check that required credentials are present."""
        pass

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate a completion from the LLM."""
        pass

    def _retry_with_backoff(self, func, *args, **kwargs) -> Any:
        """Execute a function with retry logic on failure."""
        last_exception = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                logger.warning(
                    f"LLM call failed (attempt {attempt}/{MAX_RETRIES}): {e}"
                )
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS * attempt)  # Exponential-ish backoff
        logger.error(f"All {MAX_RETRIES} retry attempts failed.")
        raise LLMClientError(f"LLM generation failed after {MAX_RETRIES} attempts") from last_exception


class OpenAIClient(BaseLLMClient):
    """OpenAI API client using the openai library."""

    def _validate_credentials(self) -> None:
        if not self.api_key:
            raise LLMClientError("OPENAI_API_KEY is not set in environment.")
        try:
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
        except ImportError:
            raise LLMClientError("OpenAI library not installed. Run: pip install openai")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        def _call():
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content.strip()

        logger.info(f"Calling OpenAI model {self.model_name}")
        return self._retry_with_backoff(_call)


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude API client."""

    def _validate_credentials(self) -> None:
        if not self.api_key:
            raise LLMClientError("ANTHROPIC_API_KEY is not set in environment.")
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            raise LLMClientError("Anthropic library not installed. Run: pip install anthropic")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        def _call():
            # Anthropic uses system parameter separately
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_prompt or "",
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text.strip()

        logger.info(f"Calling Anthropic model {self.model_name}")
        return self._retry_with_backoff(_call)


class GoogleClient(BaseLLMClient):
    """Google Gemini API client."""

    def _validate_credentials(self) -> None:
        if not self.api_key:
            raise LLMClientError("GOOGLE_API_KEY is not set in environment.")
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens,
                }
            )
        except ImportError:
            raise LLMClientError("Google generativeai library not installed. Run: pip install google-generativeai")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        # Combine system prompt into user prompt for Gemini (no native system role)
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        def _call():
            response = self.model.generate_content(full_prompt)
            return response.text.strip()

        logger.info(f"Calling Google model {self.model_name}")
        return self._retry_with_backoff(_call)


def get_llm_client(provider: str, model_name: str, temperature: float, max_tokens: int) -> BaseLLMClient:
    """
    Factory function to create an LLM client based on provider.

    Args:
        provider: "openai", "anthropic", or "google"
        model_name: Specific model identifier
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate

    Returns:
        Configured LLM client instance

    Raises:
        ValueError: If provider is unsupported
    """
    provider = provider.lower()
    if provider == "openai":
        return OpenAIClient(OPENAI_API_KEY, model_name, temperature, max_tokens)
    elif provider == "anthropic":
        return AnthropicClient(ANTHROPIC_API_KEY, model_name, temperature, max_tokens)
    elif provider == "google":
        return GoogleClient(GOOGLE_API_KEY, model_name, temperature, max_tokens)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")