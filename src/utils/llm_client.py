"""
Unified LLM client interface with provider-specific implementations.
Supports OpenAI, Anthropic, Google (Gemini), and Hugging Face Inference API with retry logic.
"""

import time
import logging
from abc import ABC, abstractmethod
from typing import Dict, Optional, Any

from src.config import (
    OPENAI_API_KEY,
    ANTHROPIC_API_KEY,
    GOOGLE_API_KEY,
    HUGGINGFACE_API_KEY,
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
            from google import genai
            self.client = genai.Client(api_key=self.api_key)
        except ImportError:
            raise LLMClientError("Google genai library not installed. Run: pip install google-genai")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        # Combine system prompt into user prompt for Gemini (no native system role)
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        def _call():
            from google.genai import types
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                )
            )
            return response.text.strip()

        logger.info(f"Calling Google model {self.model_name}")
        return self._retry_with_backoff(_call)


class HuggingFaceClient(BaseLLMClient):
    """Hugging Face Inference API client (free tier supported)."""

    def _validate_credentials(self) -> None:
        if not self.api_key:
            raise LLMClientError("HUGGINGFACE_API_KEY is not set in environment.")
        try:
            import requests
            self.requests = requests
        except ImportError:
            raise LLMClientError("Requests library not installed. Run: pip install requests")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        # Hugging Face text generation models expect a single prompt.
        # We'll combine system prompt into the user prompt using a chat template format.
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"System: {system_prompt}\n\nUser: {prompt}\nAssistant:"

        def _call():
            api_url = f"https://api-inference.huggingface.co/models/{self.model_name}"
            headers = {"Authorization": f"Bearer {self.api_key}"}
            payload = {
                "inputs": full_prompt,
                "parameters": {
                    "temperature": self.temperature,
                    "max_new_tokens": self.max_tokens,
                    "return_full_text": False,
                }
            }
            response = self.requests.post(api_url, headers=headers, json=payload, timeout=60)
            
            if response.status_code == 503:
                # Model is loading, wait and retry will handle it
                raise Exception("Model is loading (503). Retrying...")
            
            response.raise_for_status()
            result = response.json()
            
            # Handle different response formats
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("generated_text", "").strip()
            elif isinstance(result, dict):
                return result.get("generated_text", "").strip()
            else:
                raise LLMClientError(f"Unexpected response format: {result}")

        logger.info(f"Calling Hugging Face model {self.model_name}")
        return self._retry_with_backoff(_call)


def get_llm_client(provider: str, model_name: str, temperature: float, max_tokens: int) -> BaseLLMClient:
    """
    Factory function to create an LLM client based on provider.

    Args:
        provider: "openai", "anthropic", "google", or "huggingface"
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
    elif provider == "huggingface":
        return HuggingFaceClient(HUGGINGFACE_API_KEY, model_name, temperature, max_tokens)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")