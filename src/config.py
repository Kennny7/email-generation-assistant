import os
from pathlib import Path
from dotenv import load_dotenv

# --------------------------------------------------
# Base directory (absolute, stable across environments)
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

# --------------------------------------------------
# Load environment variables from project root
# --------------------------------------------------
ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)

# --------------------------------------------------
# Helper: enforce required environment variables
# --------------------------------------------------
def require_env(var_name: str) -> str:
    value = os.getenv(var_name)
    if not value:
        raise ValueError(f"[CONFIG ERROR] Missing required environment variable: {var_name}")
    return value

# --------------------------------------------------
# Directory structure
# --------------------------------------------------
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
LOG_DIR = BASE_DIR / "logs"

# Ensure required directories exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# File paths
# --------------------------------------------------
TEST_SCENARIOS_PATH = DATA_DIR / "test_scenarios.json"
HUMAN_REFERENCE_EMAILS_PATH = DATA_DIR / "human_reference_emails.json"
MODEL_A_OUTPUT_PATH = OUTPUT_DIR / "model_a_generations.json"
MODEL_B_OUTPUT_PATH = OUTPUT_DIR / "model_b_generations.json"
EVALUATION_RESULTS_PATH = OUTPUT_DIR / "evaluation_results.csv"
LOG_FILE_PATH = LOG_DIR / "app.log"

# --------------------------------------------------
# API Keys (fail fast if missing)
# --------------------------------------------------
OPENAI_API_KEY = require_env("OPENAI_API_KEY")
ANTHROPIC_API_KEY = require_env("ANTHROPIC_API_KEY")
GOOGLE_API_KEY = require_env("GOOGLE_API_KEY")
HUGGINGFACE_API_KEY = require_env("HUGGINGFACE_API_KEY")

# --------------------------------------------------
# JUDGE FOR EVALUATION
# --------------------------------------------------

JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", "openai")          # or "google", "anthropic", "huggingface"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini")          # e.g., "gemini-1.5-flash"
JUDGE_TEMPERATURE = float(os.getenv("JUDGE_TEMPERATURE", "0.0"))
JUDGE_MAX_TOKENS = int(os.getenv("JUDGE_MAX_TOKENS", "50"))

# --------------------------------------------------
# Model configurations (provider: openai | anthropic | google | huggingface
# --------------------------------------------------

MODEL_A_CONFIG = {
    "provider": "google",  
    "model_name": "models/gemini-2.0-flash",   # fast, cheap, and stable
    "temperature": 0.3,
    "max_tokens": 1024,
}

MODEL_B_CONFIG = {
    "provider": "huggingface",
    "model_name": "Qwen/Qwen3.5-27B",    # better reasoning
    "temperature": 0.2,
    "max_tokens": 1024,
}

# --------------------------------------------------
# Retry / robustness settings
# --------------------------------------------------
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 3))
RETRY_DELAY_SECONDS = int(os.getenv("RETRY_DELAY_SECONDS", 2))