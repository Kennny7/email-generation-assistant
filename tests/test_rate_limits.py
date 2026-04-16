"""
Diagnostic tool to observe Gemini API free tier rate limits.
Run this script to understand current quotas (requests per minute, per day, token limits).

Usage:
    python tests/test_rate_limits.py [--delay SECONDS] [--model MODEL_NAME]

Examples:
    python tests/test_rate_limits.py --delay 30
    python tests/test_rate_limits.py --model gemini-2.5-pro --delay 5
"""

import os
import time
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import GOOGLE_API_KEY, MODEL_A_CONFIG
from google import genai
from google.genai import types

# ------------------------------------------------------------------------------
# Configure simple logging
# ------------------------------------------------------------------------------
log_format = "%(asctime)s | %(levelname)-8s | %(message)s"
logging.basicConfig(
    level=logging.INFO,
    format=log_format,
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/rate_limit_test.log", mode="w")
    ]
)
logger = logging.getLogger("rate_limit_test")

# ------------------------------------------------------------------------------
# Parse command-line arguments
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Probe Gemini API free tier rate limits."
)
parser.add_argument(
    "--delay",
    type=float,
    default=1.0,
    help="Seconds to wait between requests (default: 1.0)."
)
parser.add_argument(
    "--model",
    type=str,
    default=MODEL_A_CONFIG["model_name"],
    help=f"Gemini model name (default: {MODEL_A_CONFIG['model_name']})."
)
parser.add_argument(
    "--max-requests",
    type=int,
    default=100,
    help="Maximum number of requests to send (default: 100)."
)
args = parser.parse_args()

# ------------------------------------------------------------------------------
# Configuration (with CLI overrides)
# ------------------------------------------------------------------------------
MODEL_NAME = args.model
REQUEST_INTERVAL_SEC = args.delay
MAX_REQUESTS = args.max_requests
TEST_PROMPT = "Say 'OK' in one word."              # Minimal token usage

# ------------------------------------------------------------------------------
# Client setup (no retries – we want to see raw quota responses)
# ------------------------------------------------------------------------------
if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY not set in environment/.env")

client = genai.Client(api_key=GOOGLE_API_KEY)

# ------------------------------------------------------------------------------
# Helper to extract quota details from 429 error
# ------------------------------------------------------------------------------
def parse_quota_error(error_obj):
    """Extract quota violation details from a 429 error response."""
    info = {
        "retry_delay_seconds": None,
        "violations": [],
        "message": str(error_obj)
    }
    try:
        # The error object from google.genai may contain a response with JSON body
        if hasattr(error_obj, "response") and error_obj.response is not None:
            body = error_obj.response.json()
        elif hasattr(error_obj, "code") and error_obj.code == 429:
            # Some versions attach the body as a string in error details
            import json
            body = json.loads(str(error_obj))
        else:
            return info

        if "error" not in body:
            return info

        err = body["error"]
        info["message"] = err.get("message", info["message"])

        # Extract retry delay
        for detail in err.get("details", []):
            if detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                delay_str = detail.get("retryDelay", "")
                # Convert "42s" to 42
                if delay_str.endswith("s"):
                    info["retry_delay_seconds"] = int(delay_str[:-1])

        # Extract quota violations
        for detail in err.get("details", []):
            if detail.get("@type") == "type.googleapis.com/google.rpc.QuotaFailure":
                for v in detail.get("violations", []):
                    info["violations"].append({
                        "metric": v.get("quotaMetric"),
                        "limit": v.get("quotaId"),
                        "dimensions": v.get("quotaDimensions", {})
                    })
    except Exception as parse_err:
        logger.warning(f"Could not fully parse error body: {parse_err}")

    return info

# ------------------------------------------------------------------------------
# Main test loop
# ------------------------------------------------------------------------------
def test_rate_limits():
    logger.info(f"Starting rate limit probe for model: {MODEL_NAME}")
    logger.info(f"Interval between requests: {REQUEST_INTERVAL_SEC}s")
    logger.info(f"Max requests: {MAX_REQUESTS}")
    logger.info("-" * 60)

    success_count = 0
    quota_info = None
    start_time = datetime.now()

    for i in range(1, MAX_REQUESTS + 1):
        try:
            logger.info(f"Request {i:3d} | Sending...")
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=TEST_PROMPT,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=10,
                )
            )
            success_count += 1
            token_usage = getattr(response, "usage_metadata", None)
            if token_usage:
                logger.debug(f"Tokens used: {token_usage}")
            else:
                logger.debug("No usage metadata returned.")
            time.sleep(REQUEST_INTERVAL_SEC)

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                logger.warning(f"Request {i:3d} | Quota exceeded (HTTP 429).")
                quota_info = parse_quota_error(e)
                break   # Stop testing once quota is hit
            else:
                logger.error(f"Request {i:3d} | Unexpected error: {e}")
                break

    elapsed = (datetime.now() - start_time).total_seconds()

    # --------------------------------------------------------------------------
    # Report
    # --------------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("RATE LIMIT TEST COMPLETED")
    logger.info(f"Successful requests before 429: {success_count}")
    logger.info(f"Elapsed time: {elapsed:.1f} seconds")
    logger.info(f"Average request rate: {success_count / max(elapsed, 1):.2f} req/sec")

    if quota_info:
        logger.info("\nQuota Exhaustion Details:")
        logger.info(f"Retry delay suggested: {quota_info.get('retry_delay_seconds')} seconds")
        logger.info(f"Message snippet: {quota_info.get('message', '')[:200]}...")
        if quota_info["violations"]:
            logger.info("Violated quotas:")
            for v in quota_info["violations"]:
                logger.info(f"  - Metric: {v['metric']}")
                logger.info(f"    Limit:  {v['limit']}")
                logger.info(f"    Dimensions: {v['dimensions']}")
    else:
        if success_count == MAX_REQUESTS:
            logger.info("Reached MAX_REQUESTS without hitting a rate limit. You may increase MAX_REQUESTS.")
        else:
            logger.info("No quota info extracted (unexpected error).")

    logger.info("Full logs written to logs/rate_limit_test.log")

# ------------------------------------------------------------------------------
if __name__ == "__main__":
    test_rate_limits()

# Use case
# python tests/test_rate_limits.py --delay 30
# python tests/test_rate_limits.py --model gemini-2.5-pro --delay 5 --max-requests 20