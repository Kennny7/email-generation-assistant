#!/usr/bin/env python3
"""
Main entry point for Email Generation Assistant pipeline.

Usage:
    python run_pipeline.py generate --model [a|b|both]
    python run_pipeline.py evaluate
    python run_pipeline.py full   # generate both + evaluate

Options:
    --model      Which model(s) to generate (default: both)
    --skip-eval  Skip evaluation after generation in 'full' mode
"""

import argparse
import sys
from pathlib import Path

# Add src to path if running from root
sys.path.insert(0, str(Path(__file__).parent))

from src.logger import get_logger
from src.models.email_generator import create_model_a_generator, create_model_b_generator
from src.evaluation.evaluator import EmailEvaluator
from src.utils.file_handler import load_json
from src.config import TEST_SCENARIOS_PATH

logger = get_logger(__name__)


def generate_model_a():
    """Run Model A (Few-Shot CoT) email generation."""
    logger.info("[+] Starting Model A generation...")
    gen = create_model_a_generator()
    emails = gen.run_and_save()
    logger.info(f"[+] Model A generated {len(emails)} emails.")
    return emails


def generate_model_b():
    """Run Model B (Role-Playing) email generation."""
    logger.info("[+] Starting Model B generation...")
    gen = create_model_b_generator()
    emails = gen.run_and_save()
    logger.info(f"[+] Model B generated {len(emails)} emails.")
    return emails


def run_evaluation():
    """Run evaluation on both models."""
    logger.info("[+] Starting evaluation...")
    evaluator = EmailEvaluator()
    df = evaluator.run_full_evaluation()
    logger.info("[+] Evaluation complete.")
    return df


def run_full_pipeline(skip_eval: bool = False):
    """Generate both models and optionally evaluate."""
    logger.info("🏁 Starting full pipeline...")
    
    # Generate
    generate_model_a()
    generate_model_b()
    
    # Evaluate
    if not skip_eval:
        run_evaluation()
    else:
        logger.info("[->] Skipping evaluation as requested.")
    
    logger.info("[+] Pipeline finished successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Email Generation Assistant Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py generate --model a
  python run_pipeline.py generate --model both
  python run_pipeline.py evaluate
  python run_pipeline.py full --skip-eval
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate emails using LLM(s)")
    gen_parser.add_argument(
        "--model", 
        choices=["a", "b", "both"], 
        default="both",
        help="Which model to run (default: both)"
    )
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate generated emails")
    
    # Full command
    full_parser = subparsers.add_parser("full", help="Run generation + evaluation")
    full_parser.add_argument(
        "--skip-eval", 
        action="store_true",
        help="Skip evaluation step"
    )
    
    args = parser.parse_args()
    
    try:
        if args.command == "generate":
            if args.model in ["a", "both"]:
                generate_model_a()
            if args.model in ["b", "both"]:
                generate_model_b()
                
        elif args.command == "evaluate":
            run_evaluation()
            
        elif args.command == "full":
            run_full_pipeline(skip_eval=args.skip_eval)
            
    except KeyboardInterrupt:
        logger.warning("[!] Pipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"[!] Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()