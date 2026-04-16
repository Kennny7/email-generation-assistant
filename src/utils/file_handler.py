"""
File I/O utilities for loading and saving JSON and CSV data.
"""

import json
import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Union

logger = logging.getLogger(__name__)


def load_json(file_path: Union[str, Path]) -> Union[Dict, List]:
    """
    Load and parse a JSON file.

    Args:
        file_path: Path to the JSON file.

    Returns:
        Parsed JSON content as dict or list.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file contains invalid JSON.
    """
    file_path = Path(file_path)
    logger.debug(f"Loading JSON from {file_path}")

    if not file_path.exists():
        logger.error(f"JSON file not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Successfully loaded JSON from {file_path}")
        return data
    except json.JSONDecodeError as e:
        logger.exception(f"Invalid JSON in {file_path}")
        raise
    except Exception as e:
        logger.exception(f"Unexpected error loading JSON from {file_path}")
        raise


def save_json(data: Union[Dict, List], file_path: Union[str, Path], indent: int = 2) -> None:
    """
    Save data as JSON file.

    Args:
        data: Data to be serialized to JSON.
        file_path: Destination file path.
        indent: JSON indentation level.
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    logger.debug(f"Saving JSON to {file_path}")

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
        logger.info(f"Successfully saved JSON to {file_path}")
    except Exception as e:
        logger.exception(f"Failed to save JSON to {file_path}")
        raise


def load_csv(file_path: Union[str, Path]) -> List[Dict[str, str]]:
    """
    Load CSV file and return list of dictionaries.

    Args:
        file_path: Path to CSV file.

    Returns:
        List of rows as dicts with column headers as keys.
    """
    file_path = Path(file_path)
    logger.debug(f"Loading CSV from {file_path}")

    if not file_path.exists():
        logger.error(f"CSV file not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            data = list(reader)
        logger.info(f"Loaded {len(data)} rows from {file_path}")
        return data
    except Exception as e:
        logger.exception(f"Error loading CSV from {file_path}")
        raise


def save_csv(data: List[Dict[str, Any]], file_path: Union[str, Path]) -> None:
    """
    Save a list of dictionaries as CSV file.

    Args:
        data: List of dictionaries with consistent keys.
        file_path: Destination file path.
    """
    if not data:
        logger.warning("No data provided to save as CSV; creating empty file.")
        # Create empty file with no headers
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.touch()
        return

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(data[0].keys())
    logger.debug(f"Saving CSV with {len(data)} rows to {file_path}")

    try:
        with open(file_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
        logger.info(f"Successfully saved CSV to {file_path}")
    except Exception as e:
        logger.exception(f"Failed to save CSV to {file_path}")
        raise