import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


# Create logs directory if it doesn't exist
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "app.log"


def get_logger(name: str) -> logging.Logger:
    """
    Creates and returns a configured logger instance.

    Args:
        name (str): Module name (__name__)

    Returns:
        logging.Logger: Configured logger
    """

    logger = logging.getLogger(name)

    # Prevent duplicate handlers (important in larger apps)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # ---------------------------
    # Formatter (Production style)
    # ---------------------------
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ---------------------------
    # Console Handler (INFO+)
    # ---------------------------
    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # ---------------------------
    # File Handler (Rotating)
    # ---------------------------
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # ---------------------------
    # Add Handlers
    # ---------------------------
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger