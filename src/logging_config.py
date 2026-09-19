import logging
from pathlib import Path

from src.config import PROJECT_ROOT, load_config


def setup_logging() -> logging.Logger:
    """
    Configure application logging to console and file.
    """

    config = load_config()

    log_level = config.get("logging", {}).get("level", "INFO")

    log_dir = PROJECT_ROOT / config["paths"]["logs"]
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "app.log"

    logger = logging.getLogger("olist_delivery_prediction")
    logger.setLevel(log_level)

    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # File handler
    file_handler = logging.FileHandler(
        log_file,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger