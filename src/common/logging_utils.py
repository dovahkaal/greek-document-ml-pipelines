"""Logging utilities for ML pipelines."""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    log_file: Optional[str] = None,
    log_level: str = 'INFO',
    log_dir: str = 'logs',
    pipeline_name: Optional[str] = None,
    console: bool = True
) -> logging.Logger:
    """
    Set up logging for pipeline execution.

    Args:
        log_file: Optional specific log file path. If None, creates default name
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files (created if doesn't exist)
        pipeline_name: Optional pipeline name for log file naming
        console: Whether to also log to console (default: True)

    Returns:
        Configured logger instance

    Example:
        >>> logger = setup_logging(
        ...     log_level='INFO',
        ...     pipeline_name='classification'
        ... )
        >>> logger.info("Starting pipeline")
    """
    # Create logs directory if needed
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    # Determine log file path
    if log_file is None:
        if pipeline_name:
            log_file = log_dir_path / f"{pipeline_name}.log"
        else:
            log_file = log_dir_path / "pipeline.log"
    else:
        log_file = Path(log_file)

    # Clear any existing handlers
    root_logger = logging.getLogger()
    root_logger.handlers = []

    # Set up logging configuration
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'

    handlers = []

    # File handler
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    handlers.append(file_handler)

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
        handlers.append(console_handler)

    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        datefmt=date_format,
        handlers=handlers
    )

    logger = logging.getLogger(__name__)

    if pipeline_name:
        logger.info(f"{pipeline_name} pipeline initialized")

    return logger


def init_logging(log_file: str, deliverable_no: str) -> None:
    """
    Legacy logging initialization for backward compatibility.

    Args:
        log_file: Path to log file
        deliverable_no: Deliverable/pipeline identifier

    Note:
        This function maintains compatibility with original pipeline code.
        New code should use setup_logging() instead.
    """
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=log_file,
        filemode='a',
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        level=logging.DEBUG
    )
    logging.info(f"{deliverable_no} FULL RUN INITIALIZED\n")
