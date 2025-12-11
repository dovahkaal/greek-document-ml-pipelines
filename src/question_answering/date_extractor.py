"""Date extraction from Greek documents using Question Answering models.

This module provides a specialized interface for extracting dates from Greek
legal and financial documents.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

from .qa_pipeline import QuestionAnsweringPipeline
from ..common.config import PipelineConfig
from ..common.pdf_utils import get_text_from_json

logger = logging.getLogger(__name__)


class DateExtractor:
    """
    Specialized date extractor for Greek documents.

    Uses QA models fine-tuned for extracting various date types from Greek text:
    - Contract dates (Ημερομηνία σύμβασης)
    - Addendum dates (Ημερομηνία πρόσθετης πράξης)
    - Application dates (Ημερομηνία αίτησης)

    Attributes:
        qa_pipeline: Underlying QA pipeline
        date_questions: Mapping of date types to Greek questions
    """

    # Standard Greek date questions
    DATE_QUESTIONS = {
        'contract': "Ημερομηνία σύμβασης ?",
        'addendum': "Ημερομηνία πρόσθετης πράξης ?",
        'application': "Ημερομηνία αίτησης ?",
        'delivery': "Ημερομηνία επίδοσης ?",
        'judgment': "Ημερομηνία απόφασης ?",
    }

    def __init__(
        self,
        config: PipelineConfig,
        model_paths: Optional[Dict[str, str]] = None
    ):
        """
        Initialize date extractor.

        Args:
            config: Pipeline configuration
            model_paths: Optional dict mapping date types to model paths
                        e.g., {"contract": "models/contract_date_qa"}
        """
        self.config = config
        self.qa_pipeline = QuestionAnsweringPipeline(config, model_paths)
        self.date_questions = self.DATE_QUESTIONS.copy()

    def add_custom_question(self, name: str, question: str) -> None:
        """
        Add a custom date question.

        Args:
            name: Identifier for this question type
            question: Greek question text

        Example:
            >>> extractor.add_custom_question(
            ...     'custom_date',
            ...     'Πότε υπογράφηκε το έγγραφο?'
            ... )
        """
        self.date_questions[name] = question
        logger.info(f"Added custom question '{name}': {question}")

    def extract_dates_from_text(
        self,
        texts: List[str],
        date_type: str = 'contract',
        confidence_threshold: float = 0.5,
        filenames: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Extract dates from text contexts.

        Args:
            texts: List of text contexts
            date_type: Type of date to extract (must be in date_questions)
            confidence_threshold: Minimum confidence threshold
            filenames: Optional filenames for tracking

        Returns:
            DataFrame with [filename, date, confidence]

        Example:
            >>> df = extractor.extract_dates_from_text(
            ...     texts=["Σύμβαση της 15ης Μαρτίου 2020"],
            ...     date_type='contract'
            ... )
        """
        if date_type not in self.date_questions:
            raise ValueError(
                f"Unknown date_type '{date_type}'. "
                f"Available: {list(self.date_questions.keys())}"
            )

        question = self.date_questions[date_type]

        # Use QA pipeline
        results = self.qa_pipeline.extract_answers(
            contexts=texts,
            question=question,
            model_name=date_type,
            confidence_threshold=confidence_threshold,
            filenames=filenames
        )

        # Rename 'answer' to 'date' for clarity
        results = results.rename(columns={'answer': 'date'})

        return results

    def extract_dates_from_json(
        self,
        json_dir: Union[str, Path],
        filenames: List[str],
        date_type: str = 'contract',
        confidence_threshold: float = 0.5,
        batch_size: int = 1000
    ) -> pd.DataFrame:
        """
        Extract dates from JSON OCR files.

        Args:
            json_dir: Directory containing JSON files
            filenames: List of JSON filenames to process
            date_type: Type of date to extract
            confidence_threshold: Minimum confidence
            batch_size: Process files in batches

        Returns:
            DataFrame with extraction results

        Example:
            >>> df = extractor.extract_dates_from_json(
            ...     json_dir='/path/to/json',
            ...     filenames=['doc1.json', 'doc2.json'],
            ...     date_type='contract'
            ... )
        """
        all_results = []

        # Process in batches
        for i in range(0, len(filenames), batch_size):
            batch_files = filenames[i:i + batch_size]

            logger.info(f"Processing batch {i//batch_size + 1}: {len(batch_files)} files")

            # Load texts from JSON
            df = get_text_from_json(json_dir, batch_files)

            if df.empty:
                logger.warning(f"No data loaded from batch {i//batch_size + 1}")
                continue

            # Extract dates
            batch_results = self.extract_dates_from_text(
                texts=df['text'].tolist(),
                date_type=date_type,
                confidence_threshold=confidence_threshold,
                filenames=df['filename'].tolist()
            )

            all_results.append(batch_results)

        if all_results:
            return pd.concat(all_results, ignore_index=True)
        else:
            return pd.DataFrame(columns=['filename', 'date', 'confidence'])

    @staticmethod
    def validate_date_format(
        date_string: str,
        date_format: str = "%d/%m/%Y",
        min_year: int = 1950,
        max_year: int = 2030
    ) -> bool:
        """
        Validate if a date string is in correct format and reasonable range.

        Args:
            date_string: Date string to validate
            date_format: Expected date format
            min_year: Minimum valid year
            max_year: Maximum valid year

        Returns:
            True if valid, False otherwise

        Example:
            >>> DateExtractor.validate_date_format("15/03/2020")
            True
            >>> DateExtractor.validate_date_format("32/13/2020")
            False
        """
        try:
            date_obj = datetime.strptime(date_string, date_format)
            if min_year <= date_obj.year <= max_year:
                return True
            return False
        except ValueError:
            return False

    def extract_and_validate(
        self,
        texts: List[str],
        date_type: str = 'contract',
        confidence_threshold: float = 0.5,
        filenames: Optional[List[str]] = None,
        date_format: str = "%d/%m/%Y"
    ) -> pd.DataFrame:
        """
        Extract dates and add validation column.

        Args:
            texts: Text contexts
            date_type: Date type to extract
            confidence_threshold: Minimum confidence
            filenames: Optional filenames
            date_format: Expected date format for validation

        Returns:
            DataFrame with [filename, date, confidence, is_valid]
        """
        results = self.extract_dates_from_text(
            texts=texts,
            date_type=date_type,
            confidence_threshold=confidence_threshold,
            filenames=filenames
        )

        # Add validation column
        results['is_valid'] = results['date'].apply(
            lambda x: self.validate_date_format(x, date_format)
        )

        return results
