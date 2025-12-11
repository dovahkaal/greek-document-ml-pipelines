"""Two-stage PDF classification pipeline for document extraction.

This module implements a sophisticated two-stage classification approach:
1. Rough Classification: Identify candidate pages likely to contain target content
2. Fine Classification: Precisely identify document boundaries within candidate pages
"""

import copy
import logging
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import datasets
import numpy as np
import pandas as pd
import tensorflow as tf
from PyPDF2 import PdfReader, PdfWriter
from transformers import AutoTokenizer

from ..common.config import PipelineConfig
from ..common.model_utils import configure_gpu_memory, create_tf_dataset, preprocess_examples
from ..common.pdf_utils import get_text_from_pages

logger = logging.getLogger(__name__)


class TwoStageClassifier:
    """
    Two-stage BERT-based PDF classifier for document extraction.

    This classifier uses a two-stage approach:
    1. **Rough Stage**: Identifies pages likely to contain target documents
    2. **Fine Stage**: Precisely segments documents within identified pages

    Attributes:
        config: Pipeline configuration
        tokenizer: HuggingFace tokenizer for Greek text
        rough_model: TensorFlow model for rough classification
        fine_model: TensorFlow model for fine classification
    """

    def __init__(self, config: PipelineConfig):
        """
        Initialize the two-stage classifier.

        Args:
            config: Pipeline configuration with model paths and thresholds
        """
        self.config = config

        # Configure GPU
        if config.gpu.enabled:
            configure_gpu_memory(config.gpu.memory_limit_mb)

        # Load tokenizer
        logger.info(f"Loading tokenizer: {config.models.tokenizer}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.models.tokenizer)

        # Load models (will be None if paths not provided or models don't exist)
        self.rough_model = None
        self.fine_model = None

        if config.models.rough_model_path:
            try:
                from transformers import TFBertForSequenceClassification
                rough_path = Path(config.models.base_dir) / config.models.rough_model_path
                logger.info(f"Loading rough model from: {rough_path}")
                self.rough_model = TFBertForSequenceClassification.from_pretrained(str(rough_path))
            except Exception as e:
                logger.warning(f"Could not load rough model: {e}")

        if config.models.fine_model_path:
            try:
                from transformers import TFBertForSequenceClassification
                fine_path = Path(config.models.base_dir) / config.models.fine_model_path
                logger.info(f"Loading fine model from: {fine_path}")
                self.fine_model = TFBertForSequenceClassification.from_pretrained(str(fine_path))
            except Exception as e:
                logger.warning(f"Could not load fine model: {e}")

    def correct_rough_preds(
        self,
        predictions: np.ndarray,
        threshold: Optional[float] = None,
        sub_threshold: Optional[float] = None
    ) -> np.ndarray:
        """
        Apply sequential correction to rough predictions.

        This algorithm adjusts predictions based on neighboring pages:
        if a page's neighbors have high confidence, boost the current page's confidence.

        Args:
            predictions: Array of prediction scores (0-1) for each page
            threshold: Main threshold for high-confidence predictions
            sub_threshold: Sub-threshold for boosting neighboring pages

        Returns:
            Corrected predictions array

        Example:
            >>> preds = np.array([0.9, 0.6, 0.3, 0.9])
            >>> corrected = classifier.correct_rough_preds(preds)
            >>> # Middle pages get boosted due to neighbors
        """
        if threshold is None:
            threshold = self.config.thresholds.algo_threshold
        if sub_threshold is None:
            sub_threshold = self.config.thresholds.algo_sub_threshold

        preds = deepcopy(predictions)

        for i in range(len(preds)):
            # Check previous page
            if i > 0 and predictions[i-1] > threshold and predictions[i] > sub_threshold:
                preds[i] = 1.0

            # Check next page
            if i < len(predictions)-1 and predictions[i+1] > threshold and predictions[i] > sub_threshold:
                preds[i] = 1.0

        return preds

    def fine_separate(self, predictions: List[bool]) -> List[List[int]]:
        """
        Segment pages into separate documents based on fine classification.

        Uses a state machine to identify document boundaries. The first True prediction
        indicates a document start; subsequent pages belong to that document until
        the next True prediction.

        Args:
            predictions: List of boolean predictions indicating document start pages

        Returns:
            List of page groups, where each group is a list of page indices

        Example:
            >>> predictions = [True, False, False, True, False]
            >>> groups = classifier.fine_separate(predictions)
            >>> print(groups)  # [[0, 1, 2], [3, 4]]
        """
        groups = {}
        output = []
        start = True
        current_level = 65  # ASCII code for 'A'
        m_array = copy.deepcopy(predictions)

        # Toggle first True to False for algorithm to work correctly
        try:
            toggle_index = m_array.index(True)
            m_array[toggle_index] = False
        except ValueError:
            pass

        # Group pages by document
        for index, item in enumerate(m_array):
            if item:
                start = True
                current_level += 1

            if start:
                groups[index] = chr(current_level)

        # Convert groups to page lists
        unique_values = sorted(set(groups.values()))
        for value in unique_values:
            output.append([k for k, v in groups.items() if v == value])

        # If no first page found, return all pages as one document
        if len(output) == 0:
            output = [list(range(len(predictions)))]

        return output

    def extract_fine_pdf_pages(
        self,
        pdf_kept_pages: List,
        kept_page_nums: List[List[int]],
        output_dir: Path,
        filename: str,
        pipeline_id: str
    ) -> List[str]:
        """
        Extract and save PDF pages as separate documents.

        Args:
            pdf_kept_pages: List of PyPDF2 page objects to extract
            kept_page_nums: List of page number groups (each group = one document)
            output_dir: Directory to save extracted PDFs
            filename: Base filename for output files
            pipeline_id: Pipeline identifier for filename

        Returns:
            List of paths to created PDF files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        created_files = []

        for i, page_range in enumerate(kept_page_nums):
            try:
                pdf_writer = PdfWriter()

                for page_num in page_range:
                    pdf_writer.add_page(pdf_kept_pages[int(page_num)])

                output_path = output_dir / f"{filename}_{pipeline_id}_{i+1}.pdf"

                with open(output_path, 'wb') as f:
                    pdf_writer.write(f)

                created_files.append(str(output_path))
                logger.debug(f"Created: {output_path}")

            except Exception as e:
                logger.error(f"Error extracting pages for {filename}, group {i+1}: {e}")
                continue

        return created_files

    def rough_classify(
        self,
        pdf_path: Union[str, Path],
        threshold: Optional[float] = None
    ) -> Tuple[Optional[np.ndarray], Optional[List[str]]]:
        """
        Perform rough classification on PDF pages.

        Args:
            pdf_path: Path to PDF file
            threshold: Confidence threshold (uses config default if None)

        Returns:
            Tuple of (kept_page_indices, all_text_pages) or (None, None) on error
        """
        if threshold is None:
            threshold = self.config.thresholds.rough_threshold

        if self.rough_model is None:
            raise ValueError("Rough model not loaded. Cannot perform classification.")

        pdf_path = Path(pdf_path)

        # Extract text from all pages
        all_text_pages = get_text_from_pages(pdf_path)
        if all_text_pages is None:
            logger.error(f"Could not extract text from: {pdf_path}")
            return None, None

        # Create dataset
        fds = datasets.Dataset.from_dict({'text': all_text_pages})
        inputs = fds.map(
            lambda ex: preprocess_examples(ex, self.tokenizer),
            batched=True
        )

        # Create TensorFlow dataset
        tf_ds = create_tf_dataset(inputs, batch_size=self.config.processing.batch_size)

        # Predict
        logger.debug(f"Running rough classification on {len(all_text_pages)} pages")
        predictions = self.rough_model.predict(tf_ds, verbose=0)
        confidences = tf.nn.sigmoid(predictions.logits[:])
        confidences_np = confidences.numpy().flatten()

        # Apply correction algorithm
        corrected = self.correct_rough_preds(confidences_np)

        # Get pages above threshold
        kept_pages = np.where(corrected > threshold)[0]

        logger.info(f"Rough classification: {len(kept_pages)}/{len(all_text_pages)} pages kept")

        return kept_pages, all_text_pages

    def fine_classify(
        self,
        kept_page_texts: List[str],
        threshold: Optional[float] = None
    ) -> List[List[int]]:
        """
        Perform fine classification on selected pages.

        Args:
            kept_page_texts: List of text from pages to classify
            threshold: Confidence threshold

        Returns:
            List of page groups (document boundaries)
        """
        if threshold is None:
            threshold = self.config.thresholds.fine_threshold

        if self.fine_model is None:
            raise ValueError("Fine model not loaded. Cannot perform classification.")

        # Create dataset
        fds = datasets.Dataset.from_dict({'text': kept_page_texts})
        inputs = fds.map(
            lambda ex: preprocess_examples(ex, self.tokenizer),
            batched=True
        )

        # Create TensorFlow dataset
        tf_ds = create_tf_dataset(inputs, batch_size=self.config.processing.batch_size)

        # Predict
        logger.debug(f"Running fine classification on {len(kept_page_texts)} pages")
        predictions = self.fine_model.predict(tf_ds, verbose=0)
        confidences = tf.nn.sigmoid(predictions.logits[:])
        confidences_np = confidences.numpy().flatten()

        # Get boolean labels
        fine_labels = (confidences_np > threshold).tolist()

        # Separate into document groups
        separated_groups = self.fine_separate(fine_labels)

        logger.info(f"Fine classification: {len(separated_groups)} documents identified")

        return separated_groups

    def extract_documents(
        self,
        pdf_path: Union[str, Path],
        output_dir: Union[str, Path],
        pipeline_id: str = "extracted"
    ) -> Dict[str, any]:
        """
        Full pipeline: extract documents from PDF using two-stage classification.

        Args:
            pdf_path: Path to input PDF
            output_dir: Directory for extracted PDFs
            pipeline_id: Identifier for output filenames

        Returns:
            Dictionary with extraction results and metadata
        """
        pdf_path = Path(pdf_path)
        output_dir = Path(output_dir)

        results = {
            'original_file': str(pdf_path),
            'total_pages': 0,
            'kept_pages_count': 0,
            'extracted_documents': [],
            'success': False,
            'error': None
        }

        try:
            # Rough classification
            kept_page_nums, all_text_pages = self.rough_classify(pdf_path)

            if kept_page_nums is None or len(kept_page_nums) == 0:
                logger.info(f"No pages kept after rough classification: {pdf_path}")
                results['total_pages'] = len(all_text_pages) if all_text_pages else 0
                results['success'] = True
                return results

            results['total_pages'] = len(all_text_pages)
            results['kept_pages_count'] = len(kept_page_nums)

            # Extract page objects and texts
            pdf_reader = PdfReader(str(pdf_path))
            pdf_kept_pages = []
            kept_page_texts = []

            for page_num in kept_page_nums:
                kept_page_texts.append(all_text_pages[int(page_num)])
                pdf_kept_pages.append(pdf_reader.pages[int(page_num)])

            # Fine classification
            separated_groups = self.fine_classify(kept_page_texts)

            # Extract PDFs
            created_files = self.extract_fine_pdf_pages(
                pdf_kept_pages=pdf_kept_pages,
                kept_page_nums=separated_groups,
                output_dir=output_dir,
                filename=pdf_path.stem,
                pipeline_id=pipeline_id
            )

            # Build results
            for i, (group, filepath) in enumerate(zip(separated_groups, created_files)):
                actual_page_nums = [kept_page_nums[idx] for idx in group]
                results['extracted_documents'].append({
                    'file': filepath,
                    'page_count': len(group),
                    'start_page': int(actual_page_nums[0]) + 1,  # 1-indexed
                    'end_page': int(actual_page_nums[-1]) + 1
                })

            results['success'] = True
            logger.info(f"Extracted {len(created_files)} documents from {pdf_path.name}")

        except Exception as e:
            logger.error(f"Error processing {pdf_path}: {e}")
            results['error'] = str(e)

        return results
