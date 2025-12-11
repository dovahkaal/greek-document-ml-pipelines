"""Question Answering pipeline for information extraction from Greek documents.

This module implements extractive QA using BERT-based models fine-tuned for Greek text.
It can extract dates, names, and other entities from documents by formulating appropriate questions.
"""

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import datasets
import numpy as np
import pandas as pd
import tensorflow as tf
from transformers import AutoTokenizer, DefaultDataCollator, TFAutoModelForQuestionAnswering

from ..common.config import PipelineConfig
from ..common.model_utils import configure_gpu_memory

logger = logging.getLogger(__name__)


class QuestionAnsweringPipeline:
    """
    BERT-based Question Answering pipeline for Greek document information extraction.

    This pipeline uses extractive QA to find answers to specific questions in Greek documents.
    Common use cases:
    - Date extraction: "Ημερομηνία σύμβασης?"  (Contract date?)
    - Party identification: "Ποιος είναι ο οφειλέτης?" (Who is the debtor?)
    - Document type: "Τύπος εγγράφου?" (Document type?)

    Attributes:
        config: Pipeline configuration
        tokenizer: Tokenizer for Greek BERT
        data_collator: Data collator for preparing batches
        models: Dictionary of QA models for different question types
    """

    def __init__(
        self,
        config: PipelineConfig,
        model_paths: Optional[Dict[str, str]] = None
    ):
        """
        Initialize the QA pipeline.

        Args:
            config: Pipeline configuration
            model_paths: Optional dict mapping question types to model paths
                        e.g., {"contract_date": "models/contract_date_qa"}
        """
        self.config = config

        # Configure GPU
        if config.gpu.enabled:
            configure_gpu_memory(config.gpu.memory_limit_mb)

        # Load tokenizer
        logger.info(f"Loading tokenizer: {config.models.tokenizer}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.models.tokenizer)

        # Data collator
        self.data_collator = DefaultDataCollator(return_tensors="tf")

        # Load models
        self.models = {}
        if model_paths:
            for name, path in model_paths.items():
                try:
                    logger.info(f"Loading QA model '{name}' from: {path}")
                    model = TFAutoModelForQuestionAnswering.from_pretrained(path)
                    self.models[name] = model
                except Exception as e:
                    logger.warning(f"Could not load model '{name}': {e}")

    def _get_feature_answer_indexes(
        self,
        start_logits: np.ndarray,
        end_logits: np.ndarray,
        n_best: int = 10,
        max_answer_length: int = 50,
        confidence_threshold: float = 0.0
    ) -> Dict[str, any]:
        """
        Find the best answer span from start/end logits for a single feature.

        Args:
            start_logits: Logits for answer start positions
            end_logits: Logits for answer end positions
            n_best: Number of top candidates to consider
            max_answer_length: Maximum tokens in answer
            confidence_threshold: Minimum confidence (sigmoid) to consider

        Returns:
            Dict with 'indexes' (start, end) tuple and 'confidence' score
        """
        # Apply sigmoid to get probabilities
        start_probs = 1 / (1 + np.exp(-start_logits))  # Sigmoid
        end_probs = 1 / (1 + np.exp(-end_logits))

        # Get top N start and end indices
        start_indices = np.argsort(start_probs)[-n_best:].tolist()
        end_indices = np.argsort(end_probs)[-n_best:].tolist()

        # Filter by confidence threshold
        start_indices = [i for i in start_indices if start_probs[i] > confidence_threshold]
        end_indices = [i for i in end_indices if end_probs[i] > confidence_threshold]

        # Find valid answer spans
        candidates = []
        if len(start_indices) > 0 and len(end_indices) > 0:
            for start_idx in start_indices:
                for end_idx in end_indices:
                    # Skip invalid spans
                    if end_idx < start_idx:
                        continue
                    if end_idx - start_idx + 1 > max_answer_length:
                        continue

                    # Calculate average confidence
                    confidence = (start_probs[start_idx] + end_probs[end_idx]) / 2

                    candidates.append({
                        'indexes': (start_idx, end_idx),
                        'confidence': confidence
                    })

        # Return best candidate or empty result
        if candidates:
            best = max(candidates, key=lambda x: x['confidence'])
            return {'indexes': best['indexes'], 'confidence': best['confidence']}
        else:
            return {'indexes': (0, 0), 'confidence': 0.0}

    def get_answer_from_features(
        self,
        start_logits: np.ndarray,
        end_logits: np.ndarray,
        features: Dict[str, any],
        from_overflowing: bool = True,
        n_best: int = 10,
        max_answer_length: int = 50,
        confidence_threshold: float = 0.0
    ) -> Dict[str, any]:
        """
        Extract answer from model logits, handling multiple features (text chunks).

        When documents are longer than max_length, they're split into overlapping
        chunks. This method aggregates predictions across all chunks.

        Args:
            start_logits: Start position logits (2D if from_overflowing else 1D)
            end_logits: End position logits (2D if from_overflowing else 1D)
            features: Tokenized features with input_ids, offset_mapping
            from_overflowing: Whether multiple chunks exist for this example
            n_best: Number of candidates to consider per chunk
            max_answer_length: Maximum answer length in tokens
            confidence_threshold: Minimum confidence to consider

        Returns:
            Dict with 'predicted_ids', 'text', 'confidence'
        """
        answers = []

        if from_overflowing:
            # Multiple features (document chunks)
            for i in range(start_logits.shape[0]):
                feature_answer = self._get_feature_answer_indexes(
                    start_logits=start_logits[i],
                    end_logits=end_logits[i],
                    n_best=n_best,
                    max_answer_length=max_answer_length,
                    confidence_threshold=confidence_threshold
                )

                start_idx, end_idx = feature_answer['indexes']

                # Skip empty answers
                if start_idx == 0 and end_idx == 0:
                    continue

                # Skip answers not in context (in question or special tokens)
                offsets = features['offset_mapping'][i]
                if offsets[start_idx] is None or offsets[end_idx] is None:
                    continue

                # Extract token IDs
                input_ids = features['input_ids'][i]
                answer_ids = input_ids[start_idx:end_idx + 1]

                answers.append({
                    'predicted_ids': answer_ids,
                    'confidence': feature_answer['confidence']
                })

        else:
            # Single feature
            feature_answer = self._get_feature_answer_indexes(
                start_logits=start_logits,
                end_logits=end_logits,
                n_best=n_best,
                max_answer_length=max_answer_length,
                confidence_threshold=confidence_threshold
            )

            start_idx, end_idx = feature_answer['indexes']

            if not (start_idx == 0 and end_idx == 0):
                input_ids = features['input_ids']
                answer_ids = input_ids[start_idx:end_idx + 1]

                answers.append({
                    'predicted_ids': answer_ids,
                    'confidence': feature_answer['confidence']
                })

        # Select best answer across all chunks
        if answers:
            best_answer = max(answers, key=lambda x: x['confidence'])
            decoded_text = self.tokenizer.decode(best_answer['predicted_ids'])

            return {
                'predicted_ids': best_answer['predicted_ids'],
                'text': decoded_text,
                'confidence': float(best_answer['confidence'])
            }
        else:
            return {'predicted_ids': [], 'text': '', 'confidence': 0.0}

    def process_squad_format(
        self,
        example: Dict[str, List],
        with_overflow: bool = True,
        stride: int = 32,
        max_length: int = 512,
        extra_columns: Optional[List[str]] = None
    ) -> Dict[str, any]:
        """
        Process examples into SQuAD format for QA models.

        Args:
            example: Dict with 'question', 'context', and optional extra columns
            with_overflow: Whether to split long contexts into chunks
            stride: Overlap between chunks (tokens)
            max_length: Maximum sequence length
            extra_columns: Extra columns to preserve (e.g., ['filename'])

        Returns:
            Tokenized inputs with offset_mapping for answer extraction
        """
        if extra_columns is None:
            extra_columns = []

        # Tokenize question-context pairs
        questions = [q.strip() for q in example['question']]
        inputs = self.tokenizer(
            questions,
            example['context'],
            return_overflowing_tokens=with_overflow,
            stride=stride,
            max_length=max_length,
            padding='max_length',
            truncation='only_second',
            return_offsets_mapping=True
        )

        # Handle overflow mapping
        if with_overflow:
            sample_map = inputs.pop('overflow_to_sample_mapping')

        # Preserve example IDs and extra columns
        example_ids = []
        extra_data = {col: [] for col in extra_columns}

        for i in range(len(inputs['input_ids'])):
            if with_overflow:
                sample_idx = sample_map[i]
                example_ids.append(example['id'][sample_idx])
                for col in extra_columns:
                    extra_data[col].append(example[col][sample_idx])
            else:
                example_ids.append(example['id'][i])
                for col in extra_columns:
                    extra_data[col].append(example[col][i])

            # Mask offset_mapping for question tokens (only keep context offsets)
            sequence_ids = inputs.sequence_ids(i)
            offset = inputs['offset_mapping'][i]
            inputs['offset_mapping'][i] = [
                o if sequence_ids[k] == 1 else None
                for k, o in enumerate(offset)
            ]

        inputs['example_id'] = example_ids
        for col, values in extra_data.items():
            inputs[col] = values

        return inputs

    def extract_answers(
        self,
        contexts: List[str],
        question: str,
        model_name: str = "default",
        confidence_threshold: float = 0.5,
        filenames: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Extract answers from multiple contexts using a QA model.

        Args:
            contexts: List of text contexts to search
            question: Question to ask (in Greek)
            model_name: Name of model to use (must be loaded)
            confidence_threshold: Minimum confidence to return answer
            filenames: Optional filenames for tracking

        Returns:
            DataFrame with columns: [filename, answer, confidence]

        Example:
            >>> answers = pipeline.extract_answers(
            ...     contexts=["Η σύμβαση υπογράφηκε στις 15/03/2020"],
            ...     question="Ημερομηνία σύμβασης?",
            ...     model_name="contract_date"
            ... )
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not loaded. Available: {list(self.models.keys())}")

        model = self.models[model_name]

        if filenames is None:
            filenames = [f"doc_{i}" for i in range(len(contexts))]

        # Prepare dataset
        data = {
            'id': list(range(len(contexts))),
            'question': [question] * len(contexts),
            'context': contexts,
            'filename': filenames
        }

        ds = datasets.Dataset.from_dict(data)
        dataset = ds.map(
            lambda ex: self.process_squad_format(
                ex,
                with_overflow=True,
                extra_columns=['filename']
            ),
            batched=True,
            remove_columns=ds.column_names
        )

        # Prepare TF dataset
        tf_ds = model.prepare_tf_dataset(
            dataset,
            collate_fn=self.data_collator,
            shuffle=False,
            batch_size=self.config.processing.batch_size
        )

        # Predict
        logger.info(f"Running QA inference on {len(contexts)} contexts")
        predictions = model.predict(tf_ds, verbose=0)

        # Group predictions by filename
        indices_by_file = defaultdict(list)
        for i, item in enumerate(dataset):
            indices_by_file[item['filename']].append(i)

        # Extract answers
        results = []
        for filename in indices_by_file:
            pred_indices = indices_by_file[filename]

            start_logits = predictions['start_logits'][pred_indices]
            end_logits = predictions['end_logits'][pred_indices]
            features = dataset[pred_indices]

            answer = self.get_answer_from_features(
                start_logits=start_logits,
                end_logits=end_logits,
                features=features,
                from_overflowing=True,
                confidence_threshold=confidence_threshold
            )

            results.append({
                'filename': filename,
                'answer': answer['text'],
                'confidence': answer['confidence']
            })

        return pd.DataFrame(results)
