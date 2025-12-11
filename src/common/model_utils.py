"""Model loading and preprocessing utilities."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import datasets
import tensorflow as tf
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def configure_gpu_memory(memory_limit_mb: Optional[int] = None) -> None:
    """
    Configure GPU memory allocation for TensorFlow.

    Args:
        memory_limit_mb: Memory limit in megabytes. If None, uses dynamic allocation.

    Example:
        >>> configure_gpu_memory(9216)  # 9GB limit
        >>> configure_gpu_memory()  # Dynamic allocation
    """
    gpus = tf.config.list_physical_devices('GPU')

    if not gpus:
        logger.info("No GPU devices found. Running on CPU.")
        return

    try:
        if memory_limit_mb:
            # Set memory limit
            tf.config.set_logical_device_configuration(
                gpus[0],
                [tf.config.LogicalDeviceConfiguration(memory_limit=memory_limit_mb)]
            )
            logger.info(f"GPU memory limit set to {memory_limit_mb}MB")
        else:
            # Enable memory growth (dynamic allocation)
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"GPU memory growth enabled for {len(gpus)} device(s)")
    except RuntimeError as e:
        logger.error(f"Error configuring GPU: {e}")


def preprocess_examples(
    examples: Dict[str, Any],
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    padding: str = 'max_length',
    truncation: bool = True
) -> Dict[str, Any]:
    """
    Preprocess text examples for BERT-style models.

    Args:
        examples: Dictionary with 'text' key containing list of texts
        tokenizer: HuggingFace tokenizer instance
        max_length: Maximum sequence length
        padding: Padding strategy ('max_length' or 'longest')
        truncation: Whether to truncate long sequences

    Returns:
        Dictionary with tokenized inputs (input_ids, attention_mask, token_type_ids)

    Example:
        >>> tokenizer = AutoTokenizer.from_pretrained("nlpaueb/bert-base-greek-uncased-v1")
        >>> examples = {'text': ['Αυτό είναι ένα κείμενο', 'Άλλο κείμενο']}
        >>> inputs = preprocess_examples(examples, tokenizer)
        >>> print(inputs.keys())
        dict_keys(['input_ids', 'attention_mask', 'token_type_ids'])
    """
    inputs = tokenizer(
        examples['text'],
        padding=padding,
        max_length=max_length,
        truncation=truncation,
        return_tensors='tf',
        verbose=0
    )
    return inputs


def load_model_safe(
    model_path: Union[str, Path],
    model_class: Any,
    fallback: bool = True
) -> Optional[Any]:
    """
    Safely load a TensorFlow model with error handling.

    Args:
        model_path: Path to the model directory
        model_class: Model class (e.g., TFBertForSequenceClassification)
        fallback: Whether to continue on error or raise

    Returns:
        Loaded model or None if loading failed and fallback=True

    Example:
        >>> from transformers import TFBertForSequenceClassification
        >>> model = load_model_safe(
        ...     "models/classifier",
        ...     TFBertForSequenceClassification
        ... )
    """
    model_path = Path(model_path)

    if not model_path.exists():
        msg = f"Model path does not exist: {model_path}"
        if fallback:
            logger.error(msg)
            return None
        else:
            raise FileNotFoundError(msg)

    try:
        logger.info(f"Loading model from {model_path}")
        model = model_class.from_pretrained(str(model_path))
        logger.info(f"Model loaded successfully")
        return model
    except Exception as e:
        msg = f"Error loading model from {model_path}: {e}"
        if fallback:
            logger.error(msg)
            return None
        else:
            raise RuntimeError(msg)


def create_tf_dataset(
    examples: Dict[str, Any],
    batch_size: int = 16,
    shuffle: bool = False
) -> tf.data.Dataset:
    """
    Create a TensorFlow dataset from preprocessed examples.

    Args:
        examples: Dictionary with input_ids, attention_mask, token_type_ids
        batch_size: Batch size for the dataset
        shuffle: Whether to shuffle the dataset

    Returns:
        TensorFlow Dataset ready for model.predict()

    Example:
        >>> inputs = preprocess_examples(examples, tokenizer)
        >>> tf_dataset = create_tf_dataset(inputs, batch_size=32)
        >>> predictions = model.predict(tf_dataset)
    """
    dataset = tf.data.Dataset.from_tensor_slices(
        dict(
            input_ids=examples['input_ids'],
            attention_mask=examples['attention_mask'],
            token_type_ids=examples['token_type_ids']
        )
    )

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(examples['input_ids']))

    dataset = dataset.batch(batch_size)
    return dataset


def disable_progress_bars() -> None:
    """Disable progress bars for datasets and transformers."""
    datasets.disable_progress_bar()
    # Suppress TensorFlow warnings
    tf.get_logger().setLevel('ERROR')
