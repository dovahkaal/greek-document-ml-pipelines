# Models Directory

This directory contains ML models used by the pipelines.

## Directory Structure

```
models/
├── classification/
│   ├── rough_model/        # Rough classification BERT model
│   └── fine_model/         # Fine classification BERT model
├── qa/
│   ├── contract_date/      # Contract date extraction model
│   ├── addendum_date/      # Addendum date extraction model
│   └── entity_extract/     # Entity extraction model
└── vision/
    └── vit_classifier/     # Vision Transformer model
```

## Required Models

### 1. Public Models (Available)

#### Greek BERT Base
- **Model**: `nlpaueb/bert-base-greek-uncased-v1`
- **Source**: [HuggingFace Hub](https://huggingface.co/nlpaueb/bert-base-greek-uncased-v1)
- **Usage**: Tokenization and base model for fine-tuning
- **Installation**: Auto-downloaded by Transformers library

```python
from transformers import AutoTokenizer, TFBertModel

tokenizer = AutoTokenizer.from_pretrained("nlpaueb/bert-base-greek-uncased-v1")
model = TFBertModel.from_pretrained("nlpaueb/bert-base-greek-uncased-v1")
```

### 2. Proprietary Models (Not Included)

The following models were fine-tuned for Project Phoenix but cannot be shared due to confidentiality:

#### Classification Models
- **Rough Model**: BERT fine-tuned for initial page filtering
  - Architecture: BERT-base-greek + classification head
  - Training data: 50,000+ labeled Greek document pages
  - Performance: 94% F1 score

- **Fine Model**: BERT fine-tuned for precise boundary detection
  - Architecture: BERT-base-greek + binary classification head
  - Training data: 20,000+ document boundaries
  - Performance: 96% precision, 92% recall

#### Question Answering Models
- **Contract Date QA**: Extractive QA for contract dates
  - Architecture: BERT-base-greek + QA head (start/end tokens)
  - Training data: 10,000+ Greek contracts with labeled dates
  - Performance: 92% Exact Match, 95% F1

- **Addendum Date QA**: Extractive QA for addendum dates
  - Similar architecture to Contract Date QA
  - Specialized for "Πρόσθετη Πράξη" documents

## Alternatives for Running the Pipelines

Since proprietary models are not available, here are alternatives:

### Option 1: Use Public Models Only (Demo Mode)
Run the pipelines with public Greek BERT for demonstration purposes:
- Tokenization and preprocessing will work
- Model inference will require modification
- Good for understanding the architecture

### Option 2: Fine-Tune Your Own Models
Train your own models using Greek datasets:

**For Classification:**
- Dataset: Greek document classification datasets (e.g., legal document corpora)
- Framework: HuggingFace Transformers
- Base model: `nlpaueb/bert-base-greek-uncased-v1`
- Training: Binary classification for page filtering

**For QA:**
- Dataset: Greek SQuAD-style datasets or create your own
- Framework: HuggingFace Transformers QA examples
- Base model: `nlpaueb/bert-base-greek-uncased-v1`
- Training: Extractive QA with start/end token prediction

### Option 3: Adapt Code for Other Languages
Modify the pipelines for other languages:
- Replace Greek BERT with language-specific BERT
- Adjust tokenization and preprocessing
- Modify prompts for LLM date transformation

## Model Requirements

All models in this project require:
- **Python**: 3.8+
- **TensorFlow**: 2.10+
- **Transformers**: 4.30+
- **GPU Memory**: 8-10GB recommended
- **Disk Space**: ~2GB per model

## Training Information (For Reference)

Original models were trained with:
- **Hardware**: NVIDIA A100 40GB
- **Framework**: TensorFlow 2.10 + HuggingFace Transformers
- **Optimization**: AdamW optimizer, learning rate 2e-5
- **Batch Size**: 16-32 (depending on model)
- **Epochs**: 3-5 with early stopping
- **Validation**: 10% holdout set

## License & Usage

- **Public Models**: Apache 2.0 (HuggingFace Hub)
- **Proprietary Models**: Not included - confidential
- **Code**: MIT License (see repository LICENSE)

## Contact

For questions about model architecture or training approaches:
- Open an issue in the repository
- Refer to the paper/documentation (if available)
- Contact via [LinkedIn/Email]

---

**Note**: This is a portfolio showcase repository. The absence of proprietary models does not diminish the value of the architecture, code quality, and engineering practices demonstrated in this project.
