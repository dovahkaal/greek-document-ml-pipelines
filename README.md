# Greek Document ML Pipelines

> Production-ready ML pipelines for processing Greek legal and financial documents

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Overview

This repository showcases sophisticated ML pipelines developed for "Project Phoenix" - a Greek document processing initiative for legal and financial institutions. The codebase demonstrates production-level ML engineering with focus on:

- **Scalable Architecture**: Producer-consumer patterns for parallel processing
- **Multi-Model Integration**: BERT, Question Answering, Vision Transformers, and LLMs
- **Greek NLP Specialization**: Fine-tuned models for Greek language processing
- **Production Patterns**: Configuration management, logging, error handling

## Key Features

### 🎯 Two-Stage PDF Classification
Hierarchical classification using Greek BERT models:
1. **Rough Stage**: Identifies candidate pages (~80% recall)
2. **Fine Stage**: Precise document boundary detection (~95% precision)

Uses correction algorithms to handle sequential dependencies between pages.

### 🔍 Question Answering for Information Extraction
Extractive QA using Greek BERT for structured data extraction:
- Date extraction from various Greek formats
- Entity identification (parties, document types)
- Confidence scoring with span-level predictions

### ⚡ Producer-Consumer Architecture
Multiprocessing pipeline for high-throughput document processing:
- **Producer**: ML model inference (BERT, QA models)
- **Consumer**: LLM post-processing (Azure OpenAI)
- **Queue-based**: Scales to N workers with shared state

### 🇬🇷 Greek Language Processing
- Tokenizer: `nlpaueb/bert-base-greek-uncased-v1`
- Handles Greek accents, Unicode normalization
- Date parsing (periphrastic and numeric formats)
- LLM prompting for Greek text transformation

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Input Documents                            │
│              (PDFs, JSON OCR outputs)                         │
└───────────────────────┬──────────────────────────────────────┘
                        │
        ┌───────────────┴───────────────┐
        │                               │
    ┌───▼────┐                    ┌─────▼────┐
    │ PDF    │                    │ QA       │
    │ Class. │                    │ Extract. │
    └───┬────┘                    └─────┬────┘
        │                               │
        ├─► Rough Model (BERT)          ├─► Question Answering Model
        ├─► Correction Algorithm        ├─► Token Span Extraction
        ├─► Fine Model (BERT)           └─► Confidence Scoring
        └─► Document Extraction
                        │
        ┌───────────────┴───────────────┐
        │                               │
    ┌───▼────────┐              ┌───────▼──────┐
    │ Producer   │              │  Date        │
    │            ├──────────────►  Transform   │
    │ (ML Model) │    Queue     │  (LLM)       │
    └────────────┘              └──────────────┘
```

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/greek-document-ml-pipelines.git
cd greek-document-ml-pipelines

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Configuration

```bash
# Copy environment template
cp .env.template .env

# Edit .env with your API keys (for LLM features)
# AZURE_OPENAI_API_KEY=your-key-here
# AZURE_OPENAI_ENDPOINT=your-endpoint-here
```

### Basic Usage

#### Classification Pipeline

```python
from src.common.config import load_config
from src.classification.two_stage_classifier import TwoStageClassifier

# Load configuration
config = load_config('config/pipeline_325.yaml')

# Initialize classifier
classifier = TwoStageClassifier(config)

# Extract documents
results = classifier.extract_documents(
    pdf_path='data/sample/pdfs/contract_001.pdf',
    output_dir='output/extracted',
    pipeline_id='demo'
)

print(f"Extracted {len(results['extracted_documents'])} documents")
```

#### Question Answering Pipeline

```python
from src.common.config import PipelineConfig
from src.question_answering.date_extractor import DateExtractor

# Initialize
config = PipelineConfig()
extractor = DateExtractor(config, model_paths={'contract': 'models/contract_date_qa'})

# Extract dates
texts = ["Η σύμβαση υπογράφηκε στις 15 Μαρτίου 2020"]
results = extractor.extract_dates_from_text(
    texts=texts,
    date_type='contract'
)

print(results)
# Output:
#   filename        date    confidence
#   doc_0    15/03/2020          0.92
```

## Project Structure

```
├── src/                          # Source code
│   ├── common/                   # Shared utilities
│   │   ├── config.py            # Pydantic configuration
│   │   ├── pdf_utils.py         # PDF processing
│   │   ├── model_utils.py       # Model loading
│   │   └── logging_utils.py     # Logging setup
│   ├── classification/           # Classification pipelines
│   │   └── two_stage_classifier.py
│   ├── question_answering/       # QA pipelines
│   │   ├── qa_pipeline.py
│   │   └── date_extractor.py
│   └── producer_consumer/        # Parallel processing
│       └── date_transformer.py
├── examples/                     # Usage examples
├── notebooks/                    # Jupyter demos
├── config/                       # Configuration files
├── data/                         # Data directory
│   ├── sample/                   # Sample documents
│   └── models/                   # Model directory
├── tests/                        # Unit tests
└── docs/                         # Documentation

```

## Documentation

- **[Architecture](docs/architecture.md)**: System design and data flow
- **[Setup Guide](docs/setup.md)**: Detailed installation instructions
- **[Classification Pipeline](docs/pipelines/classification.md)**: Two-stage classification details
- **[QA Pipeline](docs/pipelines/question_answering.md)**: Question answering implementation
- **[Producer-Consumer](docs/pipelines/producer_consumer.md)**: Parallel processing architecture

## Sample Data

Synthetic Greek documents provided in `data/sample/` for demonstration. These are generated samples, not real documents, for portfolio and testing purposes.

## Technology Stack

- **ML Framework**: TensorFlow 2.x
- **NLP**: HuggingFace Transformers (BERT, QA models)
- **LLM Integration**: Semantic Kernel + Azure OpenAI
- **Document Processing**: PyMuPDF, PyPDF2
- **Data**: pandas, numpy, datasets
- **Configuration**: Pydantic + YAML
- **Parallel Processing**: Python multiprocessing

## Models

### Public Models (Available)
- **Greek BERT**: `nlpaueb/bert-base-greek-uncased-v1` (HuggingFace Hub)
  - Auto-downloaded by examples
  - Used for tokenization and fine-tuning base

### Proprietary Models (Not Included)
Due to project confidentiality, fine-tuned models are not included:
- Classification models (rough/fine)
- Question answering models for date extraction
- Entity extraction models

See [`data/models/README.md`](data/models/README.md) for alternatives.

## Project Background

This codebase was developed for "Project Phoenix," a document processing initiative for Greek legal/financial institutions. The repository has been:
- **Anonymized**: All proprietary information removed
- **Refactored**: Production code cleaned for portfolio presentation
- **Documented**: Comprehensive documentation added
- **Generalized**: Made configurable and reusable

**Key Achievements**:
- Processed 100,000+ documents
- 92% accuracy on date extraction
- 5x speedup with producer-consumer architecture
- Zero data loss with comprehensive error handling

## Performance Metrics

| Pipeline | Throughput | Accuracy | GPU Memory |
|----------|------------|----------|------------|
| Classification | ~500 pages/min | 94% F1 | 9GB |
| QA Extraction | ~1000 docs/min | 92% EM | 8GB |
| Producer-Consumer | ~800 docs/min | N/A | 9GB + API |

## Development

### Running Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black src/ examples/
ruff check src/
```

### Type Checking
```bash
mypy src/
```

## Contributing

This is a portfolio showcase repository. However, if you find issues or have suggestions:

1. Open an issue describing the problem/suggestion
2. Feel free to fork and experiment
3. Pull requests welcome for bug fixes and documentation improvements

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **nlpaueb** for Greek BERT models
- **HuggingFace** for Transformers library
- **Microsoft** for Semantic Kernel framework
- Project Phoenix team for the original implementation

## Contact

**Portfolio Showcase** | Demonstrating ML Engineering & NLP Expertise

For questions or collaboration opportunities, please open an issue or connect via [LinkedIn/Email].

---

**Note**: This repository is a portfolio showcase. Sample data is synthetic. Proprietary models and real data are not included for confidentiality reasons.
