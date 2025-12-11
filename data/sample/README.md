# Sample Data

This directory contains synthetic Greek documents for testing and demonstration.

## Contents

- **pdfs/**: Sample PDF files (contracts and financial documents)
- **json/**: Mock OCR outputs (JSON format)
- **metadata.json**: Document metadata and ground truth labels

## Documents Generated

- **Contracts (5)**: Greek legal contracts with dates, parties, articles
- **Financial (3)**: Invoices with dates, items, totals

## Date Formats

Documents include various Greek date formats:
- **Textual**: "δωδέκατη (12) του μηνός Μαρτίου (3) του έτους 2020"
- **Numeric**: "15/03/2020"
- **Mixed**: "15 Μαρτίου 2020"

## Usage

```python
from src.common.pdf_utils import get_text_from_pages

# Read PDF
pages = get_text_from_pages('pdfs/contract_001.pdf')
print(f"Pages: {len(pages)}")

# Read JSON OCR
import json
with open('json/contract_001.json') as f:
    data = json.load(f)
    print(data['text'])
```

## Data Characteristics

- **Language**: Greek (Ελληνικά)
- **Encoding**: UTF-8
- **Format**: A4 PDF
- **OCR**: Mock Google Vision API format
- **Content**: Synthetic (not real documents)

## License

This synthetic data is released under CC0 (Public Domain).

## Regeneration

To regenerate samples:

```bash
python generate_samples.py
```
