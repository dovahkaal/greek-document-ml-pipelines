"""PDF processing utilities for document pipelines."""

import json
from pathlib import Path
from typing import List, Optional, Union

import fitz  # PyMuPDF
import pandas as pd


def get_text_from_pages(pdf_filename: Union[str, Path]) -> Optional[List[str]]:
    """
    Extract text from all pages of a PDF file.

    Args:
        pdf_filename: Path to the PDF file (str or Path object)

    Returns:
        List of texts, one item per page, or None if file doesn't exist

    Example:
        >>> pages = get_text_from_pages("document.pdf")
        >>> print(f"Found {len(pages)} pages")
        >>> print(pages[0][:100])  # First 100 chars of page 1
    """
    text_pages = []

    # Convert to Path object and resolve
    try:
        filename = str(Path(pdf_filename).resolve())
    except (AttributeError, TypeError):
        filename = str(pdf_filename)

    # Check if file exists
    if not Path(filename).exists():
        return None

    try:
        with fitz.open(filename) as doc:
            for page in doc:
                text_pages.append(page.get_text())
        return text_pages
    except Exception as e:
        raise RuntimeError(f"Error reading PDF {filename}: {e}")


def get_text_from_json(
    data_folder: Union[str, Path],
    filenames: List[str]
) -> pd.DataFrame:
    """
    Extract text from JSON OCR output files.

    Used for processing Google OCR or other JSON-based text extraction outputs.

    Args:
        data_folder: Directory containing JSON files
        filenames: List of JSON filenames to process

    Returns:
        DataFrame with columns: [docid, filepath, filename, text]

    Example:
        >>> df = get_text_from_json("/path/to/json", ["doc1.json", "doc2.json"])
        >>> print(df[['filename', 'text']].head())
    """
    data_folder = Path(data_folder)
    df = pd.DataFrame(columns=['docid', 'filepath', 'filename', 'text'])

    for i, f in enumerate(filenames):
        f_path = data_folder / f

        # Convert .json extension to .pdf for filename
        filename = f.replace('.json', '.pdf')

        try:
            with open(f_path, 'r', encoding='utf-8') as json_f:
                loaded_data = json.load(json_f)
                text = loaded_data.get('text', '')
                df.loc[len(df)] = [i, str(f_path), filename, text]
        except FileNotFoundError:
            print(f"Warning: File not found: {f_path}")
            continue
        except json.JSONDecodeError as e:
            print(f"Warning: Invalid JSON in {f_path}: {e}")
            continue

    return df
