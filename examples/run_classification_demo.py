"""
Classification Pipeline Demo

This script demonstrates the two-stage PDF classification pipeline.
It shows how to:
1. Load configuration
2. Initialize the classifier
3. Process PDF documents
4. Extract and save results
"""

import argparse
import logging
from pathlib import Path

from src.classification.two_stage_classifier import TwoStageClassifier
from src.common.config import load_config
from src.common.logging_utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description='Two-Stage PDF Classification Demo')
    parser.add_argument(
        '--config',
        type=str,
        default='config/pipeline_325.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='data/sample/pdfs',
        help='Input directory with PDF files'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='output/extracted',
        help='Output directory for extracted documents'
    )
    parser.add_argument(
        '--pipeline-id',
        type=str,
        default='demo',
        help='Pipeline identifier for output filenames'
    )

    args = parser.parse_args()

    # Setup logging
    logger = setup_logging(
        log_level='INFO',
        pipeline_name='classification_demo'
    )

    logger.info("="*60)
    logger.info("Two-Stage PDF Classification Demo")
    logger.info("="*60)

    # Load configuration
    try:
        config = load_config(args.config)
        logger.info(f"Loaded configuration from: {args.config}")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return

    # Initialize classifier
    try:
        logger.info("Initializing classifier...")
        classifier = TwoStageClassifier(config)
        logger.info("Classifier initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize classifier: {e}")
        logger.info("\nNote: If models are not available, this demo cannot run.")
        logger.info("See data/models/README.md for information on obtaining models.")
        return

    # Find PDF files
    input_dir = Path(args.input)
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return

    pdf_files = list(input_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in: {input_dir}")
        logger.info("Please add sample PDF files to process")
        return

    logger.info(f"Found {len(pdf_files)} PDF files to process")

    # Process each PDF
    output_dir = Path(args.output)
    total_extracted = 0

    for i, pdf_path in enumerate(pdf_files, 1):
        logger.info(f"\nProcessing [{i}/{len(pdf_files)}]: {pdf_path.name}")

        try:
            results = classifier.extract_documents(
                pdf_path=pdf_path,
                output_dir=output_dir,
                pipeline_id=args.pipeline_id
            )

            if results['success']:
                extracted_count = len(results['extracted_documents'])
                total_extracted += extracted_count

                logger.info(f"  Total pages: {results['total_pages']}")
                logger.info(f"  Pages kept: {results['kept_pages_count']}")
                logger.info(f"  Documents extracted: {extracted_count}")

                for doc in results['extracted_documents']:
                    logger.info(f"    - {Path(doc['file']).name}")
                    logger.info(f"      Pages {doc['start_page']}-{doc['end_page']} "
                              f"({doc['page_count']} pages)")
            else:
                logger.error(f"  Failed: {results.get('error', 'Unknown error')}")

        except Exception as e:
            logger.error(f"  Error processing {pdf_path.name}: {e}")
            continue

    # Summary
    logger.info("\n" + "="*60)
    logger.info("Processing Complete")
    logger.info("="*60)
    logger.info(f"Total PDFs processed: {len(pdf_files)}")
    logger.info(f"Total documents extracted: {total_extracted}")
    logger.info(f"Output directory: {output_dir.absolute()}")


if __name__ == "__main__":
    main()
