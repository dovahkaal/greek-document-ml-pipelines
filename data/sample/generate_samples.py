"""
Generate Synthetic Greek PDF Documents for Testing

This script creates sample Greek legal and financial documents with:
- Realistic Greek text (Lorem Ipsum style)
- Various date formats (textual and numeric)
- Document structure (headers, paragraphs, signatures)
- Corresponding JSON OCR outputs
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer
    from reportlab.pdfgen import canvas
except ImportError:
    print("reportlab not installed. Install with: pip install reportlab")
    exit(1)

# Flag to track if Greek font is available
GREEK_FONT_AVAILABLE = False
FONT_NAME = "Helvetica"  # Fallback

def setup_greek_font():
    """Try to register a Greek-compatible font."""
    global GREEK_FONT_AVAILABLE, FONT_NAME

    # Try to find and register DejaVu Sans (supports Greek)
    possible_fonts = [
        # Windows
        "C:/Windows/Fonts/DejaVuSans.ttf",
        "C:/Windows/Fonts/Arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        # MacOS
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]

    for font_path in possible_fonts:
        if Path(font_path).exists():
            try:
                pdfmetrics.registerFont(TTFont('GreekFont', font_path))
                GREEK_FONT_AVAILABLE = True
                FONT_NAME = 'GreekFont'
                print(f"[+] Registered Greek font: {font_path}")
                return True
            except Exception as e:
                continue

    print("[!] Warning: No Greek-compatible font found. Greek text may not display correctly.")
    print("    Install DejaVu fonts or the script will use ASCII transliteration.")
    return False


# Greek vocabulary for realistic documents
GREEK_LEGAL_WORDS = [
    "σύμβαση", "συμφωνία", "οφειλέτης", "δανειστής", "εγγύηση",
    "πληρωμή", "δόση", "ποσό", "τράπεζα", "λογαριασμός",
    "χρέος", "υποχρέωση", "δικαίωμα", "όρος", "προθεσμία",
    "καταγγελία", "τόκος", "κεφάλαιο", "επιτόκιο", "εξασφάλιση",
    "υποθήκη", "προσημείωση", "αξίωση", "εκχώρηση", "συναίνεση",
]

GREEK_COMMON_WORDS = [
    "και", "με", "για", "από", "στο", "του", "της", "των",
    "ο", "η", "το", "οι", "στην", "που", "είναι", "έχει",
    "κατά", "μετά", "πριν", "σύμφωνα", "ως", "προς", "μέσω",
]

GREEK_NAMES = [
    "Γεώργιος Παπαδόπουλος", "Μαρία Κωνσταντίνου", "Νικόλαος Ιωάννου",
    "Ελένη Δημητρίου", "Κωνσταντίνος Ανδρέου", "Αικατερίνη Χριστοδούλου",
    "Δημήτριος Μιχαήλ", "Σοφία Παναγιώτου", "Ιωάννης Αντωνίου",
]

# Greek months
GREEK_MONTHS = [
    "Ιανουαρίου", "Φεβρουαρίου", "Μαρτίου", "Απριλίου",
    "Μαΐου", "Ιουνίου", "Ιουλίου", "Αυγούστου",
    "Σεπτεμβρίου", "Οκτωβρίου", "Νοεμβρίου", "Δεκεμβρίου"
]

# Greek number words (for dates)
GREEK_NUMBERS = {
    1: "πρώτη", 2: "δεύτερη", 3: "τρίτη", 4: "τέταρτη", 5: "πέμπτη",
    6: "έκτη", 7: "έβδομη", 8: "όγδοη", 9: "ένατη", 10: "δέκατη",
    11: "ενδέκατη", 12: "δωδέκατη", 13: "δέκατη τρίτη", 14: "δέκατη τέταρτη",
    15: "δέκατη πέμπτη", 16: "δέκατη έκτη", 17: "δέκατη έβδομη",
    18: "δέκατη όγδοη", 19: "δέκατη ένατη", 20: "εικοστή",
    21: "εικοστή πρώτη", 25: "εικοστή πέμπτη", 28: "εικοστή όγδοη",
    30: "τριακοστή", 31: "τριακοστή πρώτη"
}


def generate_greek_text(num_words: int = 50) -> str:
    """Generate random Greek text mixing legal and common words."""
    words = []
    for _ in range(num_words):
        if random.random() < 0.3:  # 30% legal terms
            words.append(random.choice(GREEK_LEGAL_WORDS))
        else:
            words.append(random.choice(GREEK_COMMON_WORDS))
    return " ".join(words)


def generate_random_date() -> datetime:
    """Generate a random date between 2000 and 2024."""
    start_date = datetime(2000, 1, 1)
    end_date = datetime(2024, 12, 31)
    time_between = end_date - start_date
    days_between = time_between.days
    random_days = random.randrange(days_between)
    return start_date + timedelta(days=random_days)


def format_date_greek_textual(date: datetime) -> str:
    """Format date as Greek textual (e.g., δωδέκατη του μηνός Μαρτίου του έτους δυο χιλιάδες είκοσι)."""
    day = date.day
    month = GREEK_MONTHS[date.month - 1]
    year = date.year

    day_word = GREEK_NUMBERS.get(day, f"{day}η")

    # Simple year conversion (just use digits for simplicity)
    return f"{day_word} ({day}) του μηνός {month} ({date.month}) του έτους {year}"


def format_date_numeric(date: datetime) -> str:
    """Format date as DD/MM/YYYY."""
    return date.strftime("%d/%m/%Y")


def format_date_mixed(date: datetime) -> str:
    """Format date with mixed Greek/numeric."""
    month = GREEK_MONTHS[date.month - 1]
    return f"{date.day} {month} {date.year}"


def create_contract_pdf(output_path: Path, doc_id: int) -> Tuple[str, List[str], Dict]:
    """
    Create a synthetic Greek contract PDF.

    Returns:
        Tuple of (filename, page_texts, metadata)
    """
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=2*cm,
        leftMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm
    )

    story = []
    styles = getSampleStyleSheet()

    # Greek-compatible style
    title_style = ParagraphStyle(
        'GreekTitle',
        parent=styles['Heading1'],
        fontName=FONT_NAME,
        fontSize=16,
        spaceAfter=20,
        alignment=1  # Center
    )

    body_style = ParagraphStyle(
        'GreekBody',
        parent=styles['BodyText'],
        fontName=FONT_NAME,
        fontSize=11,
        spaceAfter=12,
        alignment=0  # Left
    )

    # Generate dates
    contract_date = generate_random_date()

    # Title
    story.append(Paragraph("ΣΥΜΒΑΣΗ ΔΑΝΕΙΟΥ", title_style))
    story.append(Spacer(1, 1*cm))

    # Contract number
    story.append(Paragraph(f"Αριθμός Σύμβασης: {doc_id:05d}/2020", body_style))
    story.append(Spacer(1, 0.5*cm))

    # Date - use different format randomly
    date_format_choice = random.choice(['textual', 'numeric', 'mixed'])
    if date_format_choice == 'textual':
        date_str = format_date_greek_textual(contract_date)
    elif date_format_choice == 'numeric':
        date_str = format_date_numeric(contract_date)
    else:
        date_str = format_date_mixed(contract_date)

    story.append(Paragraph(f"<b>Ημερομηνία σύμβασης:</b> {date_str}", body_style))
    story.append(Spacer(1, 0.5*cm))

    # Parties
    lender = random.choice(GREEK_NAMES)
    borrower = random.choice([n for n in GREEK_NAMES if n != lender])

    story.append(Paragraph(f"<b>ΔΑΝΕΙΣΤΗΣ:</b> {lender}", body_style))
    story.append(Paragraph(f"<b>ΟΦΕΙΛΕΤΗΣ:</b> {borrower}", body_style))
    story.append(Spacer(1, 1*cm))

    # Content paragraphs
    num_pages = random.randint(3, 8)
    page_texts = []
    current_page_text = f"ΣΥΜΒΑΣΗ ΔΑΝΕΙΟΥ\nΑριθμός: {doc_id:05d}/2020\nΗμερομηνία: {date_str}\n"

    for i in range(num_pages):
        story.append(Paragraph(f"<b>Άρθρο {i+1}</b>", body_style))

        # Generate 2-3 paragraphs per page
        for _ in range(random.randint(2, 3)):
            text = generate_greek_text(random.randint(40, 80))
            story.append(Paragraph(text, body_style))
            story.append(Spacer(1, 0.3*cm))
            current_page_text += text + " "

        if i < num_pages - 1:
            story.append(PageBreak())
            page_texts.append(current_page_text)
            current_page_text = f"Σελίδα {i+2}\n"

    # Signature section
    story.append(Spacer(1, 2*cm))
    story.append(Paragraph("<b>ΥΠΟΓΡΑΦΕΣ</b>", body_style))
    story.append(Spacer(1, 1*cm))
    story.append(Paragraph(f"Ο Δανειστής: _______________", body_style))
    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph(f"Ο Οφειλέτης: _______________", body_style))

    current_page_text += "ΥΠΟΓΡΑΦΕΣ\n"
    page_texts.append(current_page_text)

    # Build PDF
    doc.build(story)

    # Create metadata
    metadata = {
        "doc_id": doc_id,
        "doc_type": "contract",
        "contract_date": contract_date.strftime("%d/%m/%Y"),
        "date_format": date_format_choice,
        "lender": lender,
        "borrower": borrower,
        "num_pages": len(page_texts)
    }

    return output_path.name, page_texts, metadata


def create_financial_pdf(output_path: Path, doc_id: int) -> Tuple[str, List[str], Dict]:
    """Create a synthetic Greek financial document PDF."""
    doc = SimpleDocTemplate(str(output_path), pagesize=A4)
    story = []
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle('GreekTitle', parent=styles['Heading1'], fontName=FONT_NAME, fontSize=14, alignment=1)
    body_style = ParagraphStyle('GreekBody', parent=styles['BodyText'], fontName=FONT_NAME, fontSize=11, spaceAfter=12)

    # Generate date
    invoice_date = generate_random_date()
    date_str = format_date_numeric(invoice_date)

    # Title
    story.append(Paragraph("ΤΙΜΟΛΟΓΙΟ", title_style))
    story.append(Spacer(1, 1*cm))

    # Invoice details
    story.append(Paragraph(f"Αριθμός: INV-{doc_id:05d}", body_style))
    story.append(Paragraph(f"<b>Ημερομηνία:</b> {date_str}", body_style))
    story.append(Spacer(1, 0.5*cm))

    # Customer
    customer = random.choice(GREEK_NAMES)
    story.append(Paragraph(f"<b>Πελάτης:</b> {customer}", body_style))
    story.append(Spacer(1, 1*cm))

    # Items
    story.append(Paragraph("<b>Είδη:</b>", body_style))
    total = 0
    page_text = f"ΤΙΜΟΛΟΓΙΟ\nΑριθμός: INV-{doc_id:05d}\nΗμερομηνία: {date_str}\nΠελάτης: {customer}\n"

    for i in range(random.randint(3, 8)):
        item = random.choice(GREEK_LEGAL_WORDS)
        qty = random.randint(1, 10)
        price = random.uniform(10, 500)
        subtotal = qty * price
        total += subtotal

        line = f"{i+1}. {item}: {qty} x €{price:.2f} = €{subtotal:.2f}"
        story.append(Paragraph(line, body_style))
        page_text += line + "\n"

    story.append(Spacer(1, 1*cm))
    story.append(Paragraph(f"<b>ΣΥΝΟΛΟ: €{total:.2f}</b>", body_style))
    page_text += f"ΣΥΝΟΛΟ: €{total:.2f}\n"

    doc.build(story)

    metadata = {
        "doc_id": doc_id,
        "doc_type": "financial",
        "invoice_date": date_str,
        "customer": customer,
        "total": total
    }

    return output_path.name, [page_text], metadata


def create_json_ocr(filename: str, page_texts: List[str], output_dir: Path) -> Path:
    """Create a mock JSON OCR output file."""
    json_filename = filename.replace('.pdf', '.json')
    json_path = output_dir / json_filename

    # Combine all page texts
    full_text = "\n\n".join(page_texts)

    ocr_data = {
        "filename": filename,
        "text": full_text,
        "num_pages": len(page_texts),
        "language": "el",
        "ocr_engine": "google_vision_api",
        "timestamp": datetime.now().isoformat()
    }

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(ocr_data, f, ensure_ascii=False, indent=2)

    return json_path


def main():
    """Generate all sample documents."""
    # Set UTF-8 encoding for Windows console
    import sys
    if sys.platform == 'win32':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

    print("Greek Document Sample Generator")
    print("=" * 50)

    # Setup Greek font support
    print("\n[*] Setting up Greek font support...")
    setup_greek_font()

    # Paths
    base_dir = Path(__file__).parent
    pdf_dir = base_dir / "pdfs"
    json_dir = base_dir / "json"

    pdf_dir.mkdir(exist_ok=True)
    json_dir.mkdir(exist_ok=True)

    # Generate documents
    all_metadata = []

    # Generate 5 contracts
    print("\n[*] Generating contracts...")
    for i in range(1, 6):
        pdf_path = pdf_dir / f"contract_{i:03d}.pdf"
        print(f"  Creating {pdf_path.name}...")

        filename, page_texts, metadata = create_contract_pdf(pdf_path, 1000 + i)

        # Create JSON OCR
        json_path = create_json_ocr(filename, page_texts, json_dir)
        print(f"    + {json_path.name}")

        all_metadata.append(metadata)

    # Generate 3 financial documents
    print("\n[*] Generating financial documents...")
    for i in range(1, 4):
        pdf_path = pdf_dir / f"financial_{i:03d}.pdf"
        print(f"  Creating {pdf_path.name}...")

        filename, page_texts, metadata = create_financial_pdf(pdf_path, 2000 + i)

        # Create JSON OCR
        json_path = create_json_ocr(filename, page_texts, json_dir)
        print(f"    + {json_path.name}")

        all_metadata.append(metadata)

    # Save metadata summary
    metadata_path = base_dir / "metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)

    print(f"\n[+] Generated {len(all_metadata)} documents")
    print(f"   PDFs: {pdf_dir}/")
    print(f"   JSON OCR: {json_dir}/")
    print(f"   Metadata: {metadata_path}")
    print("\n[*] Summary:")
    print(f"   - Contracts: 5")
    print(f"   - Financial docs: 3")
    print(f"   - Total pages: {sum(m.get('num_pages', 1) for m in all_metadata)}")

    # Create README
    readme_path = base_dir / "README.md"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write("""# Sample Data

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
""")

    print(f"\n[+] Created README: {readme_path}")
    print("\n[SUCCESS] Sample data generation complete!")


if __name__ == "__main__":
    main()
