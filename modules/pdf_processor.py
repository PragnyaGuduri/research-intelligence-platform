import fitz  # PyMuPDF
import pdfplumber
import re
import os
from dataclasses import dataclass, field
from typing import Optional

# ─────────────────────────────────────────
# Data structure to hold one paper's data
# ─────────────────────────────────────────
@dataclass
class Paper:
    filename: str
    title: str
    text: str
    sections: dict = field(default_factory=dict)
    references: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


# ─────────────────────────────────────────
# Section keywords to detect paper structure
# ─────────────────────────────────────────
SECTION_KEYWORDS = {
    "abstract":     ["abstract"],
    "introduction": ["introduction", "background"],
    "methodology":  ["methodology", "methods", "approach", "proposed method"],
    "results":      ["results", "experiments", "evaluation", "findings"],
    "discussion":   ["discussion", "analysis"],
    "conclusion":   ["conclusion", "conclusions", "future work", "limitations"],
    "references":   ["references", "bibliography"]
}


def detect_section(line: str) -> Optional[str]:
    """Check if a line is a section heading and return its category."""
    clean = line.strip().lower()
    # Must be short (headings are short) and not a full sentence
    if len(clean) > 60 or len(clean) < 2:
        return None
    for section_name, keywords in SECTION_KEYWORDS.items():
        for kw in keywords:
            if clean == kw or clean.startswith(kw):
                return section_name
    return None


def extract_references(text: str) -> list:
    """Extract reference strings from the references section."""
    references = []

    # Find where references section starts
    ref_pattern = re.compile(
        r'\n\s*(references|bibliography)\s*\n',
        re.IGNORECASE
    )
    match = ref_pattern.search(text)
    if not match:
        return references

    ref_text = text[match.end():]

    # Match common reference formats like [1], [2] or numbered lines
    ref_lines = re.findall(
        r'(?:\[\d+\]|\d+\.)\s+.+?(?=(?:\[\d+\]|\d+\.)\s|\Z)',
        ref_text,
        re.DOTALL
    )

    for ref in ref_lines[:50]:  # Max 50 references
        cleaned = ' '.join(ref.split())  # Remove extra whitespace
        if len(cleaned) > 20:
            references.append(cleaned)

    return references


def extract_title(text: str, filename: str) -> str:
    """Try to extract paper title from first few lines."""
    lines = text.strip().split('\n')
    for line in lines[:10]:
        line = line.strip()
        # Title is usually 10-150 chars, not all caps, not too short
        if 10 < len(line) < 150 and not line.isupper():
            return line
    # Fallback: use filename without extension
    return os.path.splitext(filename)[0]


def process_pdf(filepath: str) -> Paper:
    """
    Main function: takes a PDF filepath, returns a Paper object
    with text, sections, references, and metadata.
    """
    filename = os.path.basename(filepath)
    full_text = ""
    sections = {key: "" for key in SECTION_KEYWORDS.keys()}
    current_section = "abstract"  # Default section

    # ── Extract text with PyMuPDF ──
    try:
        doc = fitz.open(filepath)
        lines_by_page = []

        for page in doc:
            page_text = page.get_text("text")
            lines_by_page.append(page_text)

        full_text = "\n".join(lines_by_page)
        doc.close()

    except Exception as e:
        print(f"PyMuPDF error on {filename}: {e}")
        # Fallback to pdfplumber
        try:
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    full_text += page.extract_text() or ""
        except Exception as e2:
            print(f"pdfplumber also failed on {filename}: {e2}")
            full_text = ""

    # ── Detect sections line by line ──
    for line in full_text.split('\n'):
        detected = detect_section(line)
        if detected:
            current_section = detected
        else:
            sections[current_section] += line + "\n"

    # ── Extract references ──
    references = extract_references(full_text)

    # ── Extract title ──
    title = extract_title(full_text, filename)

    # ── Metadata ──
    metadata = {
        "filename": filename,
        "filepath": filepath,
        "num_pages": full_text.count('\f') + 1,
        "num_references": len(references),
        "char_count": len(full_text)
    }

    return Paper(
        filename=filename,
        title=title,
        text=full_text,
        sections=sections,
        references=references,
        metadata=metadata
    )


def process_multiple_pdfs(folder_path: str) -> list[Paper]:
    """Process all PDFs in a folder and return list of Paper objects."""
    papers = []
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]

    if not pdf_files:
        print(f"No PDF files found in {folder_path}")
        return papers

    print(f"Found {len(pdf_files)} PDF(s) to process...")

    for pdf_file in pdf_files:
        filepath = os.path.join(folder_path, pdf_file)
        print(f"  Processing: {pdf_file}")
        try:
            paper = process_pdf(filepath)
            papers.append(paper)
            print(f"  ✓ Done — {len(paper.text)} chars, "
                  f"{len(paper.references)} references found")
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    print(f"\nSuccessfully processed {len(papers)}/{len(pdf_files)} papers")
    return papers