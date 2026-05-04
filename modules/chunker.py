from dataclasses import dataclass, field
from modules.pdf_processor import Paper

# ─────────────────────────────────────────
# Data structure for a single chunk
# ─────────────────────────────────────────
@dataclass
class Chunk:
    text: str
    paper_filename: str
    paper_title: str
    section: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


def split_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """
    Split a long text into overlapping chunks.
    overlap means the last 100 chars of chunk 1 appear
    at the start of chunk 2 — this prevents losing context
    at boundaries.
    """
    chunks = []
    start = 0
    text = text.strip()

    while start < len(text):
        end = start + chunk_size

        # Try to break at a sentence boundary (. or \n)
        if end < len(text):
            # Look for a good break point in the last 100 chars
            break_point = text.rfind('.', start, end)
            if break_point == -1 or break_point < start + chunk_size // 2:
                break_point = text.rfind('\n', start, end)
            if break_point != -1 and break_point > start:
                end = break_point + 1

        chunk = text[start:end].strip()
        if len(chunk) > 50:  # Skip tiny chunks
            chunks.append(chunk)

        start = end - overlap  # Overlap with next chunk

    return chunks


def chunk_paper(paper: Paper, chunk_size: int = 800, overlap: int = 100) -> list[Chunk]:
    """
    Convert a Paper object into a list of Chunk objects.
    Each chunk knows which paper and section it came from.
    """
    all_chunks = []
    chunk_index = 0

    # Process each section separately
    for section_name, section_text in paper.sections.items():
        if not section_text.strip():
            continue  # Skip empty sections
        if len(section_text.strip()) < 50:
            continue  # Skip sections that are too short

        # Split section into chunks
        text_chunks = split_text(section_text, chunk_size, overlap)

        for text in text_chunks:
            chunk = Chunk(
                text=text,
                paper_filename=paper.filename,
                paper_title=paper.title,
                section=section_name,
                chunk_index=chunk_index,
                metadata={
                    "paper_filename": paper.filename,
                    "paper_title": paper.title,
                    "section": section_name,
                    "chunk_index": chunk_index,
                    "char_count": len(text)
                }
            )
            all_chunks.append(chunk)
            chunk_index += 1

    return all_chunks


def chunk_multiple_papers(papers: list[Paper], chunk_size: int = 800, overlap: int = 100) -> list[Chunk]:
    """Process multiple papers and return all chunks combined."""
    all_chunks = []

    for paper in papers:
        chunks = chunk_paper(paper, chunk_size, overlap)
        all_chunks.extend(chunks)
        print(f"  {paper.filename}: {len(chunks)} chunks created")

    print(f"\nTotal chunks across all papers: {len(all_chunks)}")
    return all_chunks