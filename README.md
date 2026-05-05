# Research Intelligence Platform

An AI-powered research assistant that processes multiple academic papers simultaneously — enabling cross-paper Q&A with citations, interactive citation graphs, automated research gap detection, PageRank-based paper ranking, and one-click literature review generation.

## Live Demo
**[research-intelligence-platform.streamlit.app](https://research-intelligence-platform.streamlit.app)**

## What It Does

Most tools let you chat with one PDF. This platform treats a collection of papers as an interconnected knowledge graph and surfaces insights that would take a researcher days to find manually.

| Feature | Description |
|---|---|
| Multi-Paper Q&A | Ask questions across all uploaded papers simultaneously with exact citations |
| Citation Graph | Interactive network showing how papers cite each other — built with NetworkX + PyVis |
| Research Gap Detector | Automatically extracts and clusters future work sections to surface unexplored areas |
| PageRank Paper Ranker | Ranks papers by influence using Google's PageRank algorithm on the citation graph |
| Auto Literature Review | Generates structured academic literature review covering all uploaded papers in one click |
| Paper Summaries | Per-paper summaries with download option |

## Architecture
Upload PDFs
│
▼
PDF Processor (PyMuPDF)     — extracts text, sections, references
│
├──────────────────────────────────────┐
▼                                      ▼
Semantic Chunker                    Citation Extractor
│                                      │
▼                                      ▼
FAISS Vector Store              NetworkX Citation Graph
│                                      │
├──────────┬───────────┐               ├──────────┐
▼          ▼           ▼               ▼          ▼
Q&A Engine  Gap       Lit Review      PageRank    PyVis
(Groq LLM) Detector   Generator       Ranker   Visualiser
│
▼
Streamlit 6-Tab Dashboard
## Tech Stack

| Component | Technology |
|---|---|
| PDF Processing | PyMuPDF |
| Text Chunking | LangChain RecursiveCharacterTextSplitter |
| Vector Store | FAISS |
| LLM | Groq API (Llama 3.3) |
| Citation Graph | NetworkX + PyVis |
| PageRank | NetworkX PageRank |
| Gap Detection | Sentence Transformers + clustering |
| Frontend | Streamlit |
| Deployment | Streamlit Cloud |

## Project Structure
research-intelligence-platform/
├── modules/
│   ├── pdf_processor.py       # PDF text + section extraction
│   ├── chunker.py             # Section-aware semantic chunking
│   ├── vector_store.py        # FAISS index builder
│   ├── qa_engine.py           # Multi-paper Q&A + literature review
│   ├── citation_graph.py      # NetworkX graph + PageRank + PyVis
│   └── gap_detector.py        # Future work clustering
├── lib/                       # Utility functions
├── app.py                     # Main Streamlit application
├── requirements.txt
└── README.md
## How to Run Locally

```bash
git clone https://github.com/PragnyaGuduri/research-intelligence-platform.git
cd research-intelligence-platform
pip install -r requirements.txt
```

Add your Groq API key to `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your_key_here"
```

```bash
streamlit run app.py
```

## How to Use

1. Upload 2-10 academic PDF papers using the sidebar
2. Click **Process Papers** and wait 30-60 seconds
3. Use the 6 tabs to explore insights:
   - **Q&A** — ask questions, get cited answers
   - **Summaries** — per-paper summaries
   - **Citation Graph** — interactive network
   - **Research Gaps** — unexplored areas
   - **Literature Review** — auto-generated review
   - **Paper Ranker** — PageRank influence scores

## Key Concepts

- **RAG (Retrieval-Augmented Generation)** — grounds LLM answers in actual paper content, preventing hallucination
- **Section-aware chunking** — splits papers by section (Introduction, Methodology, Results) not fixed character count, improving retrieval precision
- **PageRank on citation graph** — same algorithm Google uses to rank web pages, applied to academic citations
- **Research gap clustering** — embeds future work passages and clusters by semantic similarity to surface recurring unexplored themes
