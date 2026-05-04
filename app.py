import streamlit as st
import os
import base64
from modules.pdf_processor import process_pdf
from modules.chunker import chunk_multiple_papers
from modules.vector_store import VectorStore
from modules.qa_engine import QAEngine
from modules.citation_graph import CitationGraph
from modules.gap_detector import GapDetector


# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Research Intelligence Platform",
    page_icon="🔬",
    layout="wide"
)

# ─────────────────────────────────────────
# Custom CSS for better UI
# ─────────────────────────────────────────
st.markdown("""
<style>
    .paper-card {
        background: #1e2130;
        border-left: 4px solid #e94560;
        padding: 10px 15px;
        border-radius: 5px;
        margin: 5px 0;
    }
    .metric-card {
        background: #1e2130;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
    }
    .gap-card {
        background: #1e2130;
        border-left: 4px solid #f5a623;
        padding: 12px;
        border-radius: 5px;
        margin: 8px 0;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 15px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Session state
# ─────────────────────────────────────────
for key, default in {
    "papers": [], "vector_store": None, "qa_engine": None,
    "citation_graph": None, "gap_detector": None,
    "chat_history": [], "processed": False,
    "summaries": {}
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────
# Header
# ─────────────────────────────────────────
st.markdown("# 🔬 Research Intelligence Platform")
st.markdown("*Upload academic papers and unlock deep insights powered by AI*")
st.divider()

# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📁 Upload Papers")
    uploaded_files = st.file_uploader(
        "Upload PDF research papers",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) ready")

    if st.button("🚀 Process Papers", type="primary",
                 disabled=not uploaded_files):

        progress = st.progress(0, text="Starting...")
        save_dir = "data/uploaded_papers"
        os.makedirs(save_dir, exist_ok=True)

        # Step 1: Process PDFs
        progress.progress(10, text="📄 Reading PDFs...")
        papers = []
        for uploaded_file in uploaded_files:
            filepath = os.path.join(save_dir, uploaded_file.name)
            with open(filepath, "wb") as f:
                f.write(uploaded_file.getbuffer())
            paper = process_pdf(filepath)
            papers.append(paper)
        st.session_state.papers = papers

        # Step 2: Build vector store
        progress.progress(35, text="🧠 Building vector store...")
        chunks = chunk_multiple_papers(papers)
        vs = VectorStore()
        vs.build(chunks)
        st.session_state.vector_store = vs
        st.session_state.qa_engine = QAEngine(vs)

        # Step 3: Citation graph
        progress.progress(65, text="🕸️ Building citation graph...")
        cg = CitationGraph()
        cg.build(papers)
        st.session_state.citation_graph = cg

        # Step 4: Gap detector
        progress.progress(85, text="🔍 Initializing gap detector...")
        st.session_state.gap_detector = GapDetector()

        progress.progress(100, text="✅ Done!")
        st.session_state.processed = True
        st.session_state.chat_history = []
        st.rerun()

    # Paper cards in sidebar
    if st.session_state.processed:
        st.divider()
        st.markdown("### 📄 Loaded Papers")
        for paper in st.session_state.papers:
            st.markdown(f"""
            <div class='paper-card'>
                <b>{paper.title[:45]}...</b><br>
                <small>📎 {paper.metadata['num_references']} refs
                · 📃 {paper.metadata['num_pages']} pages</small>
            </div>
            """, unsafe_allow_html=True)

        st.divider()
        # Quick stats
        total_chunks = sum(
            len(paper.text) // 800
            for paper in st.session_state.papers
        )
        st.markdown(f"**📊 Stats**")
        st.markdown(f"- Papers: `{len(st.session_state.papers)}`")
        st.markdown(f"- Est. chunks: `{total_chunks}`")
        cg = st.session_state.citation_graph
        st.markdown(f"- Citation nodes: `{cg.graph.number_of_nodes()}`")

# ─────────────────────────────────────────
# Main Tabs — now 6 tabs!
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "💬 Q&A",
    "📋 Summaries",
    "🕸️ Citation Graph",
    "🔍 Research Gaps",
    "📝 Literature Review",
    "🏆 Paper Ranker"
])

# ── Tab 1: Q&A ──
with tab1:
    st.header("💬 Ask Questions About Your Papers")
    if not st.session_state.processed:
        st.info("👈 Upload and process papers first using the sidebar")
    else:
        mode = st.radio("Query mode:", [
            "Single paper Q&A",
            "Cross-paper analysis"
        ], horizontal=True)

        # Display chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        question = st.chat_input("Ask anything about your papers...")
        if question:
            with st.chat_message("user"):
                st.markdown(question)
            st.session_state.chat_history.append({
                "role": "user", "content": question
            })

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    qa = st.session_state.qa_engine
                    if mode == "Cross-paper analysis":
                        result = qa.ask_cross_paper(question)
                    else:
                        result = qa.ask(question)
                st.markdown(result["answer"])
                with st.expander("📚 Sources used"):
                    for i, src in enumerate(result["sources"][:3]):
                        st.markdown(f"**Source {i+1}:** {src['paper_title']}")
                        st.markdown(f"*Section: {src['section']}*")
                        st.markdown(f"> {src['text'][:200]}...")
                        st.divider()

            st.session_state.chat_history.append({
                "role": "assistant", "content": result["answer"]
            })

# ── Tab 2: Summaries (NEW) ──
with tab2:
    st.header("📋 Paper Summaries")
    if not st.session_state.processed:
        st.info("👈 Upload and process papers first")
    else:
        if st.button("📋 Summarize All Papers", type="primary"):
            qa = st.session_state.qa_engine
            for paper in st.session_state.papers:
                if paper.filename not in st.session_state.summaries:
                    with st.spinner(f"Summarizing {paper.filename}..."):
                        summary = qa.summarize_paper(paper.title)
                        st.session_state.summaries[paper.filename] = summary

        if st.session_state.summaries:
            for paper in st.session_state.papers:
                if paper.filename in st.session_state.summaries:
                    with st.expander(f"📄 {paper.title[:70]}"):
                        st.markdown(
                            st.session_state.summaries[paper.filename]
                        )
                        st.download_button(
                            "📥 Download Summary",
                            st.session_state.summaries[paper.filename],
                            file_name=f"summary_{paper.filename}.txt",
                            key=f"dl_{paper.filename}"
                        )

# ── Tab 3: Citation Graph ──
with tab3:
    st.header("🕸️ Citation Network Graph")
    if not st.session_state.processed:
        st.info("👈 Upload and process papers first")
    else:
        cg = st.session_state.citation_graph
        col1, col2, col3 = st.columns(3)
        col1.metric("📍 Total Nodes", cg.graph.number_of_nodes())
        col2.metric("🔗 Total Edges", cg.graph.number_of_edges())
        col3.metric("📄 Papers", len(st.session_state.papers))

        graph_path = "outputs/graphs/citation_graph.html"
        cg.visualize(graph_path)
        with open(graph_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        import base64
        graph_bytes = html_content.encode('utf-8')
        graph_b64 = base64.b64encode(graph_bytes).decode()
        st.markdown(
            f'<iframe src="data:text/html;base64,{graph_b64}" '
            f'width="100%" height="620" frameborder="0"></iframe>',
            unsafe_allow_html=True
)
        st.caption("🔴 Red nodes = your uploaded papers · "
                  "🔵 Blue nodes = cited papers")

# ── Tab 4: Research Gaps ──
with tab4:
    st.header("🔍 Research Gap Detector")
    if not st.session_state.processed:
        st.info("👈 Upload and process papers first")
    else:
        st.markdown("Automatically finds unexplored areas mentioned "
                   "in conclusion and future work sections.")
        if st.button("🔍 Detect Research Gaps", type="primary"):
            with st.spinner("Scanning papers for research gaps..."):
                gd = st.session_state.gap_detector
                gaps = gd.get_top_gaps(st.session_state.papers)

            if not gaps:
                st.warning("No explicit gaps found. Try papers with "
                          "Conclusion/Future Work sections.")
            else:
                st.success(f"Found {len(gaps)} research gap cluster(s)!")
                for gap in gaps:
                    st.markdown(f"""
                    <div class='gap-card'>
                        <b>Gap {gap['cluster_id']+1}</b> —
                        Mentioned <b>{gap['count']}</b> time(s)<br>
                        <i>{gap['representative'][:200]}</i>
                    </div>
                    """, unsafe_allow_html=True)

# ── Tab 5: Literature Review ──
with tab5:
    st.header("📝 Auto-Generated Literature Review")
    if not st.session_state.processed:
        st.info("👈 Upload and process papers first")
    else:
        st.markdown("Generates a structured academic literature review "
                   "covering all uploaded papers.")
        if st.button("✍️ Generate Literature Review", type="primary"):
            with st.spinner("Writing literature review... (30-60 seconds)"):
                qa = st.session_state.qa_engine
                review = qa.generate_literature_review()
            st.markdown(review)
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    "📥 Download as TXT",
                    review,
                    file_name="literature_review.txt"
                )

# ── Tab 6: Paper Ranker ──
with tab6:
    st.header("🏆 Paper Influence Ranker")
    if not st.session_state.processed:
        st.info("👈 Upload and process papers first")
    else:
        st.markdown("Papers ranked by **PageRank** influence score "
                   "— same algorithm Google uses.")
        cg = st.session_state.citation_graph
        top_papers = cg.get_top_papers(10)
        medals = ["🥇", "🥈", "🥉"]

        for i, (paper_id, score) in enumerate(top_papers):
            medal = medals[i] if i < 3 else f"**{i+1}.**"
            col1, col2 = st.columns([5, 1])
            with col1:
                st.markdown(f"{medal} {paper_id[:65]}")
            with col2:
                st.metric("Score", f"{score:.4f}", label_visibility="collapsed")
            if i < len(top_papers) - 1:
                st.divider()