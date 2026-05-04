import os
from dotenv import load_dotenv
from groq import Groq
from modules.vector_store import VectorStore

load_dotenv()
import streamlit as st
if "GROQ_API_KEY" not in os.environ:
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except:
        pass

class QAEngine:
    def __init__(self, vector_store: VectorStore):
        self.vs = vector_store
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = "llama-3.1-8b-instant"
        self.chat_history = []

    def _build_context(self, results: list[dict]) -> str:
        context_parts = []
        for i, r in enumerate(results):
            context_parts.append(
                f"[Source {i+1}] Paper: {r['paper_title']}\n"
                f"Section: {r['section']}\n"
                f"Content: {r['text']}\n"
            )
        return "\n---\n".join(context_parts)

    def ask(self, question: str, k: int = 5) -> dict:
        results = self.vs.search(question, k=k)
        if not results:
            return {"answer": "No relevant information found.", "sources": []}

        context = self._build_context(results)

        system_prompt = """You are a research assistant analyzing academic papers.
Answer questions based ONLY on the provided context from the papers.
Always cite which paper and section your answer comes from.
If the context doesn't contain enough information, say so clearly.
Be precise and academic in your responses."""

        user_prompt = f"""Context from research papers:
{context}

Question: {question}

Please answer based on the context above and cite your sources."""

        self.chat_history.append({"role": "user", "content": user_prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                *self.chat_history
            ],
            max_tokens=1000,
            temperature=0.1
        )

        answer = response.choices[0].message.content
        self.chat_history.append({"role": "assistant", "content": answer})

        if len(self.chat_history) > 10:
            self.chat_history = self.chat_history[-10:]

        return {"answer": answer, "sources": results}

    def ask_cross_paper(self, question: str) -> dict:
        results = self.vs.search(question, k=10)
        if not results:
            return {"answer": "No relevant information found.", "sources": []}

        by_paper = {}
        for r in results:
            title = r['paper_title']
            if title not in by_paper:
                by_paper[title] = []
            by_paper[title].append(r['text'])

        context_parts = []
        for title, texts in by_paper.items():
            combined = " ".join(texts[:2])[:600]
            context_parts.append(f"Paper: {title}\nContent: {combined}")
        context = "\n\n---\n\n".join(context_parts)

        system_prompt = """You are a research analyst comparing multiple academic papers.
Analyze similarities, differences, contradictions, and patterns across papers.
Always reference specific papers by name in your answer.
Be analytical and precise."""

        user_prompt = f"""Here is content from multiple research papers:

{context}

Question: {question}

Provide a comparative analysis referencing specific papers."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=1200,
            temperature=0.2
        )

        return {
            "answer": response.choices[0].message.content,
            "sources": results
        }

    def generate_literature_review(self) -> str:
        results = self.vs.search(
            "research methodology findings contributions", k=15
        )
        context = self._build_context(results)

        prompt = f"""Based on these research paper excerpts:

{context}

Write a structured academic literature review that:
1. Introduces the research area
2. Groups papers by theme or approach
3. Discusses key findings and contributions
4. Identifies agreements and contradictions
5. Concludes with research gaps and future directions

Use proper academic citations like (Author, Year) where possible."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1500,
            temperature=0.3
        )
        return response.choices[0].message.content

    def summarize_paper(self, paper_title: str) -> str:
        results = self.vs.search_by_section(paper_title, "abstract", k=3)
        if not results:
            results = self.vs.search(f"summary of {paper_title}", k=5)

        context = self._build_context(results)

        prompt = f"""Based on these excerpts from the paper:

{context}

Write a concise 150-200 word summary of this paper covering:
1. What problem it addresses
2. Methodology used
3. Key findings
4. Main contribution

Be specific and academic."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.2
        )
        return response.choices[0].message.content