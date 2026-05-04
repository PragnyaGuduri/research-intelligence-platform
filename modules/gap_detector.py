import os
import re
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from modules.pdf_processor import Paper

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

class GapDetector:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def extract_gap_sentences(self, paper: Paper) -> list[dict]:
        """
        Extract sentences from conclusion/discussion sections
        that mention future work, limitations, or gaps.
        """
        gap_keywords = [
            "future work", "future research", "further research",
            "limitation", "limitations", "not explored", "remains unclear",
            "needs investigation", "should be investigated",
            "further study", "open question", "gap", "unexplored",
            "beyond the scope", "future studies", "we did not",
            "could not", "more research", "lacks", "insufficient"
        ]

        gap_sentences = []
        # Focus on conclusion and discussion sections
        target_sections = ["conclusion", "discussion", "results"]

        for section_name in target_sections:
            section_text = paper.sections.get(section_name, "")
            if not section_text.strip():
                continue

            sentences = re.split(r'(?<=[.!?])\s+', section_text)
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 20:
                    continue
                sentence_lower = sentence.lower()
                for kw in gap_keywords:
                    if kw in sentence_lower:
                        gap_sentences.append({
                            "text": sentence,
                            "paper_title": paper.title,
                            "paper_filename": paper.filename,
                            "section": section_name,
                            "keyword": kw
                        })
                        break

        return gap_sentences

    def cluster_gaps(self, gap_sentences: list[dict],
                     n_clusters: int = 3) -> list[dict]:
        """
        Cluster similar gap sentences together using
        semantic embeddings + KMeans.
        """
        if len(gap_sentences) < 2:
            return gap_sentences

        texts = [g["text"] for g in gap_sentences]
        embeddings = self.model.encode(texts)

        # Adjust clusters if we have fewer sentences
        n_clusters = min(n_clusters, len(gap_sentences))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

        for i, gap in enumerate(gap_sentences):
            gap["cluster"] = int(labels[i])

        return gap_sentences

    def get_top_gaps(self, papers: list[Paper],
                     n_clusters: int = 3) -> list[dict]:
        """
        Main function: extract and cluster research gaps
        across all papers.
        """
        all_gaps = []
        for paper in papers:
            gaps = self.extract_gap_sentences(paper)
            all_gaps.extend(gaps)
            print(f"  {paper.filename}: {len(gaps)} gap sentences found")

        if not all_gaps:
            print("No research gaps found — try papers with conclusion sections")
            return []

        print(f"\nTotal gap sentences: {len(all_gaps)}")

        # Cluster them
        clustered = self.cluster_gaps(all_gaps, n_clusters)

        # Find representative sentence per cluster
        cluster_map = {}
        for gap in clustered:
            c = gap["cluster"]
            if c not in cluster_map:
                cluster_map[c] = []
            cluster_map[c].append(gap)

        # Build summary per cluster
        results = []
        for cluster_id, gaps in cluster_map.items():
            results.append({
                "cluster_id": cluster_id,
                "count": len(gaps),
                "representative": gaps[0]["text"],
                "papers": list(set(g["paper_title"] for g in gaps)),
                "all_sentences": [g["text"] for g in gaps]
            })

        results.sort(key=lambda x: x["count"], reverse=True)
        return results

    def summarize_gaps(self, gaps: list[dict]) -> str:
        """Format gaps into a readable summary."""
        if not gaps:
            return "No research gaps detected in the uploaded papers."

        lines = ["## Research Gaps Detected\n"]
        for i, gap in enumerate(gaps):
            lines.append(f"### Gap {i+1} — Mentioned in {gap['count']} place(s)")
            lines.append(f"**Papers:** {', '.join(gap['papers'])}")
            lines.append(f"**Representative sentence:** {gap['representative']}")
            if len(gap['all_sentences']) > 1:
                lines.append("**Related sentences:**")
                for s in gap['all_sentences'][1:3]:
                    lines.append(f"  - {s}")
            lines.append("")

        return "\n".join(lines) 
