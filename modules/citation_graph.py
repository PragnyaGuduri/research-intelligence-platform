import networkx as nx
import re
import os
from modules.pdf_processor import Paper

class CitationGraph:
    def __init__(self):
        self.graph = nx.DiGraph()

    def extract_cited_titles(self, references: list[str]) -> list[str]:
        """Extract cited paper titles/authors from reference strings."""
        cited = []
        for ref in references:
            ref = re.sub(r'^\[\d+\]\s*', '', ref)
            ref = re.sub(r'^\d+\.\s*', '', ref)
            short = ref[:80].strip()
            if len(short) > 15:
                cited.append(short)
        return cited

    def build(self, papers: list[Paper]):
        """Build citation graph from list of papers."""
        # Add all papers as nodes
        for paper in papers:
            self.graph.add_node(
                paper.filename,
                title=paper.title,
                filename=paper.filename,
                num_references=len(paper.references)
            )

        # Add citation edges
        for paper in papers:
            cited_titles = self.extract_cited_titles(paper.references)
            for cited in cited_titles:
                # Check if cited paper matches any paper in our collection
                for other_paper in papers:
                    if other_paper.filename != paper.filename:
                        if (other_paper.title.lower()[:30] in cited.lower() or
                                cited.lower()[:30] in other_paper.title.lower()):
                            self.graph.add_edge(paper.filename, other_paper.filename)

            # Always add reference nodes even if not in our collection
            for cited in cited_titles[:10]:
                clean_name = cited[:40].strip()
                if clean_name and clean_name not in self.graph:
                    self.graph.add_node(clean_name, title=clean_name,
                                       filename="external", num_references=0)
                if clean_name:
                    self.graph.add_edge(paper.filename, clean_name)

        print(f"Citation graph built: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")

    def get_pagerank(self) -> dict:
        """Run PageRank to find most influential papers."""
        if self.graph.number_of_nodes() == 0:
            return {}
        try:
            return nx.pagerank(self.graph, alpha=0.85)
        except Exception:
            return {node: 1.0 for node in self.graph.nodes()}

    def get_top_papers(self, n: int = 10) -> list[tuple]:
        """Return top N papers by PageRank influence score."""
        scores = self.get_pagerank()
        sorted_papers = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_papers[:n]

    def visualize(self, output_path: str = "outputs/graphs/citation_graph.html"):
        """Generate interactive HTML citation graph using PyVis."""
        try:
            from pyvis.network import Network
        except ImportError:
            print("PyVis not installed!")
            return

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        pagerank = self.get_pagerank()

        net = Network(height="600px", width="100%",
                     bgcolor="#1a1a2e", font_color="white",
                     directed=True)
        net.barnes_hut()

        for node in self.graph.nodes():
            data = self.graph.nodes[node]
            score = pagerank.get(node, 0.1)
            size = max(10, min(50, score * 500))
            is_uploaded = data.get('filename', '') != 'external'
            color = "#e94560" if is_uploaded else "#0f3460"
            label = node[:30] + "..." if len(node) > 30 else node
            net.add_node(node, label=label, size=size,
                        color=color, title=data.get('title', node))

        for edge in self.graph.edges():
            net.add_edge(edge[0], edge[1], color="#444444")

        net.save_graph(output_path)
        print(f"Citation graph saved to {output_path}")
        return output_path 
