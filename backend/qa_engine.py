"""
LangChain + Graph RAG Document Q&A Engine
==========================================
This version combines the best of both projects:

  FROM langchain-doc-qa  →  Document Loader, Text Splitter, HuggingFace Embeddings,
                             Chroma Vector Store, ChatGroq, ConversationBufferMemory,
                             ConversationalRetrievalChain (history-aware Q&A + memory)

  FROM doc-qa-bot        →  Keyword extraction, NetworkX graph, neighbor expansion
                             (catches topically related chunks that vector search misses)

  NEW                    →  GraphRetriever — a custom LangChain Retriever that runs
                             vector search first, then expands results via the graph.
                             Plugs into ConversationalRetrievalChain as a drop-in replacement
                             for the plain vectorstore.as_retriever().

Pipeline (upload):
  PDF → PyMuPDFLoader → RecursiveCharacterTextSplitter → HuggingFaceEmbeddings
      → Chroma (vector store) + NetworkX graph (keyword graph) → ConversationalRetrievalChain

Pipeline (question):
  Question → [ConversationalRetrievalChain]
               Step 1: Condense question with chat history (LLM call #1)
               Step 2: GraphRetriever — vector search + graph expansion
               Step 3: Answer with retrieved chunks + history (LLM call #2)
             → Answer
"""

import os
import re
import uuid
from collections import Counter
from typing import Any, List
from dotenv import load_dotenv

load_dotenv()   # reads GROQ_API_KEY from backend/.env

import networkx as nx

# ── LangChain: Document Loader ────────────────────────────────────────────────
from langchain_community.document_loaders import PyMuPDFLoader

# ── LangChain: Text Splitter ──────────────────────────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── LangChain: Embeddings ─────────────────────────────────────────────────────
from langchain_huggingface import HuggingFaceEmbeddings

# ── LangChain: Vector Store ───────────────────────────────────────────────────
from langchain_chroma import Chroma

# ── LangChain: LLM ───────────────────────────────────────────────────────────
from langchain_groq import ChatGroq

# ── LangChain: Memory ─────────────────────────────────────────────────────────
from langchain.memory import ConversationBufferMemory

# ── LangChain: Chain ──────────────────────────────────────────────────────────
from langchain.chains import ConversationalRetrievalChain

# ── LangChain: Custom Retriever base class ────────────────────────────────────
# BaseRetriever is the interface every retriever must implement.
# It requires one method: _get_relevant_documents(query) → list[Document]
# Once you implement that, your retriever plugs into ANY LangChain chain
# exactly like the built-in vectorstore retriever.
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_API_KEY    = os.environ.get("GROQ_API_KEY", "")
EMBED_MODEL     = "all-MiniLM-L6-v2"
GROQ_MODEL      = "llama-3.1-8b-instant"
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 50
TOP_K           = 5
GRAPH_NEIGHBORS = 2    # how many graph neighbors to pull per seed chunk
MIN_SHARED_KW   = 2    # minimum shared keywords to create a graph edge

STOPWORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "by","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall",
    "can","this","that","these","those","it","its","they","them","their",
    "we","our","you","your","he","she","his","her","i","my","as","from",
    "not","also","which","who","what","when","where","how","all","any",
    "so","if","then","than","into","about","up","out","over","after",
    "just","more","some","such","each","other","there","been",
}

# ── Embedding singleton ───────────────────────────────────────────────────────
_embeddings = None

def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        print("Loading embedding model…")
        _embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        print("Embedding model ready.")
    return _embeddings


# ═════════════════════════════════════════════════════════════════════════════
# GraphRetriever — the NEW piece that didn't exist in either project alone
#
# This is a custom LangChain Retriever. It works in two phases:
#
#   Phase 1 — Vector search:
#     Ask Chroma for the TOP_K most similar chunks to the question.
#     These are called "seed" chunks.
#
#   Phase 2 — Graph expansion:
#     For each seed chunk, look at its neighbors in the NetworkX graph
#     (chunks that share ≥ MIN_SHARED_KW keywords with it).
#     Add the top GRAPH_NEIGHBORS neighbors to the result set.
#
# The combined result is a richer context than either approach alone.
# Because it implements BaseRetriever, it plugs directly into
# ConversationalRetrievalChain — the chain has no idea it's doing
# anything extra beyond a standard retrieval call.
# ═════════════════════════════════════════════════════════════════════════════
class GraphRetriever(BaseRetriever):
    """
    Custom LangChain retriever: vector search + keyword-graph expansion.
    Implements BaseRetriever so it plugs into any LangChain chain.
    """
    vectorstore    : Any            # Chroma instance
    graph          : Any            # nx.Graph — nodes=chunk indices, edges=shared keywords
    docs           : List[Document] # all chunk Documents (to look up by index)
    k              : int = TOP_K
    graph_neighbors: int = GRAPH_NEIGHBORS

    class Config:
        arbitrary_types_allowed = True   # needed because nx.Graph isn't a pydantic type

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        """
        Called automatically by ConversationalRetrievalChain during retrieval.
        The chain passes the condensed question as `query`.
        """

        # ── Phase 1: Vector search ─────────────────────────────────────────
        # similarity_search() embeds the query and returns the k closest Documents.
        # Each Document has metadata["chunk_id"] so we can look it up in the graph.
        seed_docs = self.vectorstore.similarity_search(query, k=self.k)
        seed_ids  = [d.metadata["chunk_id"] for d in seed_docs]

        # ── Phase 2: Graph expansion ───────────────────────────────────────
        expanded = set(seed_ids)

        for sid in seed_ids:
            if sid not in self.graph:
                continue

            # Sort neighbors by edge weight (number of shared keywords)
            # so the most strongly connected chunks come first
            neighbors = sorted(
                self.graph.neighbors(sid),
                key    = lambda n: self.graph[sid][n]["weight"],
                reverse= True,
            )
            for n in neighbors[:self.graph_neighbors]:
                expanded.add(n)

        # ── Build final Document list ──────────────────────────────────────
        # Sort by chunk_id to preserve reading order in the context
        all_ids = sorted(expanded)
        return [self.docs[i] for i in all_ids]


# ═════════════════════════════════════════════════════════════════════════════
# Graph building helpers (same logic as doc-qa-bot, adapted for Documents)
# ═════════════════════════════════════════════════════════════════════════════
def _keywords(text: str, top_n: int = 10) -> set:
    """Extract the top_n most frequent meaningful words from a chunk."""
    words    = re.findall(r'\b[a-z]{4,}\b', text.lower())
    filtered = [w for w in words if w not in STOPWORDS]
    return {w for w, _ in Counter(filtered).most_common(top_n)}


def _build_graph(docs: List[Document]) -> nx.Graph:
    """
    Build a NetworkX graph where:
      - Each node  = a chunk (identified by its chunk_id in metadata)
      - Each edge  = two chunks share ≥ MIN_SHARED_KW keywords
      - Edge weight = number of shared keywords (stronger = more related)
    """
    G = nx.Graph()

    # Add one node per chunk, storing its keywords as a node attribute
    for doc in docs:
        i = doc.metadata["chunk_id"]
        G.add_node(i, keywords=_keywords(doc.page_content))

    # Compare every pair of chunks — O(n²) but fast for typical document sizes
    n = len(docs)
    for i in range(n):
        for j in range(i + 1, n):
            shared = G.nodes[i]["keywords"] & G.nodes[j]["keywords"]
            if len(shared) >= MIN_SHARED_KW:
                G.add_edge(i, j, weight=len(shared))

    return G


# ═════════════════════════════════════════════════════════════════════════════
# QAEngine
# ═════════════════════════════════════════════════════════════════════════════
class QAEngine:
    """
    One instance per uploaded PDF session.
    Holds the Chroma vectorstore, the NetworkX graph, the memory, and the chain.
    """

    def __init__(self):
        self.vectorstore = None
        self.graph       = None
        self.docs        = []
        self.chain       = None
        self.memory      = None
        self._pages      = 0
        self._chunks     = 0

    def load_pdf(self, pdf_path: str) -> dict:
        """
        Full pipeline: Load → Split → Embed+Store → Build Graph → Build Chain
        Returns stats for the frontend.
        """

        # ── Step 1: Document Loader ───────────────────────────────────────────
        # One Document per page, with metadata auto-filled
        loader   = PyMuPDFLoader(pdf_path)
        raw_docs = loader.load()
        self._pages = len(raw_docs)

        # ── Step 2: Text Splitter ─────────────────────────────────────────────
        # Tries paragraph → line → word boundaries before cutting characters
        splitter = RecursiveCharacterTextSplitter(
            chunk_size    = CHUNK_SIZE,
            chunk_overlap = CHUNK_OVERLAP,
        )
        docs = splitter.split_documents(raw_docs)
        self._chunks = len(docs)

        # Stamp each chunk with a numeric ID — needed to bridge LangChain
        # Documents and the integer-indexed NetworkX graph
        for i, doc in enumerate(docs):
            doc.metadata["chunk_id"] = i

        self.docs = docs

        # ── Step 3: Vector Store ──────────────────────────────────────────────
        # Embeds all chunks and stores vectors + text + metadata in Chroma
        collection_name  = f"pdf_{uuid.uuid4().hex[:8]}"
        self.vectorstore = Chroma.from_documents(
            documents       = docs,
            embedding       = get_embeddings(),
            collection_name = collection_name,
        )

        # ── Step 4: Build Keyword Graph ───────────────────────────────────────
        # Nodes = chunk indices, edges = shared keyword count ≥ MIN_SHARED_KW
        self.graph = _build_graph(docs)

        # ── Step 5: Build the GraphRetriever ──────────────────────────────────
        # This custom retriever does vector search THEN graph expansion.
        # From ConversationalRetrievalChain's point of view, it's just a
        # regular retriever — the chain calls .invoke(query) on it and
        # gets back a list of Documents. It doesn't know anything extra is happening.
        graph_retriever = GraphRetriever(
            vectorstore     = self.vectorstore,
            graph           = self.graph,
            docs            = self.docs,
            k               = TOP_K,
            graph_neighbors = GRAPH_NEIGHBORS,
        )

        # ── Step 6: Memory ────────────────────────────────────────────────────
        # Stores the full conversation so follow-up questions work correctly
        self.memory = ConversationBufferMemory(
            memory_key      = "chat_history",
            return_messages = True,
            output_key      = "answer",
        )

        # ── Step 7: LLM ───────────────────────────────────────────────────────
        api_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            raise ValueError(
                "No Groq API key found.\n"
                "  Paste your key into GROQ_API_KEY at the top of qa_engine.py\n"
                "  or set: $env:GROQ_API_KEY = 'your-key'"
            )
        llm = ChatGroq(api_key=api_key, model=GROQ_MODEL, temperature=0)

        # ── Step 8: ConversationalRetrievalChain ──────────────────────────────
        # Uses graph_retriever instead of the plain vectorstore retriever.
        # Everything else is identical to the LangChain-only version:
        #   Call 1 — condense question + history → standalone question
        #   Call 2 — graph_retriever fetches chunks, LLM answers with history
        self.chain = ConversationalRetrievalChain.from_llm(
            llm                     = llm,
            retriever               = graph_retriever,   # ← the only change vs before
            memory                  = self.memory,
            return_source_documents = True,
            verbose                 = False,
        )

        return {
            "characters": sum(len(d.page_content) for d in raw_docs),
            "chunks"    : self._chunks,
            "pages"     : self._pages,
            "edges"     : self.graph.number_of_edges(),  # graph stat for frontend
        }

    def ask(self, question: str) -> dict:
        """
        History-aware Q&A with graph-expanded retrieval.
        The chain internally:
          1. Condenses the question with memory  (LLM call #1)
          2. Calls GraphRetriever                (vector search + graph expansion)
          3. Answers with chunks + history       (LLM call #2)
          4. Writes new Q+A to memory            (automatic)
        """
        if not self.chain:
            raise ValueError("No PDF loaded. Call load_pdf() first.")

        result = self.chain.invoke({"question": question})

        source_docs  = result.get("source_documents", [])
        seed_count   = min(TOP_K, len(source_docs))        # first TOP_K = from vector search
        graph_count  = len(source_docs) - seed_count       # remainder = added by graph

        return {
            "answer"      : result["answer"],
            "sources_used": len(source_docs),
            "seed_chunks" : seed_count,
            "graph_chunks": graph_count,
        }
