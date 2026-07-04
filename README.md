# langchain-doc-qa

A conversational Document Q&A system built with **LangChain**, combining vector search, keyword Graph RAG, and conversation memory — so follow-up questions work correctly.

> **Companion project:** [doc-qa-bot](https://github.com/Ganapathymh/doc-qa-bot) implements the same system from scratch without LangChain — great for understanding what LangChain does under the hood.

## What it does

- Upload any PDF → ask questions in natural language
- **Conversation memory** — follow-up questions like "What about the deadline?" work correctly
- **Graph RAG** — keyword graph expands vector search results to catch related chunks
- **History-aware retrieval** — vague follow-ups are condensed into specific questions before retrieval
- REST API backend + React frontend (purple theme)

## Tech Stack

| Layer | Technology |
|---|---|
| PDF loading | `PyMuPDFLoader` (LangChain) |
| Text splitting | `RecursiveCharacterTextSplitter` (LangChain) |
| Embeddings | `HuggingFaceEmbeddings` — `all-MiniLM-L6-v2` (local, no API) |
| Vector store | `Chroma` (LangChain) |
| Graph RAG | NetworkX keyword graph + custom `GraphRetriever(BaseRetriever)` |
| LLM | `ChatGroq` — `llama-3.1-8b-instant` (free tier) |
| Memory | `ConversationBufferMemory` (LangChain) |
| Chain | `ConversationalRetrievalChain` (LangChain) |
| Backend | FastAPI |
| Frontend | React + Vite |

## Architecture

```
PDF Upload
   │
   ▼
PyMuPDFLoader → RecursiveCharacterTextSplitter
   │
   ├──→ Chroma.from_documents()     (embed + store all chunks)
   └──→ _build_graph()              (NetworkX keyword graph)
              │
              ▼
        GraphRetriever(BaseRetriever)
        — plugs into ConversationalRetrievalChain
              │
              ▼
   ConversationalRetrievalChain
   ┌──────────────────────────────────────┐
   │ Step 1: Condense question + history  │  LLM call #1
   │ Step 2: GraphRetriever               │  vector search + graph expand
   │ Step 3: Answer with chunks + history │  LLM call #2
   │ Step 4: Save to memory (automatic)   │
   └──────────────────────────────────────┘
```

## How to run

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate          # Windows
pip install --prefer-binary -r requirements.txt

# Set up your API key
copy .env.example .env
# Edit .env and add your Groq key from https://console.groq.com

uvicorn main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` → upload a PDF → start asking questions.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/upload` | Upload PDF → returns `session_id`, `chunks`, `pages`, `edges` |
| POST | `/ask` | Ask question → returns `answer`, `seed_chunks`, `graph_chunks` |

## Key LangChain Concepts Used

| Concept | Class | Purpose |
|---|---|---|
| Document Loader | `PyMuPDFLoader` | PDF → Document objects with metadata |
| Text Splitter | `RecursiveCharacterTextSplitter` | Smart boundary-aware chunking |
| Embeddings | `HuggingFaceEmbeddings` | Local sentence vectors |
| Vector Store | `Chroma` | Semantic similarity search |
| LLM | `ChatGroq` | Swappable LLM interface |
| Memory | `ConversationBufferMemory` | Full conversation history |
| Chain | `ConversationalRetrievalChain` | 3-step history-aware Q&A |
| Custom Retriever | `GraphRetriever(BaseRetriever)` | Vector search + graph expansion |

## What Graph RAG adds

Vector search finds chunks **semantically similar** to the query.
The keyword graph finds chunks **topically connected** to those seeds — even if their embeddings aren't close.

Example: asking "What is the return deadline?" retrieves return-policy chunks via vector search, and the graph also pulls in the exchange-deadline chunk (shares keywords: `days`, `purchase`) which vector search scored too low to include alone.
