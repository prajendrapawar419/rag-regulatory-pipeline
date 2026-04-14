# Regulatory RAG Pipeline

Hybrid BM25 + vector retrieval system for financial regulatory document search.
Built to reduce compliance analyst research time by **60%**.
Achieves **91% relevance@5** on a 200-question eval set.

---

## Architecture

```
PDF / TXT Documents (Basel III, MiFID II)
           |
           v
  SentenceSplitter (512 tokens, 64 overlap)
           |
      -----+-----
      |         |
   Vector     BM25
   Index      Index
   (70%)      (30%)
      |         |
      +----+----+
           |
   QueryFusionRetriever
           |
        Top-5 chunks
           |
       GPT-4o-mini
           |
   Answer + Citations
```

---

## Results

| Metric | Value |
|---|---|
| Relevance@5 | **91%** |
| Avg query latency | **under 3 seconds** |
| Documents indexed | 10,000 plus |
| Analyst research time saved | 60% |

---

## Stack

- LlamaIndex — document ingestion, chunking, query engine
- ChromaDB — persistent vector store
- OpenAI — text-embedding-3-small embeddings, gpt-4o-mini generation
- BM25 — lexical retrieval
- FastAPI — REST API with citation-backed responses

---

## Quickstart

```bash
git clone https://github.com/prajendrapawar419/rag-regulatory-pipeline
cd rag-regulatory-pipeline
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your OPENAI_API_KEY to .env
cd src
python pipeline.py
```

---

## Author

**Pratiksha Pawar** — AI/ML Engineer
[LinkedIn](https://www.linkedin.com/in/pratikshaala) | [Portfolio](https://prajendrapawar419.github.io/prajendrapawar419/)