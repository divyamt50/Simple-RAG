# Simple RAG with PostgreSQL, pgvector, and Gemini Embeddings

A minimal Retrieval-Augmented Generation (RAG) implementation using:

- Python
- PostgreSQL
- pgvector
- Gemini Embeddings (`gemini-embedding-001`)
- Async OpenAI SDK
- Psycopg (async)

## Overview

This project demonstrates how to:

1. Create an embedding client using Gemini.
2. Generate embeddings for a text corpus.
3. Store embeddings inside PostgreSQL.
4. Create a vector index using HNSW.
5. Retrieve the most relevant document using cosine similarity search.

---

## Architecture

```text
Corpus (catfact.txt)
        │
        ▼
 Gemini Embeddings
        │
        ▼
  Vector Embeddings
        │
        ▼
 PostgreSQL + pgvector
        │
        ▼
  HNSW Vector Index
        │
        ▼
 Similarity Search
        │
        ▼
 Most Relevant Document
```

---

## Prerequisites

### PostgreSQL

Create a database:

```sql
CREATE DATABASE postgres_db;
```

### pgvector Extension

Enable the vector extension:

```sql
CREATE EXTENSION vector;
```

### Python Dependencies

```bash
pip install openai
pip install psycopg
pip install pgvector
pip install python-dotenv
pip install pydantic
```

---

## Environment Variables

Create a `.env` file:

```env
GEMINI_KEY=your_api_key
GEMINI_BASE=your_base_url
```

Example:

```env
GEMINI_KEY=AIza...
GEMINI_BASE=https://generativelanguage.googleapis.com/v1beta/openai/
```

---

## Project Structure

```text
.
├── main.py
├── schema.py
├── catfact.txt
├── .env
├── README.md
└── pyproject.toml
```

---

## Implementation Flow

### 1. Create the Embedder

Initialize an asynchronous Gemini embedding client:

```python
embedder = AsyncOpenAI(
    api_key=GEMINI_KEY,
    base_url=GEMINI_BASE,
    max_retries=0
)
```

---

### 2. Create Embeddings

Convert text into vector embeddings:

```python
resp = await embedder.embeddings.create(
    model="gemini-embedding-001",
    input=texts
)
```

---

### 3. Connect to PostgreSQL

```python
conn = await psycopg.AsyncConnection.connect(
    "postgres://postgres:password@localhost:5432/postgres_db"
)
```

---

### 4. Register pgvector

```python
await register_vector_async(conn)
```

This enables PostgreSQL vector support in Psycopg.

---

### 5. Create the Documents Table

```sql
CREATE TABLE IF NOT EXISTS documents(
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding VECTOR(768)
);
```

---

### 6. Create an HNSW Index

```sql
CREATE INDEX IF NOT EXISTS doc_idx
ON documents
USING hnsw(embedding vector_cosine_ops);
```

HNSW provides efficient approximate nearest-neighbor search for vector retrieval.

---

### 7. Load and Embed the Corpus

The corpus is loaded from:

```text
catfact.txt
```

and split into individual entries:

```python
description.split("\n")
```

Each entry is embedded using Gemini.

---

### 8. Store Embeddings in PostgreSQL

```python
INSERT INTO documents(content, embedding)
VALUES(%s, %s)
```

Each document is stored together with its vector representation.

---

### 9. Commit Changes

```python
await conn.commit()
```

This persists all inserted embeddings.

---

### 10. Retrieve Relevant Documents

When a query is received:

```python
await retrieve("What do cats use their whiskers for?")
```

the query is embedded using the same embedding model.

---

### 11. Calculate Cosine Similarity

pgvector provides cosine distance using:

```sql
embedding <=> query_embedding
```

Convert distance into similarity:

```sql
1 - (embedding <=> query_embedding)
```

---

### 12. Sort by Similarity

```sql
ORDER BY embedding <=> %s
```

Documents closest to the query vector appear first.

---

### 13. Return the Best Match

```sql
LIMIT 1
```

Only the most relevant document is returned.

---

## Retrieval Query

```sql
SELECT
    content,
    1 - (embedding <=> %s) AS similarity
FROM documents
ORDER BY embedding <=> %s
LIMIT 1;
```

---

## Example

### Input

```python
await retrieve("What do cats use their whiskers for?")
```

### Output

```text
Text: Cats use their whiskers to measure gaps and navigate.
Score: 0.913
```

---

## RAG Pipeline Summary

1. Load corpus from `catfact.txt`
2. Create Gemini embedding client
3. Generate embeddings for the corpus
4. Connect to PostgreSQL
5. Register pgvector support
6. Create the documents table
7. Create an HNSW vector index
8. Store document embeddings
9. Commit data to the database
10. Embed the user query
11. Compute cosine similarity
12. Sort results by similarity
13. Return the top matching document

---

## Tech Stack

- Python
- Gemini Embeddings (`gemini-embedding-001`)
- Async OpenAI SDK
- PostgreSQL
- pgvector
- Psycopg
- python-dotenv

This project demonstrates the retrieval layer of a RAG system using PostgreSQL as a vector database and Gemini embeddings for semantic search.
