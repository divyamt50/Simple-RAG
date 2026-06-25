# 1 - make the embedder => asyncOpenAI
# 2 - make the embedding => embedder.
# 3 - come to main
# 4 - make the connection
# 5 - register the vector
# 6 - make the table
# 7 - make the index using hnsw vector_cosine_ops
# 8 - embed the corpus
# 9 - save it in the db
# 10 - commit the db
# 11 - retreive it
# 12 - get the text
# 13 - embed it
# 14 - now calculate the vector cosine angle
# 15 - sort on the it
# 16 - limit 1
# 17 - get the first and return it

import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from schema import AskList
import psycopg
from pgvector.psycopg import register_vector_async

load_dotenv()

GEMINI_KEY = os.getenv("GEMINI_KEY")
GEMINI_BASE = os.getenv("GEMINI_BASE")
MODEL = "gemini-embedding-001"

embedder = AsyncOpenAI(
    api_key=GEMINI_KEY,
    base_url=GEMINI_BASE,
    max_retries=0
)

with open('catfact.txt', 'r') as file:
    description = file.read()
    res_text_list = description.split("\n")

async def embed(inputText:AskList) -> list[list[float]]:
    resp = await embedder.embeddings.create(
        model=MODEL,
        input=inputText.queries
    )

    return [d.embedding for d in resp.data]

async def main(body:AskList = AskList(queries=res_text_list)):
    conn = await psycopg.AsyncConnection.connect(
        "postgres://postgres:password@localhost:5432/postgres_db"
        )
    await conn.execute("""
                        CREATE EXTENSION IF NOT EXISTS vector
                        """)
    
    await register_vector_async(conn)

    
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents(
            id BIGSERIAL PRIMARY KEY,
            content TEXT NOT NULL,
            embedding VECTOR(768)
        )
        """
    )

    await conn.execute(
        """
            CREATE INDEX IF NOT EXISTS doc_idx
            ON documents USING hnsw(embedding vector_cosine_ops);
        """
    )
    
    corpus = body.queries
    
    vector = await embed(body)

    for content, vec in zip(corpus, vector):
        await conn.execute(
            """
            INSERT INTO documents(content, embedding) 
            VALUES(%s, %s)
            """,(content, vec)
        )

    await conn.commit()

    await conn.close()

#retreive
async def retrieve(query:str):
    qvec = await embed(AskList(queries=[query]))

    conn = await psycopg.AsyncConnection.connect(
        'postgres://postgres:password@localhost:5432/postgres_db'
        )
    
    await register_vector_async(conn)
    
    res = []
    
    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT content, 1 - (embedding <=> %s) AS SIMILARITY
            FROM documents
            ORDER BY embedding <=> %s
            LIMIT 1
            """,(qvec[0], qvec[0])
        )
        rows = await cur.fetchall()
        for row in rows:
            res.append(f"Text {row[0]}, Score {row[1]:.3f}")
    
        await conn.close()
    return res