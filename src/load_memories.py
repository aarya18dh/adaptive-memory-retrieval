import json
import os

import psycopg
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


# Load environment variables from .env
load_dotenv()

DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Load memories from JSON
with open("data/sample_memories.json", "r", encoding="utf-8") as file:
    memories = json.load(file)


# Connect to PostgreSQL
connection = psycopg.connect(
    host=DB_HOST,
    port=DB_PORT,
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASSWORD
)


with connection.cursor() as cursor:
    for memory in memories:

        # Generate a 384-dimensional embedding
        embedding = model.encode(memory["content"]).tolist()

        cursor.execute(
            """
            INSERT INTO memories (
                content,
                memory_type,
                created_at,
                valid_from,
                valid_until,
                importance,
                confidence,
                embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                memory["content"],
                memory["memory_type"],
                memory["created_at"],
                memory["valid_from"],
                memory["valid_until"],
                memory["importance"],
                memory["confidence"],
                embedding
            )
        )


connection.commit()
connection.close()

print(f"Successfully inserted {len(memories)} memories.")