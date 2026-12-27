import json
import os
from datetime import datetime

import psycopg
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


load_dotenv()

DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


model = SentenceTransformer("all-MiniLM-L6-v2")


def parse_timestamp(timestamp_string):
    return datetime.strptime(
        timestamp_string,
        "%I:%M %p on %d %B, %Y"
    )


with open(
    "data/locomo10.json",
    "r",
    encoding="utf-8"
) as file:
    data = json.load(file)


connection = psycopg.connect(
    host=DB_HOST,
    port=DB_PORT,
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASSWORD
)


inserted = 0
skipped = 0


with connection.cursor() as cursor:

    for sample in data:

        sample_id = sample["sample_id"]
        conversation = sample["conversation"]

        session_keys = [
            key
            for key in conversation.keys()
            if key.startswith("session_")
            and not key.endswith("_date_time")
        ]

        for session_key in session_keys:

            timestamp_string = conversation.get(
                f"{session_key}_date_time"
            )

            if timestamp_string is None:
                continue

            created_at = parse_timestamp(timestamp_string)

            turns = conversation[session_key]

            for turn in turns:

                content = turn["text"]
                dialogue_id = turn["dia_id"]
                speaker = turn["speaker"]

                embedding = model.encode(content).tolist()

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
                        embedding,
                        conversation_id,
                        session_id,
                        dialogue_id,
                        speaker,
                        source
                    )
                    VALUES (
                        %s,
                        %s,
                        %s,
                        %s,
                        %s,
                        %s,
                        %s,
                        %s,
                        %s,
                        %s,
                        %s,
                        %s,
                        %s
                    )
                    ON CONFLICT (
                        conversation_id,
                        dialogue_id
                    )
                    DO NOTHING;
                    """,
                    (
                        content,
                        "conversation",
                        created_at,
                        created_at,
                        None,
                        0.5,
                        1.0,
                        embedding,
                        sample_id,
                        session_key,
                        dialogue_id,
                        speaker,
                        "locomo"
                    )
                )

                if cursor.rowcount == 1:
                    inserted += 1
                else:
                    skipped += 1


connection.commit()
connection.close()


print(f"Inserted: {inserted}")
print(f"Skipped: {skipped}")