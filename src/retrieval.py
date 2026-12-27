import os
import math
import re
from datetime import datetime

import psycopg
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


# =========================================================
# DATABASE CONFIGURATION
# =========================================================

load_dotenv()

DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


# =========================================================
# EMBEDDING MODEL
# =========================================================

model = SentenceTransformer("all-MiniLM-L6-v2")


# =========================================================
# SYNTHETIC DATA RETRIEVAL METHODS
# =========================================================

# ---------------------------------------------------------
# BASELINE SEMANTIC RETRIEVAL
# ---------------------------------------------------------

def retrieve_memories(query, top_k=3):

    query_embedding = model.encode(
        query
    ).tolist()

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                memory_id,
                content,
                memory_type,
                created_at,
                valid_from,
                valid_until,
                importance,
                embedding <=> %s::vector AS distance
            FROM memories
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (
                query_embedding,
                query_embedding,
                top_k,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    return results


# ---------------------------------------------------------
# TEMPORAL VALIDITY RETRIEVAL
# ---------------------------------------------------------

def retrieve_valid_memories(
    query,
    reference_time,
    top_k=3,
):

    query_embedding = model.encode(
        query
    ).tolist()

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                memory_id,
                content,
                memory_type,
                created_at,
                valid_from,
                valid_until,
                importance,
                embedding <=> %s::vector AS distance
            FROM memories
            WHERE
                (valid_from IS NULL OR valid_from <= %s)
                AND
                (valid_until IS NULL OR valid_until >= %s)
                AND
                (embedding <=> %s::vector) <= %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (
                query_embedding,
                reference_time,
                reference_time,
                query_embedding,
                0.60,
                query_embedding,
                top_k,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    return results


# ---------------------------------------------------------
# TEMPORAL + RECENCY RETRIEVAL
# ---------------------------------------------------------

def retrieve_recency_weighted_memories(
    query,
    reference_time,
    top_k=3,
    similarity_weight=0.8,
    recency_weight=0.2,
    decay_rate=0.01,
):

    query_embedding = model.encode(
        query
    ).tolist()

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                memory_id,
                content,
                memory_type,
                created_at,
                valid_from,
                valid_until,
                importance,
                embedding <=> %s::vector AS distance
            FROM memories
            WHERE
                (valid_from IS NULL OR valid_from <= %s)
                AND
                (valid_until IS NULL OR valid_until >= %s)
                AND
                (embedding <=> %s::vector) <= %s;
            """,
            (
                query_embedding,
                reference_time,
                reference_time,
                query_embedding,
                0.60,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    reference_dt = datetime.fromisoformat(
        reference_time
    )

    ranked_results = []

    for result in results:

        (
            memory_id,
            content,
            memory_type,
            created_at,
            valid_from,
            valid_until,
            importance,
            distance,
        ) = result

        similarity = 1 - distance

        age_days = max(
            (
                reference_dt
                - created_at
            ).total_seconds()
            / 86400,
            0,
        )

        recency = math.exp(
            -decay_rate * age_days
        )

        final_score = (
            similarity_weight * similarity
            + recency_weight * recency
        )

        ranked_results.append(
            (
                memory_id,
                content,
                memory_type,
                distance,
                similarity,
                recency,
                final_score,
            )
        )

    ranked_results.sort(
        key=lambda x: x[6],
        reverse=True,
    )

    return ranked_results[:top_k]


# ---------------------------------------------------------
# SYNTHETIC ADAPTIVE RETRIEVAL
# ---------------------------------------------------------

def retrieve_adaptive_memories(
    query,
    reference_time,
    top_k=3,
    similarity_weight=0.8,
    recency_weight=0.15,
    importance_weight=0.05,
    decay_rate=0.01,
):

    query_embedding = model.encode(
        query
    ).tolist()

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                memory_id,
                content,
                memory_type,
                created_at,
                valid_from,
                valid_until,
                importance,
                embedding <=> %s::vector AS distance
            FROM memories
            WHERE
                (valid_from IS NULL OR valid_from <= %s)
                AND
                (valid_until IS NULL OR valid_until >= %s)
                AND
                (embedding <=> %s::vector) <= %s
                AND NOT EXISTS (
                    SELECT 1
                    FROM memory_relations mr
                    WHERE
                        mr.source_memory_id = memories.memory_id
                        AND mr.relation_type = 'superseded_by'
                );
            """,
            (
                query_embedding,
                reference_time,
                reference_time,
                query_embedding,
                0.60,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    reference_dt = datetime.fromisoformat(
        reference_time
    )

    ranked_results = []

    for result in results:

        (
            memory_id,
            content,
            memory_type,
            created_at,
            valid_from,
            valid_until,
            importance,
            distance,
        ) = result

        similarity = 1 - distance

        age_days = max(
            (
                reference_dt
                - created_at
            ).total_seconds()
            / 86400,
            0,
        )

        recency = math.exp(
            -decay_rate * age_days
        )

        final_score = (
            similarity_weight * similarity
            + recency_weight * recency
            + importance_weight * importance
        )

        ranked_results.append(
            (
                memory_id,
                content,
                memory_type,
                distance,
                similarity,
                recency,
                importance,
                final_score,
            )
        )

    ranked_results.sort(
        key=lambda x: x[7],
        reverse=True,
    )

    return ranked_results[:top_k]


# =========================================================
# LOCOMO RETRIEVAL METHODS
# =========================================================

# ---------------------------------------------------------
# LOCOMO SEMANTIC BASELINE
# ---------------------------------------------------------

def retrieve_locomo_memories(
    query,
    conversation_id,
    top_k=3,
):

    query_embedding = model.encode(
        query
    ).tolist()

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                embedding <=> %s::vector AS distance
            FROM memories
            WHERE
                source = 'locomo'
                AND conversation_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (
                query_embedding,
                conversation_id,
                query_embedding,
                top_k,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    return results


# ---------------------------------------------------------
# LOCOMO RECENCY RETRIEVAL
# ---------------------------------------------------------

def retrieve_locomo_recency_memories(
    query,
    conversation_id,
    top_k=10,
    similarity_weight=0.8,
    recency_weight=0.2,
    decay_rate=0.01,
):

    query_embedding = model.encode(
        query
    ).tolist()

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT MAX(created_at)
            FROM memories
            WHERE
                source = 'locomo'
                AND conversation_id = %s;
            """,
            (conversation_id,),
        )

        reference_time = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                embedding <=> %s::vector AS distance
            FROM memories
            WHERE
                source = 'locomo'
                AND conversation_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 100;
            """,
            (
                query_embedding,
                conversation_id,
                query_embedding,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    scored_results = []

    for result in results:

        (
            memory_id,
            dialogue_id,
            content,
            speaker,
            session_id,
            created_at,
            distance,
        ) = result

        similarity = 1 - distance

        age_days = max(
            (
                reference_time
                - created_at
            ).total_seconds()
            / 86400,
            0,
        )

        recency = math.exp(
            -decay_rate * age_days
        )

        final_score = (
            similarity_weight * similarity
            + recency_weight * recency
        )

        scored_results.append(
            (
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                distance,
                similarity,
                recency,
                final_score,
            )
        )

    scored_results.sort(
        key=lambda row: row[-1],
        reverse=True,
    )

    return scored_results[:top_k]


# =========================================================
# FIRST ADAPTIVE RECENCY METHOD
# =========================================================

def query_needs_recency(query):

    recency_terms = [
        "current",
        "currently",
        "now",
        "latest",
        "recent",
        "recently",
        "today",
        "still",
        "anymore",
        "these days",
    ]

    query_lower = query.lower()

    return any(
        term in query_lower
        for term in recency_terms
    )


def retrieve_locomo_adaptive_memories(
    query,
    conversation_id,
    top_k=10,
    decay_rate=0.01,
):

    query_embedding = model.encode(
        query
    ).tolist()

    use_recency = query_needs_recency(
        query
    )

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT MAX(created_at)
            FROM memories
            WHERE
                source = 'locomo'
                AND conversation_id = %s;
            """,
            (conversation_id,),
        )

        reference_time = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                embedding <=> %s::vector AS distance
            FROM memories
            WHERE
                source = 'locomo'
                AND conversation_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 100;
            """,
            (
                query_embedding,
                conversation_id,
                query_embedding,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    scored_results = []

    for result in results:

        (
            memory_id,
            dialogue_id,
            content,
            speaker,
            session_id,
            created_at,
            distance,
        ) = result

        similarity = 1 - distance

        age_days = max(
            (
                reference_time
                - created_at
            ).total_seconds()
            / 86400,
            0,
        )

        recency = math.exp(
            -decay_rate * age_days
        )

        if use_recency:

            similarity_weight = 0.8
            recency_weight = 0.2

        else:

            similarity_weight = 1.0
            recency_weight = 0.0

        final_score = (
            similarity_weight * similarity
            + recency_weight * recency
        )

        scored_results.append(
            (
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                distance,
                similarity,
                recency,
                final_score,
                use_recency,
            )
        )

    scored_results.sort(
        key=lambda row: row[-2],
        reverse=True,
    )

    return scored_results[:top_k]


# =========================================================
# TEMPORAL QUERY DETECTION
# =========================================================

def query_is_temporal(query):

    temporal_patterns = [
        r"\bwhen\b",
        r"\bwhat date\b",
        r"\bwhat day\b",
        r"\bwhat year\b",
        r"\bwhat month\b",
        r"\bhow long\b",
        r"\bhow many days\b",
        r"\bhow many weeks\b",
        r"\bhow many months\b",
        r"\bhow many years\b",
        r"\bbefore\b",
        r"\bafter\b",
        r"\bsince\b",
        r"\bago\b",
        r"\byesterday\b",
        r"\btomorrow\b",
        r"\blast week\b",
        r"\blast month\b",
        r"\blast year\b",
        r"\bfirst\b",
        r"\bpreviously\b",
        r"\bearlier\b",
        r"\blater\b",
        r"\bprior to\b",
        r"\bfollowing\b",
        r"\bwhich happened first\b",
        r"\bwhich happened later\b",
        r"\bwhat happened first\b",
        r"\bwhat happened next\b",
        r"\bhow soon\b",
    ]

    query_lower = query.lower()

    return any(
        re.search(
            pattern,
            query_lower,
        )
        for pattern in temporal_patterns
    )


# =========================================================
# TEMPORAL MEMORY SCORING
# =========================================================

def memory_temporal_score(content):

    temporal_patterns = [
        r"\byesterday\b",
        r"\btoday\b",
        r"\btomorrow\b",
        r"\blast night\b",
        r"\blast week\b",
        r"\blast month\b",
        r"\blast year\b",
        r"\bthis week\b",
        r"\bthis month\b",
        r"\bthis year\b",
        r"\b\d+\s+days?\s+ago\b",
        r"\b\d+\s+weeks?\s+ago\b",
        r"\b\d+\s+months?\s+ago\b",
        r"\b\d+\s+years?\s+ago\b",

        r"\bjanuary\b",
        r"\bfebruary\b",
        r"\bmarch\b",
        r"\bapril\b",
        r"\bmay\b",
        r"\bjune\b",
        r"\bjuly\b",
        r"\baugust\b",
        r"\bseptember\b",
        r"\boctober\b",
        r"\bnovember\b",
        r"\bdecember\b",

        r"\b20\d{2}\b",
    ]

    content_lower = content.lower()

    matches = sum(
        bool(
            re.search(
                pattern,
                content_lower,
            )
        )
        for pattern in temporal_patterns
    )

    if matches == 0:
        return 0.0

    if matches == 1:
        return 0.5

    return 1.0


# =========================================================
# LOCOMO TEMPORAL-AWARE RETRIEVAL
# =========================================================

def retrieve_locomo_temporal_memories(
    query,
    conversation_id,
    top_k=10,
    semantic_weight=0.9,
    temporal_weight=0.1,
):

    query_embedding = model.encode(
        query
    ).tolist()

    use_temporal_signal = (
        query_is_temporal(query)
    )

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                embedding <=> %s::vector AS distance
            FROM memories
            WHERE
                source = 'locomo'
                AND conversation_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 100;
            """,
            (
                query_embedding,
                conversation_id,
                query_embedding,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    scored_results = []

    for result in results:

        (
            memory_id,
            dialogue_id,
            content,
            speaker,
            session_id,
            created_at,
            distance,
        ) = result

        similarity = 1 - distance

        temporal_score = (
            memory_temporal_score(
                content
            )
        )

        if use_temporal_signal:

            final_score = (
                semantic_weight
                * similarity
                + temporal_weight
                * temporal_score
            )

        else:

            final_score = similarity

        scored_results.append(
            (
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                distance,
                similarity,
                temporal_score,
                final_score,
                use_temporal_signal,
            )
        )

    scored_results.sort(
        key=lambda row: row[-2],
        reverse=True,
    )

    return scored_results[:top_k]


# =========================================================
# CURRENT-STATE QUERY DETECTION
# =========================================================

def query_needs_current_state(query):

    current_state_patterns = [
        r"\bcurrent\b",
        r"\bcurrently\b",
        r"\bnow\b",
        r"\bright now\b",
        r"\blatest\b",
        r"\bmost recent\b",
        r"\brecent\b",
        r"\brecently\b",
        r"\btoday\b",
        r"\bstill\b",
        r"\banymore\b",
        r"\bthese days\b",
        r"\bat the moment\b",
        r"\bcurrently working\b",
        r"\bcurrently living\b",
        r"\bcurrently doing\b",
        r"\bwhere does .* live now\b",
        r"\bwhere does .* work now\b",
        r"\bwhat does .* prefer now\b",
    ]

    query_lower = query.lower()

    return any(
        re.search(
            pattern,
            query_lower,
        )
        for pattern in current_state_patterns
    )


# =========================================================
# QUERY MODE CLASSIFIER
# =========================================================

def classify_query_mode(query):
    """
    Classify a query into one of three retrieval modes:

    recency:
        The query asks about current or recent state.

    temporal:
        The query asks about timing, ordering,
        dates, or historical events.

    semantic:
        General retrieval where neither temporal
        nor recency information is required.
    """

    if query_needs_current_state(
        query
    ):
        return "recency"

    if query_is_temporal(
        query
    ):
        return "temporal"

    return "semantic"

def explain_query_mode(query):

    query_lower = query.lower()

    current_state_cues = [
        "current",
        "currently",
        "now",
        "right now",
        "latest",
        "most recent",
        "recent",
        "recently",
        "today",
        "still",
        "anymore",
        "these days",
        "at the moment",
    ]

    temporal_cues = [
        "when",
        "what date",
        "what day",
        "what year",
        "what month",
        "how long",
        "how many days",
        "how many weeks",
        "how many months",
        "how many years",
        "before",
        "after",
        "since",
        "ago",
        "yesterday",
        "tomorrow",
        "last week",
        "last month",
        "last year",
        "first",
        "previously",
        "earlier",
        "later",
        "prior to",
        "following",
        "what happened next",
        "how soon",
    ]

    for cue in current_state_cues:
        if cue in query_lower:
            return (
                "recency",
                f'Current-state cue detected: "{cue}"'
            )

    for cue in temporal_cues:
        if cue in query_lower:
            return (
                "temporal",
                f'Temporal cue detected: "{cue}"'
            )

    return (
        "semantic",
        "No temporal or current-state cue was detected."
    )

# =========================================================
# FINAL COMBINED ADAPTIVE RETRIEVAL
# =========================================================

def retrieve_locomo_combined_adaptive(
    query,
    conversation_id,
    top_k=10,
    decay_rate=0.01,
    semantic_weight_temporal=0.9,
    temporal_weight=0.1,
    semantic_weight_recency=0.8,
    recency_weight=0.2,
):

    query_embedding = model.encode(
        query
    ).tolist()

    # Decide retrieval mode once for the query.
    mode = classify_query_mode(
        query
    )

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT MAX(created_at)
            FROM memories
            WHERE
                source = 'locomo'
                AND conversation_id = %s;
            """,
            (conversation_id,),
        )

        reference_time = cursor.fetchone()[0]

        cursor.execute(
            """
            SELECT
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                embedding <=> %s::vector AS distance
            FROM memories
            WHERE
                source = 'locomo'
                AND conversation_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 100;
            """,
            (
                query_embedding,
                conversation_id,
                query_embedding,
            ),
        )

        results = cursor.fetchall()

    connection.close()

    scored_results = []

    for result in results:

        (
            memory_id,
            dialogue_id,
            content,
            speaker,
            session_id,
            created_at,
            distance,
        ) = result

        similarity = 1 - distance

        age_days = max(
            (
                reference_time
                - created_at
            ).total_seconds()
            / 86400,
            0,
        )

        recency = math.exp(
            -decay_rate * age_days
        )

        temporal_score = (
            memory_temporal_score(
                content
            )
        )


        # -------------------------------------------------
        # CURRENT / RECENT QUERY
        # -------------------------------------------------

        if mode == "recency":

            final_score = (
                semantic_weight_recency
                * similarity
                + recency_weight
                * recency
            )


        # -------------------------------------------------
        # TEMPORAL / HISTORICAL QUERY
        # -------------------------------------------------

        elif mode == "temporal":

            final_score = (
                semantic_weight_temporal
                * similarity
                + temporal_weight
                * temporal_score
            )


        # -------------------------------------------------
        # GENERAL QUERY
        # -------------------------------------------------

        else:

            final_score = similarity


        scored_results.append(
            (
                memory_id,
                dialogue_id,
                content,
                speaker,
                session_id,
                created_at,
                distance,
                similarity,
                recency,
                temporal_score,
                final_score,
                mode,
            )
        )


    scored_results.sort(
        key=lambda row: row[-2],
        reverse=True,
    )

    return scored_results[:top_k]


# =========================================================
# OPTIONAL SYNTHETIC TEST
# =========================================================

if __name__ == "__main__":

    query = input(
        "Enter a query: "
    )

    reference_time = (
        "2026-10-01 12:00:00"
    )

    baseline_results = retrieve_memories(
        query
    )

    print(
        "\nBaseline semantic retrieval:\n"
    )

    for result in baseline_results:

        print(
            f"{result[1]} | "
            f"Distance: {result[7]:.4f}"
        )


    valid_results = retrieve_valid_memories(
        query,
        reference_time,
    )

    print(
        "\nSemantic + Temporal validity retrieval:\n"
    )

    for result in valid_results:

        print(
            f"{result[1]} | "
            f"Distance: {result[7]:.4f}"
        )


    recency_results = retrieve_recency_weighted_memories(
        query,
        reference_time,
    )

    print(
        "\nSemantic + Temporal + "
        "recency-weighted retrieval:\n"
    )

    for result in recency_results:

        print(
            f"{result[1]} | "
            f"Distance: {result[3]:.4f} | "
            f"Similarity: {result[4]:.4f} | "
            f"Recency: {result[5]:.4f} | "
            f"Final Score: {result[6]:.4f}"
        )


    adaptive_results = retrieve_adaptive_memories(
        query,
        reference_time,
    )

    print(
        "\nSemantic + Temporal + Recency + "
        "Importance retrieval:\n"
    )

    for result in adaptive_results:

        print(
            f"{result[1]} | "
            f"Similarity: {result[4]:.4f} | "
            f"Recency: {result[5]:.4f} | "
            f"Importance: {result[6]:.2f} | "
            f"Final Score: {result[7]:.4f}"
        )