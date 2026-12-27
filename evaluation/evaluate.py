import json
import time
import csv
import os

import psycopg
from dotenv import load_dotenv

from src.retrieval import (
    retrieve_memories,
    retrieve_valid_memories,
    retrieve_recency_weighted_memories,
    retrieve_adaptive_memories
)

REFERENCE_TIME = "2026-10-01 12:00:00"
TOP_K = 3

load_dotenv()

DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


def get_memory_ids(results, method):
    if method in ["semantic", "temporal"]:
        return [row[0] for row in results]

    if method in ["recency", "adaptive"]:
        return [row[0] for row in results]

    return []

def get_superseded_memory_ids():
    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD
    )

    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT source_memory_id
            FROM memory_relations
            WHERE relation_type = 'superseded_by';
            """
        )

        rows = cursor.fetchall()

    connection.close()

    return {row[0] for row in rows}

def evaluate_method(method_name, retrieval_function, queries):
    total_queries = len(queries)
    correct_top1 = 0
    recall_scores = []
    latencies = []

    superseded_ids = get_superseded_memory_ids()

    contradictory_retrievals = 0
    total_retrieved = 0

    for item in queries:
        query = item["query"]
        expected_ids = set(item["expected_memory_ids"])

        start = time.perf_counter()

        if method_name == "semantic":
            results = retrieval_function(query, top_k=TOP_K)

        elif method_name == "temporal":
            results = retrieval_function(
                query,
                REFERENCE_TIME,
                top_k=TOP_K
            )

        else:
            results = retrieval_function(
                query,
                REFERENCE_TIME,
                top_k=TOP_K
            )

        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        retrieved_ids = get_memory_ids(results, method_name)

        total_retrieved += len(retrieved_ids)
        contradictory_retrievals += sum(
            1
            for memory_id in retrieved_ids
            if memory_id in superseded_ids
        )
        
        if retrieved_ids:
            if retrieved_ids[0] in expected_ids:
                correct_top1 += 1
            else:
                print(
                f"\n[{method_name}] Incorrect Top-1"
                f"\nQuery: {query}"
                f"\nExpected: {sorted(expected_ids)}"
                f"\nRetrieved: {retrieved_ids}"
            )

        relevant_retrieved = len(
            expected_ids.intersection(retrieved_ids)
)

        recall = relevant_retrieved / len(expected_ids)
        recall_scores.append(recall)

    top1_accuracy = correct_top1 / total_queries
    recall_at_k = sum(recall_scores) / total_queries
    avg_latency = sum(latencies) / total_queries

    contradiction_rate = (
    contradictory_retrievals / total_retrieved
    if total_retrieved > 0
    else 0
    )

    return {
    "method": method_name,
    "top1_accuracy": top1_accuracy,
    "recall_at_3": recall_at_k,
    "contradiction_rate": contradiction_rate,
    "avg_latency_ms": avg_latency
}


def main():
    with open(
        "data/evaluation_queries.json",
        "r",
        encoding="utf-8"
    ) as file:
        queries = json.load(file)

    methods = [
        ("semantic", retrieve_memories),
        ("temporal", retrieve_valid_memories),
        ("recency", retrieve_recency_weighted_memories),
        ("adaptive", retrieve_adaptive_memories)
    ]

    all_results = []

    for method_name, function in methods:
        result = evaluate_method(
            method_name,
            function,
            queries
        )

        all_results.append(result)

    print("\nEvaluation Results\n")

    print(
        f"{'Method':<12}"
        f"{'Top-1 Accuracy':<18}"
        f"{'Recall@3':<12}"
        f"{'Contradiction':<16}"
        f"{'Avg Latency (ms)':<18}"
    )

    print("-" * 76)

    for result in all_results:
        print(
            f"{result['method']:<12}"
            f"{result['top1_accuracy']:<18.3f}"
            f"{result['recall_at_3']:<12.3f}"
            f"{result['contradiction_rate']:<16.3f}"
            f"{result['avg_latency_ms']:<18.2f}"
        )

    with open(
        "evaluation/evaluation_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "top1_accuracy",
                "recall_at_3",
                "contradiction_rate",
                "avg_latency_ms"
            ]
        )

        writer.writeheader()
        writer.writerows(all_results)

    print(
        "\nResults saved to "
        "evaluation/evaluation_results.csv"
    )


if __name__ == "__main__":
    main()