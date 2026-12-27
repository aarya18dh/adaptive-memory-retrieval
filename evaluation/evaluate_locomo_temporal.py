import json
import time

from src.retrieval import retrieve_locomo_temporal_memories


TOP_K_VALUES = [1, 3, 5, 10]
TARGET_CATEGORY = 2


def evaluate_locomo_temporal():

    with open(
        "data/locomo10.json",
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    total_questions = 0
    total_latency = 0.0
    temporal_trigger_count = 0

    hits = {
        k: 0
        for k in TOP_K_VALUES
    }

    recall_sums = {
        k: 0.0
        for k in TOP_K_VALUES
    }

    for sample in data:

        conversation_id = sample["sample_id"]

        for qa in sample["qa"]:

            category = qa.get("category")

            # Only evaluate LoCoMo temporal questions
            if category != TARGET_CATEGORY:
                continue

            question = qa["question"]
            evidence = qa.get("evidence", [])

            if not evidence:
                continue

            expected_ids = set(evidence)

            start = time.perf_counter()

            results = retrieve_locomo_temporal_memories(
                question,
                conversation_id,
                top_k=max(TOP_K_VALUES)
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            total_latency += elapsed_ms
            total_questions += 1

            retrieved_ids = [
                row[1]
                for row in results
            ]

            if results and results[0][-1]:
                temporal_trigger_count += 1

            for k in TOP_K_VALUES:

                top_k_ids = set(
                    retrieved_ids[:k]
                )

                relevant_retrieved = len(
                    expected_ids.intersection(
                        top_k_ids
                    )
                )

                if relevant_retrieved > 0:
                    hits[k] += 1

                recall = (
                    relevant_retrieved
                    / len(expected_ids)
                )

                recall_sums[k] += recall

    print(
        "\nLoCoMo Temporal-Aware Evaluation "
        "(Category 2 Only)\n"
    )

    print(
        f"Questions evaluated: {total_questions}"
    )

    print(
        f"Temporal signal triggered: "
        f"{temporal_trigger_count}"
    )

    print(
        f"Trigger rate: "
        f"{temporal_trigger_count / total_questions:.3f}"
    )

    for k in TOP_K_VALUES:

        hit_rate = (
            hits[k] / total_questions
        )

        recall = (
            recall_sums[k] / total_questions
        )

        print(
            f"Hit@{k}: {hit_rate:.3f} | "
            f"Evidence Recall@{k}: {recall:.3f}"
        )

    avg_latency = (
        total_latency / total_questions
    )

    print(
        f"\nAverage query latency: "
        f"{avg_latency:.2f} ms"
    )


if __name__ == "__main__":
    evaluate_locomo_temporal()