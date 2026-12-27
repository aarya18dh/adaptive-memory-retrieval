import json
import time
from collections import defaultdict

from src.retrieval import retrieve_locomo_adaptive_memories


TOP_K_VALUES = [1, 3, 5, 10]


def evaluate_locomo_adaptive():

    with open(
        "data/locomo10.json",
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    total_questions = 0
    total_latency = 0.0

    hits = {
        k: 0
        for k in TOP_K_VALUES
    }

    recall_sums = {
        k: 0.0
        for k in TOP_K_VALUES
    }

    category_stats = defaultdict(
        lambda: {
            "count": 0,
            "hit_at_1": 0,
            "hit_at_3": 0,
            "hit_at_5": 0,
            "hit_at_10": 0
        }
    )

    recency_used_count = 0

    for sample in data:

        conversation_id = sample["sample_id"]

        for qa in sample["qa"]:

            question = qa["question"]
            evidence = qa.get("evidence", [])
            category = qa.get("category", "unknown")

            if not evidence:
                continue

            expected_ids = set(evidence)

            start = time.perf_counter()

            results = retrieve_locomo_adaptive_memories(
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

            # The last item in each adaptive result
            # tells us whether recency was used.
            if results and results[0][-1]:
                recency_used_count += 1

            category_stats[category]["count"] += 1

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

                    category_stats[category][
                        f"hit_at_{k}"
                    ] += 1

                recall = (
                    relevant_retrieved
                    / len(expected_ids)
                )

                recall_sums[k] += recall

    print(
        "\nLoCoMo Adaptive Retrieval Evaluation\n"
    )

    print(
        f"Questions evaluated: {total_questions}"
    )

    print(
        f"Questions using recency: "
        f"{recency_used_count}"
    )

    print(
        f"Recency trigger rate: "
        f"{recency_used_count / total_questions:.3f}"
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

    print("\nResults by category:\n")

    for category, stats in sorted(
        category_stats.items(),
        key=lambda item: str(item[0])
    ):

        count = stats["count"]

        print(
            f"Category {category} "
            f"({count} questions)"
        )

        for k in TOP_K_VALUES:

            rate = (
                stats[f"hit_at_{k}"]
                / count
            )

            print(
                f"  Hit@{k}: {rate:.3f}"
            )


if __name__ == "__main__":
    evaluate_locomo_adaptive()