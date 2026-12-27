import json
import time
import statistics

from src.retrieval import (
    retrieve_locomo_memories,
    retrieve_locomo_recency_memories,
    retrieve_locomo_adaptive_memories,
    retrieve_locomo_combined_adaptive
)


NUM_QUERIES = 50
REPEATS = 5
TOP_K = 10


def load_test_queries():
    with open(
        "data/locomo10.json",
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    queries = []

    for sample in data:
        conversation_id = sample["sample_id"]

        for qa in sample["qa"]:
            evidence = qa.get("evidence", [])

            if not evidence:
                continue

            queries.append(
                (
                    qa["question"],
                    conversation_id
                )
            )

    return queries[:NUM_QUERIES]


def benchmark_method(name, function, queries):
    times = []

    # Warm-up
    for question, conversation_id in queries[:5]:
        function(
            question,
            conversation_id,
            top_k=TOP_K
        )

    for _ in range(REPEATS):

        for question, conversation_id in queries:

            start = time.perf_counter()

            function(
                question,
                conversation_id,
                top_k=TOP_K
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            times.append(elapsed_ms)

    mean_latency = statistics.mean(times)
    median_latency = statistics.median(times)
    std_latency = statistics.stdev(times)

    print(f"\n{name}")
    print(f"Measurements: {len(times)}")
    print(f"Mean: {mean_latency:.2f} ms")
    print(f"Median: {median_latency:.2f} ms")
    print(f"Std Dev: {std_latency:.2f} ms")

    return {
        "method": name,
        "mean_ms": mean_latency,
        "median_ms": median_latency,
        "std_ms": std_latency
    }


def main():
    queries = load_test_queries()

    print(
        f"Benchmarking {len(queries)} queries "
        f"with {REPEATS} repetitions each."
    )

    results = []

    results.append(
        benchmark_method(
            "semantic",
            retrieve_locomo_memories,
            queries
        )
    )

    results.append(
        benchmark_method(
            "recency",
            retrieve_locomo_recency_memories,
            queries
        )
    )

    results.append(
        benchmark_method(
            "adaptive_recency",
            retrieve_locomo_adaptive_memories,
            queries
        )
    )

    results.append(
        benchmark_method(
            "combined_adaptive",
            retrieve_locomo_combined_adaptive,
            queries
        )
    )


if __name__ == "__main__":
    main()