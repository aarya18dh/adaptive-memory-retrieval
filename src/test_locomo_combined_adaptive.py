from src.retrieval import retrieve_locomo_combined_adaptive


query = "When did Caroline go to the LGBTQ support group?"
conversation_id = "conv-26"


results = retrieve_locomo_combined_adaptive(
    query,
    conversation_id,
    top_k=5
)


print("\nCombined Adaptive Retrieval Results:\n")


for rank, result in enumerate(results, start=1):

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
        mode
    ) = result

    print(f"Rank: {rank}")
    print(f"Dialogue ID: {dialogue_id}")
    print(f"Content: {content}")
    print(f"Similarity: {similarity:.4f}")
    print(f"Recency: {recency:.4f}")
    print(f"Temporal Score: {temporal_score:.4f}")
    print(f"Final Score: {final_score:.4f}")
    print(f"Mode: {mode}")
    print("-" * 60)