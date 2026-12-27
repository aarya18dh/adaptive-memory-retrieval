from src.retrieval import retrieve_locomo_adaptive_memories


query = "When did Caroline go to the LGBTQ support group?"
conversation_id = "conv-26"


results = retrieve_locomo_adaptive_memories(
    query,
    conversation_id,
    top_k=5
)


print("\nLoCoMo Adaptive Retrieval Results:\n")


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
        final_score,
        use_recency
    ) = result

    print(f"Rank: {rank}")
    print(f"Dialogue ID: {dialogue_id}")
    print(f"Content: {content}")
    print(f"Similarity: {similarity:.4f}")
    print(f"Recency: {recency:.4f}")
    print(f"Final Score: {final_score:.4f}")
    print(f"Recency Used: {use_recency}")
    print("-" * 60)