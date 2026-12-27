from src.retrieval import retrieve_locomo_memories


query = "When did Caroline go to the LGBTQ support group?"
conversation_id = "conv-26"

results = retrieve_locomo_memories(
    query,
    conversation_id,
    top_k=5
)


print("\nLoCoMo Retrieval Results:\n")

for rank, result in enumerate(results, start=1):
    (
        memory_id,
        dialogue_id,
        content,
        speaker,
        session_id,
        created_at,
        distance
    ) = result

    print(f"Rank: {rank}")
    print(f"Dialogue ID: {dialogue_id}")
    print(f"Speaker: {speaker}")
    print(f"Content: {content}")
    print(f"Distance: {distance:.4f}")
    print("-" * 60)