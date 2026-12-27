CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memories (
    memory_id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    memory_type VARCHAR(50),
    created_at TIMESTAMP,
    valid_from TIMESTAMP,
    valid_until TIMESTAMP,
    importance REAL,
    confidence REAL,
    embedding VECTOR(384),
    conversation_id VARCHAR(50),
    session_id VARCHAR(50),
    dialogue_id VARCHAR(50),
    speaker VARCHAR(100),
    source VARCHAR(50) DEFAULT 'synthetic',
    CONSTRAINT unique_locomo_dialogue UNIQUE (conversation_id, dialogue_id)
);

CREATE TABLE IF NOT EXISTS memory_relations (
    relation_id SERIAL PRIMARY KEY,
    source_memory_id INTEGER REFERENCES memories(memory_id),
    target_memory_id INTEGER REFERENCES memories(memory_id),
    relation_type VARCHAR(50)
);