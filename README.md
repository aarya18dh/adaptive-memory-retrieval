# Adaptive Memory Retrieval for AI Agents

A database-backed conversational memory retrieval system that investigates whether semantic search can be improved by selectively incorporating **recency** and **temporal relevance**.

The project uses **PostgreSQL + pgvector** to store and retrieve conversational memories represented as vector embeddings. It evaluates multiple retrieval strategies on the **LoCoMo long-term conversational memory benchmark** and includes an interactive **Streamlit** application for inspecting retrieval behavior.

---

## Project Motivation

AI agents can store large amounts of information from previous interactions, but storing information is only useful if the correct memory can be retrieved later.

A common approach is to retrieve memories using semantic similarity. However, the most semantically similar memory is not always the most appropriate one.

For example:

```text
Earlier memory: "I live in Boston."

Later memory:   "I moved to Seattle."
```

For the question:

```text
Where do I live now?
```

both memories are semantically relevant, but the newer memory better represents the current state.

At the same time, a question such as:

```text
Where did I live before Seattle?
```

requires the older memory.

This project investigates whether retrieval can be improved by adapting the scoring strategy according to the type of query.

### Research Question

> Can query-aware retrieval that combines semantic similarity with recency and temporal information improve the retrieval of correct conversational memories compared with semantic similarity alone?

---

## Retrieval Methods

Four retrieval strategies were implemented and evaluated.

### 1. Semantic Retrieval

Semantic similarity is used as the baseline.

Each query and memory is represented using a 384-dimensional embedding generated with:

```text
sentence-transformers/all-MiniLM-L6-v2
```

pgvector cosine distance is used to retrieve the most similar memories.

The semantic similarity score is:

\[
S_i = 1 - d_i
\]

where \(d_i\) is the cosine distance between the query and memory embeddings.

---

### 2. Global Recency Retrieval

The top semantic candidates are reranked by combining semantic similarity with memory recency.

The recency score is calculated using exponential decay:

\[
R_i = e^{-\lambda A_i}
\]

where:

- \(A_i\) = age of the memory in days
- \(\lambda = 0.01\)

The final score is:

\[
F_i = 0.8S_i + 0.2R_i
\]

This method applies recency weighting to every query.

---

### 3. Adaptive Recency

Adaptive recency only applies recency weighting when the query contains current-state cues such as:

```text
now
currently
latest
most recent
still
anymore
```

For current-state queries:

\[
F_i = 0.8S_i + 0.2R_i
\]

For all other queries:

\[
F_i = S_i
\]

---

### 4. Combined Adaptive Retrieval

The combined method determines whether a query should use:

- semantic retrieval
- temporal-aware retrieval
- recency-aware retrieval

For current-state queries:

\[
F_i = 0.8S_i + 0.2R_i
\]

For temporal queries:

\[
F_i = 0.9S_i + 0.1T_i
\]

where \(T_i\) represents the temporal relevance of the memory.

For general queries:

\[
F_i = S_i
\]

The query classification is currently rule-based.

---

## Dataset

### LoCoMo

The primary benchmark is **LoCoMo**, a dataset designed for evaluating long-term conversational memory.

The version used in this project contains:

- **10 conversations**
- **5,882 dialogue turns**
- **1,982 evaluation questions**

LoCoMo questions include:

- Multi-hop
- Temporal
- Open-domain
- Single-hop
- Adversarial

The dataset provides supporting dialogue IDs for evaluation, allowing retrieved memories to be compared directly with ground-truth evidence.

### Synthetic Dataset

A small controlled dataset is also included to test cases involving:

- changing information
- temporal validity
- superseded memories
- updated preferences
- outdated information

The synthetic experiments are intended as a proof-of-concept rather than the main benchmark.

---

## Database Design

The system uses two primary PostgreSQL tables.

### `memories`

Stores conversational memories and their metadata.

Important fields include:

```text
memory_id
content
memory_type
created_at
valid_from
valid_until
importance
confidence
embedding
conversation_id
session_id
dialogue_id
speaker
source
```

The embedding column is:

```sql
VECTOR(384)
```

### `memory_relations`

Stores relationships between memories.

```text
relation_id
source_memory_id
target_memory_id
relation_type
```

This allows relationships such as:

```text
old memory
    ↓
superseded_by
    ↓
new memory
```

The database schema is available in:

```text
database/schema.sql
```

---

## Project Structure

```text
adaptive-memory-retrieval/
│
├── app.py
│
├── data/
│   ├── evaluation_queries.json
│   ├── locomo10.json
│   └── sample_memories.json
│
├── database/
│   └── schema.sql
│
├── evaluation/
│   ├── benchmark_latency.py
│   ├── evaluate.py
│   ├── evaluate_locomo.py
│   ├── evaluate_locomo_adaptive.py
│   ├── evaluate_locomo_combined.py
│   ├── evaluate_locomo_recency.py
│   ├── evaluate_locomo_temporal.py
│   ├── evaluation_results.csv
│   ├── latency_benchmark_results.csv
│   └── locomo_results.csv
│
├── src/
│   ├── inspect_locomo.py
│   ├── load_locomo.py
│   ├── load_memories.py
│   ├── retrieval.py
│   ├── test_locomo_adaptive.py
│   ├── test_locomo_combined_adaptive.py
│   ├── test_locomo_recency.py
│   ├── test_locomo_retrieval.py
│   └── test_locomo_temporal.py
│
├── visualization/
│   └── results_analysis.ipynb
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Technologies Used

- Python 3.12
- PostgreSQL
- pgvector
- Sentence Transformers
- `all-MiniLM-L6-v2`
- psycopg
- pandas
- matplotlib
- Streamlit
- Jupyter Notebook

---

## Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd adaptive-memory-retrieval
```

### 2. Create a Python environment

Using Conda:

```bash
conda create -n adaptive-memory python=3.12
conda activate adaptive-memory
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create the PostgreSQL database

Create a database such as:

```text
ai_agent_memory
```

Then run:

```text
database/schema.sql
```

The schema enables pgvector and creates the required tables.

### 5. Configure environment variables

Create a `.env` file in the project root.

Example:

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=ai_agent_memory
DB_USER=your_postgres_user
DB_PASSWORD=your_postgres_password
```

Do not commit this file.

The repository's `.gitignore` excludes `.env`.

---

## Loading Data

### Load the synthetic dataset

```bash
python src/load_memories.py
```

### Load LoCoMo

```bash
python src/load_locomo.py
```

The loader stores each LoCoMo dialogue turn as an individual memory with its associated metadata and embedding.

---

## Running Retrieval Tests

Semantic retrieval:

```bash
python src/test_locomo_retrieval.py
```

Global recency:

```bash
python src/test_locomo_recency.py
```

Adaptive recency:

```bash
python src/test_locomo_adaptive.py
```

Temporal retrieval:

```bash
python src/test_locomo_temporal.py
```

Combined adaptive retrieval:

```bash
python src/test_locomo_combined_adaptive.py
```

---

## Evaluation

Run the main LoCoMo evaluations using the scripts in:

```text
evaluation/
```

For example:

```bash
python evaluation/evaluate_locomo.py
```

```bash
python evaluation/evaluate_locomo_recency.py
```

```bash
python evaluation/evaluate_locomo_adaptive.py
```

```bash
python evaluation/evaluate_locomo_temporal.py
```

```bash
python evaluation/evaluate_locomo_combined.py
```

---

## Evaluation Metrics

### Hit@K

Hit@K measures whether at least one ground-truth evidence memory appears in the Top-\(K\) retrieved results.

\[
Hit@K_i =
\begin{cases}
1 & G_i \cap R_i^K \neq \emptyset \\
0 & \text{otherwise}
\end{cases}
\]

### Recall@K

Recall@K measures how much of the annotated evidence was retrieved.

\[
Recall@K_i =
\frac{|G_i \cap R_i^K|}
{|G_i|}
\]

Results are reported at:

```text
K = 1, 3, 5, 10
```

---

## Results

### Overall LoCoMo Performance

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| Semantic | 0.100 | 0.200 | 0.259 | 0.346 | 0.314 |
| Global Recency | 0.070 | 0.160 | 0.205 | 0.283 | 0.258 |
| Adaptive Recency | 0.098 | 0.197 | 0.256 | 0.344 | 0.313 |
| **Combined Adaptive** | **0.104** | **0.206** | **0.264** | **0.353** | **0.322** |

The combined adaptive method achieved the best overall performance, although the improvement over semantic retrieval was modest.

### Temporal Questions

The largest improvement occurred for temporal questions:

```text
Semantic Hit@10:        0.330
Temporal-aware Hit@10:  0.368
```

Absolute improvement:

```text
+0.038
```

Relative improvement:

```text
≈ 11.5%
```

### Recency Finding

Applying recency globally reduced retrieval quality:

```text
Semantic Hit@10: 0.346
Recency Hit@10:  0.283
```

This indicates that newer memories are not always more relevant, particularly for questions about historical events.

---

## Latency Benchmark

Latency was measured using:

- 50 LoCoMo queries
- 5 repetitions per query
- 250 measurements per method
- Top-K = 10

| Method | Mean Latency | Median Latency | Std. Dev. |
|---|---:|---:|---:|
| Semantic | 126.18 ms | 117.71 ms | 28.89 ms |
| Recency | 132.28 ms | 120.16 ms | 35.82 ms |
| Adaptive Recency | 129.48 ms | 119.37 ms | 32.23 ms |
| Combined Adaptive | 131.14 ms | 125.16 ms | 25.55 ms |

Combined adaptive retrieval introduced approximately:

```text
4.96 ms
```

of additional mean latency compared with semantic retrieval, or approximately:

```text
3.9%
```

---

## Streamlit Demo

Run the interactive application with:

```bash
python -m streamlit run app.py
```

The interface supports:

- selecting a LoCoMo conversation
- selecting a retrieval method
- choosing Top-K
- using LoCoMo evaluation questions
- entering custom queries
- viewing retrieved memories
- viewing semantic, recency, temporal, and final scores
- checking whether ground-truth evidence was retrieved
- comparing evidence rank across retrieval methods
- viewing aggregate evaluation results

---

## Main Findings

The experiments produced three main findings:

1. **Semantic similarity is a strong baseline.**

2. **Recency should not be applied globally.**  
   Historical questions often require older memories, so blindly favoring newer information can reduce retrieval quality.

3. **Query-aware retrieval is more promising.**  
   Temporal information improved retrieval for temporal questions, while selectively applying additional signals avoided much of the degradation caused by global recency.

The results suggest that memory retrieval should depend on the information requirement of the query rather than using a single ranking strategy for every question.

---

## Limitations

The current system has several limitations:

- Query classification is based on manually defined rules.
- Retrieval weights are manually selected.
- LoCoMo memories are stored at the dialogue-turn level rather than as atomic facts.
- Memory relations are only used in a limited way.
- The system evaluates retrieval rather than final answer generation.
- Unsupported or adversarial questions are not handled through explicit abstention.
- The synthetic evaluation dataset is intentionally small.

---

## Future Work

Planned extensions include:

- replacing rule-based query classification with a learned or LLM-based classifier
- learning retrieval weights from data
- extracting structured atomic memories from conversations
- expanding support for `superseded_by`, `contradicts`, and `supports` relations
- adding explicit abstention for unsupported queries
- introducing learned reranking
- evaluating on additional long-term memory benchmarks
- building a larger controlled evolving-memory evaluation dataset

---

## Key Takeaway

> More retrieval signals do not automatically produce better retrieval.

The experiments show that recency can reduce performance when applied indiscriminately, while temporal information can improve retrieval when applied to the right type of query.

The key design principle is therefore:

> **Use the retrieval signal that matches the information need of the query.**

---

## References

- Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents*, ACL 2024.
- Reimers and Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, EMNLP-IJCNLP 2019.
- pgvector — vector similarity search for PostgreSQL.
- Sentence Transformers — `all-MiniLM-L6-v2`.
- PostgreSQL documentation.
- Streamlit documentation.
