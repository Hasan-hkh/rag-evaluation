# Final RAG Evaluation Report

- **Generated (UTC):** `2026-12-11T15:40:13.708251+00:00`
- **Execution Time:** `0.09s`

## 1. Model & Hardware Configuration
- **Primary LLM:** `qwen2.5:3b`
- **Judge Model:** `qwen2.5:3b`
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (batch_size=8)
- **Context Window:** `4096` | **Max Output Tokens:** `256` | **Temperature:** `0.1` | **Concurrency:** `1`

## 2. Overall Retrieval Performance
| K | Precision@K | Recall@K | MRR | Questions w/ Ground Truth |
|---|---|---|---|---|
| 1 | 1.0000 | 0.8824 | 1.0000 | 17/22 |
| 3 | 0.4118 | 1.0000 | 1.0000 | 17/22 |
| 5 | 0.2471 | 1.0000 | 1.0000 | 17/22 |

## 3. Overall Generation Performance (Automated Estimates)
- **Average Faithfulness:** `0.5673`
- **Average Context Relevance:** `0.5997`
- **Average Answer Correctness:** `0.5780`
- **Hallucination Rate:** `36.36%`
- **LLM Judge Evaluations:** `22` | **Heuristic Fallbacks:** `0`

## 4. Scenario-by-Scenario Breakdown
| Scenario | Count | Passed | Failed | Pass Rate | Faithfulness | Context Rel. | Correctness | Hallucination Rate |
|---|---|---|---|---|---|---|---|---|
| `answer_exists` | 8 | 7 | 1 | 87.5% | 0.846 | 0.816 | 0.815 | 12.5% |
| `partial_answer` | 5 | 0 | 5 | 0.0% | 0.423 | 0.684 | 0.300 | 60.0% |
| `no_answer` | 5 | 1 | 4 | 20.0% | 0.000 | 0.000 | 0.400 | 60.0% |
| `conflicting_info` | 4 | 2 | 2 | 50.0% | 0.900 | 0.812 | 0.675 | 25.0% |

## 5. Failure Attribution Statistics
- **Total Evaluated:** `22`
- **Passed (`no_failure`):** `10` (`45.5%`)
- **Failed:** `12`
- **By Primary Attribution:** `{'NONE': 10, 'GENERATION': 12}`
- **By Failure Category:** `{'no_failure': 10, 'hallucination': 9, 'insufficient_knowledge_base_info': 2, 'generation_reasoning_failure': 1}`

## 6. Known Limitations
- Dense-only FAISS retrieval (`all-MiniLM-L6-v2`) without BM25 hybrid search or cross-encoder reranking.
- Small local CPU model (`qwen2.5:3b`) may hallucinate or miss abstention on partial/out-of-KB queries.
- Automated LLM-as-a-Judge scores are estimates (`human_verified: false`), not human-verified ground truth.
