"""Retrieval evaluation metrics: Precision@K, Recall@K, MRR, and ranking breakdown."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class QuestionRetrievalEval:
    """Retrieval evaluation result for a single question at a given K."""

    question_id: str
    question: str
    scenario_type: str
    k: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    has_relevant_ground_truth: bool
    retrieved_doc_ids: list[str] = field(default_factory=list)
    expected_relevant_doc_ids: list[str] = field(default_factory=list)
    relevant_retrieved_doc_ids: list[str] = field(default_factory=list)
    missing_relevant_doc_ids: list[str] = field(default_factory=list)
    retrieval_ranking: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "scenario_type": self.scenario_type,
            "k": self.k,
            "precision_at_k": round(self.precision_at_k, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "reciprocal_rank": round(self.reciprocal_rank, 4),
            "has_relevant_ground_truth": self.has_relevant_ground_truth,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "expected_relevant_doc_ids": self.expected_relevant_doc_ids,
            "relevant_retrieved_doc_ids": self.relevant_retrieved_doc_ids,
            "missing_relevant_doc_ids": self.missing_relevant_doc_ids,
            "retrieval_ranking": self.retrieval_ranking,
        }


def precision_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    """Compute Precision@K = |Retrieved[:k] ∩ Relevant| / k.

    Edge cases:
    - If k <= 0, returns 0.0.
    - If relevant_doc_ids is empty, returns 0.0.
    """
    if k <= 0 or not relevant_doc_ids or not retrieved_doc_ids:
        return 0.0
    top_k = retrieved_doc_ids[:k]
    relevant_set = set(relevant_doc_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / float(k)


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    """Compute Recall@K = |Retrieved[:k] ∩ Relevant| / |Relevant|.

    Edge cases:
    - If k <= 0 or relevant_doc_ids is empty, returns 0.0.
    """
    if k <= 0 or not relevant_doc_ids or not retrieved_doc_ids:
        return 0.0
    top_k = retrieved_doc_ids[:k]
    relevant_set = set(relevant_doc_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / float(len(relevant_set))


def reciprocal_rank(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int | None = None) -> float:
    """Compute Reciprocal Rank = 1 / rank_of_first_relevant_doc (1-indexed).

    Returns 0.0 if no relevant document appears in top-k or if relevant_doc_ids is empty.
    """
    if not relevant_doc_ids or not retrieved_doc_ids:
        return 0.0
    candidates = retrieved_doc_ids[:k] if k is not None and k > 0 else retrieved_doc_ids
    relevant_set = set(relevant_doc_ids)
    for idx, doc_id in enumerate(candidates, start=1):
        if doc_id in relevant_set:
            return 1.0 / float(idx)
    return 0.0


def mean_reciprocal_rank(per_question_rr: list[float]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a list of reciprocal ranks."""
    if not per_question_rr:
        return 0.0
    return sum(per_question_rr) / float(len(per_question_rr))


def evaluate_question_retrieval(
    question_id: str,
    question: str,
    scenario_type: str,
    retrieved_chunks: list[dict[str, Any]],
    expected_relevant_doc_ids: list[str],
    k: int,
) -> QuestionRetrievalEval:
    """Evaluate retrieval for a single question, deduplicating doc_ids by first rank."""
    # Deduplicate doc_ids in rank order while preserving chunk-level ranking info
    unique_docs: list[str] = []
    seen: set[str] = set()
    ranking: list[dict[str, Any]] = []
    relevant_set = set(expected_relevant_doc_ids)

    for idx, chunk in enumerate(retrieved_chunks[:k], start=1):
        doc_id = chunk["doc_id"]
        if doc_id not in seen:
            seen.add(doc_id)
            unique_docs.append(doc_id)
        ranking.append(
            {
                "rank": idx,
                "doc_id": doc_id,
                "chunk_id": chunk.get("chunk_id", ""),
                "score": round(float(chunk.get("score", 0.0)), 4),
                "is_relevant": doc_id in relevant_set,
            }
        )

    p_k = precision_at_k(unique_docs, expected_relevant_doc_ids, k)
    r_k = recall_at_k(unique_docs, expected_relevant_doc_ids, k)
    rr = reciprocal_rank(unique_docs, expected_relevant_doc_ids, k)

    relevant_retrieved = [d for d in unique_docs if d in relevant_set]
    missing_relevant = [d for d in expected_relevant_doc_ids if d not in set(unique_docs)]

    return QuestionRetrievalEval(
        question_id=question_id,
        question=question,
        scenario_type=scenario_type,
        k=k,
        precision_at_k=p_k,
        recall_at_k=r_k,
        reciprocal_rank=rr,
        has_relevant_ground_truth=len(expected_relevant_doc_ids) > 0,
        retrieved_doc_ids=unique_docs,
        expected_relevant_doc_ids=list(expected_relevant_doc_ids),
        relevant_retrieved_doc_ids=relevant_retrieved,
        missing_relevant_doc_ids=missing_relevant,
        retrieval_ranking=ranking,
    )


def aggregate_retrieval_metrics(results: list[QuestionRetrievalEval]) -> dict[str, Any]:
    """Aggregate Precision@K, Recall@K, and MRR across evaluated questions.

    Reports averages over questions that have relevant ground-truth documents
    (so no_answer questions with 0 expected docs don't artificially deflate Recall@K),
    as well as overall counts.
    """
    if not results:
        return {
            "total_questions": 0,
            "questions_with_relevant_docs": 0,
            "avg_precision_at_k": 0.0,
            "avg_recall_at_k": 0.0,
            "mrr": 0.0,
        }

    with_gt = [r for r in results if r.has_relevant_ground_truth]
    target = with_gt if with_gt else results

    avg_p = sum(r.precision_at_k for r in target) / len(target)
    avg_r = sum(r.recall_at_k for r in target) / len(target)
    mrr = mean_reciprocal_rank([r.reciprocal_rank for r in target])

    return {
        "total_questions": len(results),
        "questions_with_relevant_docs": len(with_gt),
        "avg_precision_at_k": round(avg_p, 4),
        "avg_recall_at_k": round(avg_r, 4),
        "mrr": round(mrr, 4),
    }
