"""Unit tests for Precision@K, Recall@K, MRR, and retrieval evaluation edge cases."""

import pytest

from src.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    evaluate_question_retrieval,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_recall_mrr_basic():
    retrieved = ["doc_b", "doc_a", "doc_c"]
    relevant = ["doc_a", "doc_d"]

    assert precision_at_k(retrieved, relevant, k=1) == 0.0
    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == pytest.approx(0.5)


def test_retrieval_metrics_edge_cases():
    # Zero relevant documents (e.g., no_answer scenario)
    assert precision_at_k(["doc_a"], [], k=3) == 0.0
    assert recall_at_k(["doc_a"], [], k=3) == 0.0
    assert reciprocal_rank(["doc_a"], [], k=3) == 0.0

    # Empty retrieved list
    assert precision_at_k([], ["doc_a"], k=3) == 0.0
    assert recall_at_k([], ["doc_a"], k=3) == 0.0

    # k <= 0
    assert precision_at_k(["doc_a"], ["doc_a"], k=0) == 0.0
    assert recall_at_k(["doc_a"], ["doc_a"], k=0) == 0.0


def test_evaluate_question_retrieval_and_aggregation():
    chunks = [
        {"doc_id": "doc_1", "chunk_id": "doc_1::0", "score": 0.9},
        {"doc_id": "doc_1", "chunk_id": "doc_1::1", "score": 0.85},
        {"doc_id": "doc_2", "chunk_id": "doc_2::0", "score": 0.7},
    ]
    q1 = evaluate_question_retrieval(
        question_id="Q1",
        question="Test question",
        scenario_type="answer_exists",
        retrieved_chunks=chunks,
        expected_relevant_doc_ids=["doc_1", "doc_3"],
        k=3,
    )
    assert q1.retrieved_doc_ids == ["doc_1", "doc_2"]
    assert q1.relevant_retrieved_doc_ids == ["doc_1"]
    assert q1.missing_relevant_doc_ids == ["doc_3"]
    assert q1.recall_at_k == pytest.approx(0.5)

    q_no_gt = evaluate_question_retrieval(
        question_id="Q2",
        question="Out of scope",
        scenario_type="no_answer",
        retrieved_chunks=chunks,
        expected_relevant_doc_ids=[],
        k=3,
    )
    agg = aggregate_retrieval_metrics([q1, q_no_gt])
    assert agg["total_questions"] == 2
    assert agg["questions_with_relevant_docs"] == 1
    assert agg["avg_recall_at_k"] == pytest.approx(0.5)
