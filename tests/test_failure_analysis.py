"""Unit tests for the Failure Attribution module (Retrieval vs Generation)."""

from src.evaluation.failure_analyzer import FailureAnalyzer, summarize_failures
from src.evaluation.generation_metrics import QuestionGenerationEval
from src.evaluation.retrieval_metrics import QuestionRetrievalEval


def _ret_eval(
    retrieved: list[str],
    expected: list[str],
    recall: float,
    k: int = 3,
) -> QuestionRetrievalEval:
    missing = [d for d in expected if d not in retrieved]
    return QuestionRetrievalEval(
        question_id="Q_TEST",
        question="Test?",
        scenario_type="answer_exists",
        k=k,
        precision_at_k=1.0 / k if recall > 0 else 0.0,
        recall_at_k=recall,
        reciprocal_rank=1.0 if recall > 0 else 0.0,
        has_relevant_ground_truth=len(expected) > 0,
        retrieved_doc_ids=retrieved,
        expected_relevant_doc_ids=expected,
        relevant_retrieved_doc_ids=[d for d in retrieved if d in expected],
        missing_relevant_doc_ids=missing,
    )


def _gen_eval(
    faithfulness: float = 0.9,
    context_relevance: float = 0.8,
    correctness: float = 0.85,
    has_hallucination: bool = False,
) -> QuestionGenerationEval:
    return QuestionGenerationEval(
        question_id="Q_TEST",
        question="Test?",
        scenario_type="answer_exists",
        faithfulness=faithfulness,
        context_relevance=context_relevance,
        answer_correctness=correctness,
        has_hallucination=has_hallucination,
        hallucination_score=1.0 if has_hallucination else 0.0,
        evaluation_method="heuristic_fallback",
    )


def test_retrieval_failure_is_attributed_to_retrieval_not_generation():
    analyzer = FailureAnalyzer()
    diag = analyzer.diagnose(
        question_id="Q01",
        question="How many spaces in PEP 8?",
        scenario_type="answer_exists",
        expected_answer="4 spaces",
        generated_answer="I do not know.",
        retrieval_eval=_ret_eval(["numpy_quickstart"], ["pep8_style_guide"], recall=0.0),
        generation_eval=_gen_eval(faithfulness=0.9, context_relevance=0.2, correctness=0.0),
    )
    assert diag.is_failure is True
    assert diag.primary_attribution == "RETRIEVAL"
    assert diag.failure_category == "retrieval_failure"


def test_partial_retrieval_failure():
    analyzer = FailureAnalyzer()
    diag = analyzer.diagnose(
        question_id="Q19",
        question="What is the chunk size?",
        scenario_type="conflicting_info",
        expected_answer="Conflict between 256 and 1024",
        generated_answer="256 tokens.",
        retrieval_eval=_ret_eval(
            ["synthetic_conflict_chunking_a"],
            ["synthetic_conflict_chunking_a", "synthetic_conflict_chunking_b"],
            recall=0.5,
        ),
        generation_eval=_gen_eval(faithfulness=0.9, context_relevance=0.8, correctness=0.5),
    )
    assert diag.primary_attribution == "RETRIEVAL"
    assert diag.failure_category == "partial_retrieval_failure"


def test_conflicting_info_generation_failure():
    analyzer = FailureAnalyzer()
    diag = analyzer.diagnose(
        question_id="Q19",
        question="What is the chunk size?",
        scenario_type="conflicting_info",
        expected_answer="Conflict between 256 and 1024",
        generated_answer="The mandatory chunk size is 256 tokens.",
        retrieval_eval=_ret_eval(
            ["synthetic_conflict_chunking_a", "synthetic_conflict_chunking_b"],
            ["synthetic_conflict_chunking_a", "synthetic_conflict_chunking_b"],
            recall=1.0,
        ),
        generation_eval=_gen_eval(faithfulness=0.9, context_relevance=0.8, correctness=0.5),
    )
    assert diag.primary_attribution == "GENERATION"
    assert diag.failure_category == "conflicting_source_information"


def test_hallucination_and_reasoning_failures():
    analyzer = FailureAnalyzer()
    diag_hall = analyzer.diagnose(
        question_id="Q05",
        question="What are pandas structures?",
        scenario_type="answer_exists",
        expected_answer="Series and DataFrame",
        generated_answer="Tensor and Matrix.",
        retrieval_eval=_ret_eval(["pandas_10min"], ["pandas_10min"], recall=1.0),
        generation_eval=_gen_eval(faithfulness=0.2, context_relevance=0.8, correctness=0.1, has_hallucination=True),
    )
    assert diag_hall.primary_attribution == "GENERATION"
    assert diag_hall.failure_category == "hallucination"

    diag_reason = analyzer.diagnose(
        question_id="Q05",
        question="What are pandas structures?",
        scenario_type="answer_exists",
        expected_answer="Series and DataFrame",
        generated_answer="pandas is a Python library.",
        retrieval_eval=_ret_eval(["pandas_10min"], ["pandas_10min"], recall=1.0),
        generation_eval=_gen_eval(faithfulness=0.9, context_relevance=0.8, correctness=0.2, has_hallucination=False),
    )
    assert diag_reason.primary_attribution == "GENERATION"
    assert diag_reason.failure_category == "generation_reasoning_failure"


def test_no_answer_success_and_summary():
    analyzer = FailureAnalyzer()
    diag_ok = analyzer.diagnose(
        question_id="Q14",
        question="How does Kubernetes HPA work?",
        scenario_type="no_answer",
        expected_answer="Not in documents",
        generated_answer="The available documents do not contain sufficient information to answer this question.",
        retrieval_eval=_ret_eval([], [], recall=0.0),
        generation_eval=_gen_eval(faithfulness=1.0, context_relevance=0.0, correctness=1.0, has_hallucination=False),
    )
    assert diag_ok.is_failure is False
    assert diag_ok.failure_category == "no_failure"

    summary = summarize_failures([diag_ok])
    assert summary["total_evaluated"] == 1
    assert summary["total_passed"] == 1
    assert summary["pass_rate"] == 1.0
