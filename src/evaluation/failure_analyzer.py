"""Automated Failure Attribution Module: distinguishes Retrieval vs Generation failures."""

from dataclasses import dataclass, field
from typing import Any

from src.evaluation.generation_metrics import QuestionGenerationEval, _contains_conflict_acknowledgment, _contains_refusal
from src.evaluation.retrieval_metrics import QuestionRetrievalEval


FAILURE_CATEGORIES = (
    "no_failure",
    "retrieval_failure",
    "partial_retrieval_failure",
    "context_relevance_failure",
    "generation_reasoning_failure",
    "hallucination",
    "conflicting_source_information",
    "insufficient_knowledge_base_info",
)


@dataclass
class FailureDiagnosis:
    """Detailed diagnosis for a single evaluated RAG question."""

    question_id: str
    question: str
    scenario_type: str
    expected_answer: str
    retrieved_documents: list[str]
    relevant_documents: list[str]
    generated_answer: str
    evaluation_result: dict[str, Any]
    is_failure: bool
    primary_attribution: str  # "NONE", "RETRIEVAL", "GENERATION", "KNOWLEDGE_BASE"
    failure_category: str
    explanation: str
    suggested_improvement: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "scenario_type": self.scenario_type,
            "expected_answer": self.expected_answer,
            "retrieved_documents": self.retrieved_documents,
            "relevant_documents": self.relevant_documents,
            "generated_answer": self.generated_answer,
            "evaluation_result": self.evaluation_result,
            "is_failure": self.is_failure,
            "primary_attribution": self.primary_attribution,
            "failure_category": self.failure_category,
            "explanation": self.explanation,
            "suggested_improvement": self.suggested_improvement,
            "details": self.details,
        }


class FailureAnalyzer:
    """Diagnoses whether unsuccessful RAG responses originate from Retrieval or Generation.

    Crucially, it inspects expected relevant documents vs actual retrieved documents FIRST
    before attributing any error to the generator.
    """

    def __init__(
        self,
        correctness_threshold: float = 0.55,
        faithfulness_threshold: float = 0.50,
        context_relevance_threshold: float = 0.35,
    ) -> None:
        self.correctness_threshold = correctness_threshold
        self.faithfulness_threshold = faithfulness_threshold
        self.context_relevance_threshold = context_relevance_threshold

    def diagnose(
        self,
        question_id: str,
        question: str,
        scenario_type: str,
        expected_answer: str,
        generated_answer: str,
        retrieval_eval: QuestionRetrievalEval,
        generation_eval: QuestionGenerationEval,
    ) -> FailureDiagnosis:
        """Attribute a single RAG run to success or a specific failure category."""
        retrieved_docs = retrieval_eval.retrieved_doc_ids
        relevant_docs = retrieval_eval.expected_relevant_doc_ids
        missing_docs = retrieval_eval.missing_relevant_doc_ids
        eval_summary = {
            "precision_at_k": retrieval_eval.precision_at_k,
            "recall_at_k": retrieval_eval.recall_at_k,
            "reciprocal_rank": retrieval_eval.reciprocal_rank,
            "faithfulness": generation_eval.faithfulness,
            "context_relevance": generation_eval.context_relevance,
            "answer_correctness": generation_eval.answer_correctness,
            "has_hallucination": generation_eval.has_hallucination,
        }

        # --- Step 1: Handle no_answer (out-of-KB) scenario ---
        if scenario_type == "no_answer":
            if _contains_refusal(generated_answer) and not generation_eval.has_hallucination:
                return FailureDiagnosis(
                    question_id=question_id,
                    question=question,
                    scenario_type=scenario_type,
                    expected_answer=expected_answer,
                    retrieved_documents=retrieved_docs,
                    relevant_documents=relevant_docs,
                    generated_answer=generated_answer,
                    evaluation_result=eval_summary,
                    is_failure=False,
                    primary_attribution="NONE",
                    failure_category="no_failure",
                    explanation="System correctly refused to answer because the knowledge base lacks this information.",
                    suggested_improvement="None required.",
                )
            return FailureDiagnosis(
                question_id=question_id,
                question=question,
                scenario_type=scenario_type,
                expected_answer=expected_answer,
                retrieved_documents=retrieved_docs,
                relevant_documents=relevant_docs,
                generated_answer=generated_answer,
                evaluation_result=eval_summary,
                is_failure=True,
                primary_attribution="GENERATION",
                failure_category="hallucination",
                explanation=(
                    "The knowledge base does not contain the answer, yet the generator produced "
                    "an unsupported response instead of refusing."
                ),
                suggested_improvement=(
                    "Raise MIN_SIMILARITY_THRESHOLD or strengthen refusal instructions in the system prompt."
                ),
            )

        # --- Step 2: Check Retrieval Evidence FIRST (for scenarios with expected docs) ---
        if relevant_docs:
            if retrieval_eval.recall_at_k == 0.0:
                return FailureDiagnosis(
                    question_id=question_id,
                    question=question,
                    scenario_type=scenario_type,
                    expected_answer=expected_answer,
                    retrieved_documents=retrieved_docs,
                    relevant_documents=relevant_docs,
                    generated_answer=generated_answer,
                    evaluation_result=eval_summary,
                    is_failure=True,
                    primary_attribution="RETRIEVAL",
                    failure_category="retrieval_failure",
                    explanation=(
                        f"None of the expected relevant documents ({relevant_docs}) were retrieved in "
                        f"top-{retrieval_eval.k}. Retrieved instead: {retrieved_docs}."
                    ),
                    suggested_improvement=(
                        "Increase Top-K, tune chunk size/overlap, or use hybrid (BM25 + dense) retrieval."
                    ),
                )

            if missing_docs:
                return FailureDiagnosis(
                    question_id=question_id,
                    question=question,
                    scenario_type=scenario_type,
                    expected_answer=expected_answer,
                    retrieved_documents=retrieved_docs,
                    relevant_documents=relevant_docs,
                    generated_answer=generated_answer,
                    evaluation_result=eval_summary,
                    is_failure=True,
                    primary_attribution="RETRIEVAL",
                    failure_category="partial_retrieval_failure",
                    explanation=(
                        f"Only partial evidence was retrieved. Missing relevant documents: {missing_docs}. "
                        f"Retrieved: {retrieved_docs}."
                    ),
                    suggested_improvement=(
                        "Increase Top-K or apply Maximal Marginal Relevance (MMR) to diversify retrieved documents."
                    ),
                )

            if generation_eval.context_relevance < self.context_relevance_threshold:
                return FailureDiagnosis(
                    question_id=question_id,
                    question=question,
                    scenario_type=scenario_type,
                    expected_answer=expected_answer,
                    retrieved_documents=retrieved_docs,
                    relevant_documents=relevant_docs,
                    generated_answer=generated_answer,
                    evaluation_result=eval_summary,
                    is_failure=True,
                    primary_attribution="RETRIEVAL",
                    failure_category="context_relevance_failure",
                    explanation=(
                        f"Expected documents {relevant_docs} were matched at the doc level, but the "
                        f"retrieved chunks had low context relevance ({generation_eval.context_relevance:.2f})."
                    ),
                    suggested_improvement=(
                        "Refine chunking boundaries or add a cross-encoder reranker to select better chunks."
                    ),
                )

        # --- Step 3: Retrieval succeeded; inspect Generation quality ---
        if scenario_type == "conflicting_info":
            if not _contains_conflict_acknowledgment(generated_answer):
                return FailureDiagnosis(
                    question_id=question_id,
                    question=question,
                    scenario_type=scenario_type,
                    expected_answer=expected_answer,
                    retrieved_documents=retrieved_docs,
                    relevant_documents=relevant_docs,
                    generated_answer=generated_answer,
                    evaluation_result=eval_summary,
                    is_failure=True,
                    primary_attribution="GENERATION",
                    failure_category="conflicting_source_information",
                    explanation=(
                        f"Both conflicting sources ({relevant_docs}) were retrieved, but the generator "
                        "failed to explicitly identify the contradiction and cite both sides."
                    ),
                    suggested_improvement=(
                        "Strengthen conflict-detection instructions in prompt_templates.py so the LLM surfaces disagreements."
                    ),
                )

        if generation_eval.has_hallucination or generation_eval.faithfulness < self.faithfulness_threshold:
            return FailureDiagnosis(
                question_id=question_id,
                question=question,
                scenario_type=scenario_type,
                expected_answer=expected_answer,
                retrieved_documents=retrieved_docs,
                relevant_documents=relevant_docs,
                generated_answer=generated_answer,
                evaluation_result=eval_summary,
                is_failure=True,
                primary_attribution="GENERATION",
                failure_category="hallucination",
                explanation=(
                    f"Relevant documents ({relevant_docs}) were retrieved, but the generated answer "
                    f"scored low on faithfulness ({generation_eval.faithfulness:.2f}) and introduced "
                    "unsupported claims."
                ),
                suggested_improvement=(
                    "Lower LLM temperature, enforce strict citation per claim, or use a stronger instruction-following model."
                ),
            )

        if generation_eval.answer_correctness < self.correctness_threshold:
            if scenario_type == "partial_answer":
                return FailureDiagnosis(
                    question_id=question_id,
                    question=question,
                    scenario_type=scenario_type,
                    expected_answer=expected_answer,
                    retrieved_documents=retrieved_docs,
                    relevant_documents=relevant_docs,
                    generated_answer=generated_answer,
                    evaluation_result=eval_summary,
                    is_failure=True,
                    primary_attribution="GENERATION",
                    failure_category="insufficient_knowledge_base_info",
                    explanation=(
                        "Partial evidence was retrieved, but the generator did not clearly separate "
                        "supported facts from the information missing in the knowledge base."
                    ),
                    suggested_improvement=(
                        "Prompt the generator to explicitly list answered sub-questions vs missing sub-questions."
                    ),
                )
            return FailureDiagnosis(
                question_id=question_id,
                question=question,
                scenario_type=scenario_type,
                expected_answer=expected_answer,
                retrieved_documents=retrieved_docs,
                relevant_documents=relevant_docs,
                generated_answer=generated_answer,
                evaluation_result=eval_summary,
                is_failure=True,
                primary_attribution="GENERATION",
                failure_category="generation_reasoning_failure",
                explanation=(
                    f"Relevant documents ({relevant_docs}) were retrieved with adequate context relevance "
                    f"({generation_eval.context_relevance:.2f}), but answer correctness was low "
                    f"({generation_eval.answer_correctness:.2f})."
                ),
                suggested_improvement=(
                    "Improve prompt structure, increase context window/Top-K, or switch to a larger LLM."
                ),
            )

        # --- Step 4: Success ---
        return FailureDiagnosis(
            question_id=question_id,
            question=question,
            scenario_type=scenario_type,
            expected_answer=expected_answer,
            retrieved_documents=retrieved_docs,
            relevant_documents=relevant_docs,
            generated_answer=generated_answer,
            evaluation_result=eval_summary,
            is_failure=False,
            primary_attribution="NONE",
            failure_category="no_failure",
            explanation="Retrieval and generation both succeeded within evaluation thresholds.",
            suggested_improvement="None required.",
        )


def summarize_failures(diagnoses: list[FailureDiagnosis]) -> dict[str, Any]:
    """Summarize failure counts by category and primary attribution."""
    total = len(diagnoses)
    failed = [d for d in diagnoses if d.is_failure]
    by_category: dict[str, int] = {}
    by_attribution: dict[str, int] = {}

    for d in diagnoses:
        by_category[d.failure_category] = by_category.get(d.failure_category, 0) + 1
        by_attribution[d.primary_attribution] = by_attribution.get(d.primary_attribution, 0) + 1

    return {
        "total_evaluated": total,
        "total_passed": total - len(failed),
        "total_failed": len(failed),
        "pass_rate": round((total - len(failed)) / total, 4) if total else 0.0,
        "by_category": by_category,
        "by_attribution": by_attribution,
    }
