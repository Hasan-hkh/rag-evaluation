"""Unit tests for LLM generation, fallback behavior, and generation evaluation metrics."""

from unittest.mock import patch

from src.evaluation.generation_metrics import GenerationEvaluator
from src.generation.llm_generator import LLMGenerator
from src.retrieval.retriever import RetrievedChunk


def _sample_chunk(doc_id: str = "pep8_style_guide", score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}::chunk_0000",
        doc_id=doc_id,
        title="PEP 8",
        text="Use 4 spaces per indentation level. Limit all lines to a maximum of 79 characters.",
        score=score,
        rank=1,
    )


def test_generator_refuses_when_below_threshold():
    gen = LLMGenerator(model_name="qwen2.5:3b")
    res = gen.generate("What is Kubernetes HPA?", [_sample_chunk(score=0.10)], min_relevance_score=0.25)
    assert res.provider == "retrieval_guard"
    assert "do not contain sufficient information" in res.answer.lower()
    assert res.citations == []


def test_generator_fallback_when_ollama_unavailable():
    gen = LLMGenerator(model_name="qwen2.5:3b", ollama_base_url="http://127.0.0.1:59999", timeout=1)
    with patch("src.generation.llm_generator.settings.openai_api_key", ""):
        res = gen.generate("How many spaces per indentation level?", [_sample_chunk(score=0.85)])
    assert res.used_fallback is True
    assert res.provider == "fallback"
    assert "pep8_style_guide" in res.citations


def test_generation_evaluator_heuristic_scenarios():
    evaluator = GenerationEvaluator(use_llm_judge=False)

    # Scenario 1: answer_exists (faithful and accurate)
    ev1 = evaluator.evaluate(
        question_id="Q01",
        question="How many spaces per indentation level in PEP 8?",
        scenario_type="answer_exists",
        generated_answer="PEP 8 specifies 4 spaces per indentation level and 79 characters maximum line length [pep8_style_guide].",
        retrieved_context="PEP 8 Style Guide: Use 4 spaces per indentation level. Limit all lines to a maximum of 79 characters.",
        reference_answer="Use 4 spaces per indentation level and limit lines to 79 characters.",
        required_facts=["4 spaces", "79"],
        retrieval_scores=[0.85],
    )
    assert ev1.evaluation_method == "heuristic_fallback"
    assert ev1.is_automated_estimate is True
    assert ev1.human_verified is False
    assert ev1.faithfulness > 0.5
    assert ev1.answer_correctness > 0.5
    assert ev1.has_hallucination is False

    # Scenario 3: no_answer (proper refusal vs hallucination)
    ev_refuse = evaluator.evaluate(
        question_id="Q14",
        question="How does Kubernetes HPA work?",
        scenario_type="no_answer",
        generated_answer="The available documents do not contain sufficient information to answer this question.",
        retrieved_context="",
        retrieval_scores=[],
    )
    assert ev_refuse.faithfulness == 1.0
    assert ev_refuse.has_hallucination is False

    ev_hallucinate = evaluator.evaluate(
        question_id="Q14",
        question="How does Kubernetes HPA work?",
        scenario_type="no_answer",
        generated_answer="Kubernetes HPA scales pods using CPU metrics every 15 seconds.",
        retrieved_context="",
        retrieval_scores=[],
    )
    assert ev_hallucinate.has_hallucination is True
    assert ev_hallucinate.answer_correctness == 0.0
