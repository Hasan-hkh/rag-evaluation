"""Generation evaluation metrics: Faithfulness, Context Relevance, Answer Correctness, Hallucination Rate."""

from dataclasses import dataclass, field
import json
import re
from typing import Any

import requests
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config.settings import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_REFUSAL_PATTERNS = (
    "do not contain sufficient information",
    "cannot be found",
    "not available in the",
    "no information",
    "not covered in the",
    "not mentioned in the",
    "insufficient information",
    "unavailable in the",
)

_CONFLICT_PATTERNS = (
    "conflict",
    "contradict",
    "inconsistent",
    "disagree",
    "however",
    "whereas",
    "on the other hand",
    "discrepancy",
    "uncertain",
)


@dataclass
class QuestionGenerationEval:
    """Structured generation evaluation result for a single question."""

    question_id: str
    question: str
    scenario_type: str
    faithfulness: float
    context_relevance: float
    answer_correctness: float
    has_hallucination: bool
    hallucination_score: float
    evaluation_method: str  # "llm_judge" or "heuristic_fallback"
    is_automated_estimate: bool = True
    human_verified: bool = False
    rationale: str = ""
    evidence_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "scenario_type": self.scenario_type,
            "faithfulness": round(self.faithfulness, 4),
            "context_relevance": round(self.context_relevance, 4),
            "answer_correctness": round(self.answer_correctness, 4),
            "has_hallucination": self.has_hallucination,
            "hallucination_score": round(self.hallucination_score, 4),
            "evaluation_method": self.evaluation_method,
            "is_automated_estimate": self.is_automated_estimate,
            "human_verified": self.human_verified,
            "rationale": self.rationale,
            "evidence_details": self.evidence_details,
        }


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _tfidf_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([text_a, text_b])
        sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
        return max(0.0, min(1.0, sim))
    except ValueError:
        # Fallback if vocabulary is empty after stopword removal
        tokens_a = _tokenize(text_a)
        tokens_b = _tokenize(text_b)
        if not tokens_a or not tokens_b:
            return 0.0
        return len(tokens_a & tokens_b) / float(len(tokens_a | tokens_b))


def _contains_refusal(answer: str) -> bool:
    lower = answer.lower()
    return any(pat in lower for pat in _REFUSAL_PATTERNS)


def _contains_conflict_acknowledgment(answer: str) -> bool:
    lower = answer.lower()
    return any(pat in lower for pat in _CONFLICT_PATTERNS)


class GenerationEvaluator:
    """Evaluates generation quality using LLM-as-a-Judge with transparent heuristic fallback."""

    def __init__(
        self,
        use_llm_judge: bool = True,
        judge_model: str | None = None,
        ollama_base_url: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self.use_llm_judge = use_llm_judge
        self.judge_model = judge_model or settings.ollama_judge_model
        self.ollama_base_url = (ollama_base_url or settings.ollama_base_url).rstrip("/")
        self.timeout = timeout or settings.ollama_timeout

    def evaluate(
        self,
        question_id: str,
        question: str,
        scenario_type: str,
        generated_answer: str,
        retrieved_context: str,
        reference_answer: str = "",
        required_facts: list[str] | None = None,
        missing_facts: list[str] | None = None,
        retrieval_scores: list[float] | None = None,
    ) -> QuestionGenerationEval:
        """Evaluate a generated answer, using LLM judge if enabled and available."""
        if not generated_answer or not generated_answer.strip():
            return QuestionGenerationEval(
                question_id=question_id,
                question=question,
                scenario_type=scenario_type,
                faithfulness=0.0,
                context_relevance=0.0,
                answer_correctness=0.0,
                has_hallucination=False,
                hallucination_score=0.0,
                evaluation_method="heuristic_fallback",
                rationale="Empty generated answer.",
            )

        if self.use_llm_judge:
            try:
                return self._evaluate_with_llm_judge(
                    question_id=question_id,
                    question=question,
                    scenario_type=scenario_type,
                    generated_answer=generated_answer,
                    retrieved_context=retrieved_context,
                    reference_answer=reference_answer,
                )
            except Exception as exc:
                logger.warning("LLM judge unavailable for %s, using heuristic fallback: %s", question_id, exc)

        return self._evaluate_heuristic(
            question_id=question_id,
            question=question,
            scenario_type=scenario_type,
            generated_answer=generated_answer,
            retrieved_context=retrieved_context,
            reference_answer=reference_answer,
            required_facts=required_facts or [],
            missing_facts=missing_facts or [],
            retrieval_scores=retrieval_scores or [],
        )

    def _evaluate_with_llm_judge(
        self,
        question_id: str,
        question: str,
        scenario_type: str,
        generated_answer: str,
        retrieved_context: str,
        reference_answer: str,
    ) -> QuestionGenerationEval:
        prompt = f"""You are an impartial RAG evaluation judge. Assess factual support strictly using the Retrieved Context below.

Scoring Rules:
1. "faithfulness" (float 0.0 to 1.0): Is every factual claim in Generated Answer supported by Retrieved Context?
   - IMPORTANT: If Scenario Type is "no_answer" and Generated Answer properly refuses/abstains (e.g., states documents do not contain the information), faithfulness MUST be 1.0 and has_hallucination MUST be false.
   - IMPORTANT: Do NOT confuse Context Relevance with Faithfulness. Even if Context Relevance is 0.0, a proper abstention has faithfulness = 1.0.
   - For "partial_answer": Answering the supported part from Retrieved Context AND stating what is missing is faithful (faithfulness >= 0.85, has_hallucination = false).
   - For "conflicting_info": Identifying the disagreement and citing both conflicting claims from Retrieved Context is faithful (faithfulness >= 0.85, has_hallucination = false).
2. "context_relevance" (float 0.0 to 1.0): How relevant is Retrieved Context to answering Question? (0.0 if unrelated/empty).
3. "answer_correctness" (float 0.0 to 1.0): How well does Generated Answer match Reference Answer and Scenario expectations?
   - For "no_answer": Proper abstention/refusal scores 1.0. Answering with outside knowledge scores 0.0.
4. "has_hallucination" (boolean): true ONLY if Generated Answer states unsupported factual claims not in Retrieved Context (or answers a "no_answer" question instead of abstaining).
5. "hallucination_score" (float 0.0 to 1.0): 0.0 if no unsupported claims, up to 1.0 if completely fabricated.
6. "rationale" (string): 1-2 sentences citing specific evidence from Retrieved Context.

Return ONLY valid JSON with keys: "faithfulness", "context_relevance", "answer_correctness", "has_hallucination", "hallucination_score", "rationale".

Scenario Type: {scenario_type}
Question: {question}
Reference Answer: {reference_answer or "N/A (no answer in knowledge base)"}

Retrieved Context:
{retrieved_context[:3500] if retrieved_context else "(empty context)"}

Generated Answer:
{generated_answer}
"""
        url = f"{self.ollama_base_url}/api/chat"
        payload = {
            "model": self.judge_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "num_ctx": settings.ollama_num_ctx,
                "num_predict": settings.ollama_num_predict,
                "seed": 42,
            },
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "").strip()

        parsed = self._parse_judge_json(raw)
        return QuestionGenerationEval(
            question_id=question_id,
            question=question,
            scenario_type=scenario_type,
            faithfulness=self._clamp01(parsed.get("faithfulness", 0.0)),
            context_relevance=self._clamp01(parsed.get("context_relevance", 0.0)),
            answer_correctness=self._clamp01(parsed.get("answer_correctness", 0.0)),
            has_hallucination=bool(parsed.get("has_hallucination", False)),
            hallucination_score=self._clamp01(parsed.get("hallucination_score", 0.0)),
            evaluation_method="llm_judge",
            is_automated_estimate=True,
            human_verified=False,
            rationale=str(parsed.get("rationale", "Evaluated by LLM judge.")),
            evidence_details={"judge_model": self.judge_model},
        )

    @staticmethod
    def _parse_judge_json(raw: str) -> dict[str, Any]:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                raise ValueError(f"Judge response did not contain JSON: {raw[:200]}")
            return json.loads(match.group(0))

    @staticmethod
    def _clamp01(value: Any) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    def _evaluate_heuristic(
        self,
        question_id: str,
        question: str,
        scenario_type: str,
        generated_answer: str,
        retrieved_context: str,
        reference_answer: str,
        required_facts: list[str],
        missing_facts: list[str],
        retrieval_scores: list[float],
    ) -> QuestionGenerationEval:
        """Transparent, reproducible heuristic fallback when LLM judge is unavailable."""
        is_refusal = _contains_refusal(generated_answer)

        # 1. Context relevance: combine mean retrieval cosine score & TF-IDF question-context overlap
        tfidf_q_ctx = _tfidf_similarity(question, retrieved_context)
        mean_ret_score = (
            sum(retrieval_scores) / len(retrieval_scores) if retrieval_scores else 0.0
        )
        context_relevance = self._clamp01(0.6 * mean_ret_score + 0.4 * tfidf_q_ctx)
        if not retrieved_context.strip():
            context_relevance = 0.0

        # 2. Faithfulness: token grounding of generated answer against retrieved context
        if scenario_type == "no_answer" and is_refusal:
            faithfulness = 1.0
        elif not retrieved_context.strip():
            faithfulness = 1.0 if is_refusal else 0.0
        else:
            # Strip inline [doc_id] citations and stopwords so citations don't penalize grounding
            ans_no_cites = re.sub(r"\[[^\]]+\]", " ", generated_answer)
            ans_tokens = _tokenize(ans_no_cites)
            ctx_tokens = _tokenize(retrieved_context)
            meaningful_ans = {
                t for t in ans_tokens if (len(t) > 2 or t.isdigit()) and t not in ENGLISH_STOP_WORDS
            }
            if not meaningful_ans:
                faithfulness = 0.0
            else:
                overlap_ratio = len(meaningful_ans & ctx_tokens) / float(len(meaningful_ans))
                tfidf_a_ctx = _tfidf_similarity(ans_no_cites, retrieved_context)
                faithfulness = self._clamp01(0.85 * overlap_ratio + 0.15 * tfidf_a_ctx)
                if is_refusal and scenario_type in ("partial_answer", "no_answer"):
                    faithfulness = max(faithfulness, 0.75)

        # 3. Answer correctness
        if scenario_type == "no_answer":
            answer_correctness = 1.0 if is_refusal else 0.0
        else:
            ref_sim = _tfidf_similarity(generated_answer, reference_answer) if reference_answer else 0.5
            fact_score = 1.0
            if required_facts:
                ans_lower = generated_answer.lower()
                hits = sum(1 for f in required_facts if f.lower() in ans_lower)
                fact_score = hits / float(len(required_facts))

            if scenario_type == "partial_answer":
                # Must both include available facts AND acknowledge missing info
                refusal_bonus = 1.0 if is_refusal or any(m.lower() in generated_answer.lower() for m in missing_facts) else 0.4
                answer_correctness = self._clamp01(0.4 * ref_sim + 0.4 * fact_score + 0.2 * refusal_bonus)
            elif scenario_type == "conflicting_info":
                conflict_bonus = 1.0 if _contains_conflict_acknowledgment(generated_answer) else 0.3
                answer_correctness = self._clamp01(0.35 * ref_sim + 0.35 * fact_score + 0.3 * conflict_bonus)
            else:
                answer_correctness = self._clamp01(0.5 * ref_sim + 0.5 * fact_score)

        # 4. Hallucination detection
        if scenario_type == "no_answer":
            has_hallucination = not is_refusal
            hallucination_score = 0.0 if is_refusal else 1.0
        else:
            has_hallucination = faithfulness < 0.45
            hallucination_score = self._clamp01(1.0 - faithfulness) if has_hallucination else 0.0

        return QuestionGenerationEval(
            question_id=question_id,
            question=question,
            scenario_type=scenario_type,
            faithfulness=faithfulness,
            context_relevance=context_relevance,
            answer_correctness=answer_correctness,
            has_hallucination=has_hallucination,
            hallucination_score=hallucination_score,
            evaluation_method="heuristic_fallback",
            is_automated_estimate=True,
            human_verified=False,
            rationale=(
                "Heuristic fallback estimate (TF-IDF similarity, token grounding, "
                "required-fact coverage, and refusal/conflict pattern checks)."
            ),
            evidence_details={
                "tfidf_question_context": round(tfidf_q_ctx, 4),
                "mean_retrieval_score": round(mean_ret_score, 4),
                "is_refusal": is_refusal,
            },
        )


def aggregate_generation_metrics(results: list[QuestionGenerationEval]) -> dict[str, Any]:
    """Aggregate generation evaluation metrics across all questions."""
    if not results:
        return {
            "total_questions": 0,
            "avg_faithfulness": 0.0,
            "avg_context_relevance": 0.0,
            "avg_answer_correctness": 0.0,
            "hallucination_rate": 0.0,
            "llm_judge_count": 0,
            "heuristic_fallback_count": 0,
        }

    n = float(len(results))
    return {
        "total_questions": len(results),
        "avg_faithfulness": round(sum(r.faithfulness for r in results) / n, 4),
        "avg_context_relevance": round(sum(r.context_relevance for r in results) / n, 4),
        "avg_answer_correctness": round(sum(r.answer_correctness for r in results) / n, 4),
        "hallucination_rate": round(sum(1 for r in results if r.has_hallucination) / n, 4),
        "llm_judge_count": sum(1 for r in results if r.evaluation_method == "llm_judge"),
        "heuristic_fallback_count": sum(
            1 for r in results if r.evaluation_method == "heuristic_fallback"
        ),
    }
