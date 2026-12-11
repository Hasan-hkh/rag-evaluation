"""LLM generation module supporting local Ollama and optional OpenAI-compatible APIs."""

from dataclasses import dataclass, field
import re
from typing import Any

import requests

from config.settings import settings
from src.generation.prompt_templates import RAG_SYSTEM_PROMPT, build_rag_user_prompt
from src.retrieval.retriever import RetrievedChunk, Retriever
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class GenerationResult:
    """Structured output from the LLM generator."""

    answer: str
    model_name: str
    provider: str
    citations: list[str] = field(default_factory=list)
    used_fallback: bool = False
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "model_name": self.model_name,
            "provider": self.provider,
            "citations": self.citations,
            "used_fallback": self.used_fallback,
            "error_message": self.error_message,
        }


def list_ollama_models(base_url: str | None = None, timeout: int = 5) -> list[str]:
    """Query local Ollama server for installed models. Returns empty list if unavailable."""
    url = (base_url or settings.ollama_base_url).rstrip("/") + "/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return models
    except Exception as exc:
        logger.debug("Ollama not reachable at %s: %s", url, exc)
        return []


def check_ollama_available(base_url: str | None = None) -> bool:
    """Return True if local Ollama server responds."""
    url = (base_url or settings.ollama_base_url).rstrip("/") + "/api/tags"
    try:
        resp = requests.get(url, timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


class LLMGenerator:
    """Generates grounded answers from retrieved context using Ollama or optional OpenAI API."""

    def __init__(
        self,
        model_name: str | None = None,
        ollama_base_url: str | None = None,
        timeout: int | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        seed: int = 42,
    ) -> None:
        self.model_name = model_name or settings.ollama_model
        self.ollama_base_url = (ollama_base_url or settings.ollama_base_url).rstrip("/")
        self.timeout = timeout or settings.ollama_timeout
        self.temperature = temperature if temperature is not None else settings.ollama_temperature
        self.num_ctx = num_ctx if num_ctx is not None else settings.ollama_num_ctx
        self.num_predict = num_predict if num_predict is not None else settings.ollama_num_predict
        self.seed = seed

    def generate(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        min_relevance_score: float | None = None,
    ) -> GenerationResult:
        """Generate an answer strictly from retrieved_chunks."""
        if not question or not question.strip():
            return GenerationResult(
                answer="Please provide a non-empty question.",
                model_name=self.model_name,
                provider="validation",
                citations=[],
                used_fallback=True,
                error_message="Empty question.",
            )

        threshold = (
            min_relevance_score
            if min_relevance_score is not None
            else settings.min_similarity_threshold
        )

        # If nothing was retrieved or top score is below minimum threshold, refuse cleanly
        if not retrieved_chunks or max(c.score for c in retrieved_chunks) < threshold:
            return GenerationResult(
                answer=(
                    "The available documents do not contain sufficient information to answer "
                    "this question (no retrieved chunks met the minimum similarity threshold)."
                ),
                model_name=self.model_name,
                provider="retrieval_guard",
                citations=[],
                used_fallback=False,
            )

        context = Retriever.build_context(retrieved_chunks)
        user_prompt = build_rag_user_prompt(question, context)
        available_doc_ids = Retriever.unique_doc_ids(retrieved_chunks)

        # 1. Try local Ollama first
        try:
            answer_text = self._call_ollama(RAG_SYSTEM_PROMPT, user_prompt)
            citations = self._extract_citations(answer_text, available_doc_ids)
            return GenerationResult(
                answer=answer_text,
                model_name=self.model_name,
                provider="ollama",
                citations=citations,
                used_fallback=False,
            )
        except Exception as ollama_exc:
            logger.warning("Ollama generation failed (%s): %s", self.model_name, ollama_exc)

            # 2. Try optional OpenAI-compatible API if user explicitly configured OPENAI_API_KEY
            if settings.openai_api_key:
                try:
                    answer_text = self._call_openai_compatible(RAG_SYSTEM_PROMPT, user_prompt)
                    citations = self._extract_citations(answer_text, available_doc_ids)
                    return GenerationResult(
                        answer=answer_text,
                        model_name=settings.openai_model,
                        provider="openai_compatible",
                        citations=citations,
                        used_fallback=False,
                    )
                except Exception as openai_exc:
                    logger.warning("OpenAI-compatible generation failed: %s", openai_exc)

            # 3. Transparent fallback: never pretend an LLM generated a response
            return self._extractive_fallback(
                retrieved_chunks=retrieved_chunks,
                error_message=f"LLM service unavailable: {ollama_exc}",
            )

    def _call_ollama(self, system_prompt: str, user_prompt: str, model_override: str | None = None) -> str:
        url = f"{self.ollama_base_url}/api/chat"
        target_model = model_override or self.model_name
        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "seed": self.seed,
            },
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        if not content:
            raise ValueError("Ollama returned an empty response.")
        return content

    def _call_openai_compatible(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{settings.openai_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.openai_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()
        if not content:
            raise ValueError("OpenAI-compatible API returned an empty response.")
        return content

    @staticmethod
    def _extract_citations(answer_text: str, available_doc_ids: list[str]) -> list[str]:
        found: list[str] = []
        for doc_id in available_doc_ids:
            if doc_id in answer_text or re.search(rf"\[{re.escape(doc_id)}\]", answer_text):
                found.append(doc_id)
        return found

    def _extractive_fallback(
        self,
        retrieved_chunks: list[RetrievedChunk],
        error_message: str,
    ) -> GenerationResult:
        top = retrieved_chunks[0]
        snippet = top.text[:400].strip()
        answer = (
            "[EXTRACTIVE FALLBACK - LLM UNAVAILABLE] "
            f"Top retrieved evidence from [{top.doc_id}] (score={top.score:.4f}):\n\n"
            f"{snippet}"
        )
        return GenerationResult(
            answer=answer,
            model_name="extractive_fallback",
            provider="fallback",
            citations=[top.doc_id],
            used_fallback=True,
            error_message=error_message,
        )
