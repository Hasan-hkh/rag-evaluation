"""End-to-end evaluation runner with checkpointing, K=1/3/5 retrieval, and full report generation."""

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

import pandas as pd

from config.settings import settings
from src.evaluation.failure_analyzer import FailureAnalyzer, FailureDiagnosis, summarize_failures
from src.evaluation.generation_metrics import (
    GenerationEvaluator,
    QuestionGenerationEval,
    aggregate_generation_metrics,
)
from src.evaluation.retrieval_metrics import (
    QuestionRetrievalEval,
    aggregate_retrieval_metrics,
    evaluate_question_retrieval,
)
from src.generation.llm_generator import LLMGenerator
from src.retrieval.retriever import Retriever
from src.utils.file_utils import read_json, write_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


class EvaluationRunner:
    """Runs retrieval evaluation, generation evaluation (with checkpointing), and failure attribution."""

    CHECKPOINT_FILENAME = "eval_checkpoint.json"

    def __init__(
        self,
        retriever: Retriever,
        generator: LLMGenerator | None = None,
        generation_evaluator: GenerationEvaluator | None = None,
        failure_analyzer: FailureAnalyzer | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator or LLMGenerator()
        self.generation_evaluator = generation_evaluator or GenerationEvaluator()
        self.failure_analyzer = failure_analyzer or FailureAnalyzer()

    @staticmethod
    def load_test_questions(path: Path | None = None) -> list[dict[str, Any]]:
        target = path or settings.test_questions_path
        data = read_json(target, default=[])
        return data if isinstance(data, list) else []

    @staticmethod
    def load_retrieval_ground_truth(path: Path | None = None) -> list[dict[str, Any]]:
        target = path or settings.retrieval_ground_truth_path
        data = read_json(target, default=[])
        return data if isinstance(data, list) else []

    def run_retrieval_evaluation(
        self,
        k: int = 3,
        ground_truth: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run retrieval-only evaluation at a specified K."""
        dataset = ground_truth if ground_truth is not None else self.load_retrieval_ground_truth()
        per_question: list[QuestionRetrievalEval] = []

        for item in dataset:
            chunks = self.retriever.retrieve(item["question"], top_k=k)
            chunk_dicts = [c.to_dict() for c in chunks]
            q_eval = evaluate_question_retrieval(
                question_id=item["question_id"],
                question=item["question"],
                scenario_type=item.get("scenario_type", "unknown"),
                retrieved_chunks=chunk_dicts,
                expected_relevant_doc_ids=item.get("relevant_doc_ids", []),
                k=k,
            )
            per_question.append(q_eval)

        summary = aggregate_retrieval_metrics(per_question)
        summary["k"] = k
        return {
            "summary": summary,
            "per_question": [r.to_dict() for r in per_question],
        }

    def run_multi_k_retrieval_evaluation(
        self,
        k_values: tuple[int, ...] = (1, 3, 5),
        ground_truth: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Evaluate retrieval across multiple K values (e.g., K=1, 3, 5)."""
        by_k: dict[int, dict[str, Any]] = {}
        for k in k_values:
            by_k[k] = self.run_retrieval_evaluation(k=k, ground_truth=ground_truth)
        return {
            "k_values": list(k_values),
            "summaries_by_k": {str(k): by_k[k]["summary"] for k in k_values},
            "details_by_k": {str(k): by_k[k]["per_question"] for k in k_values},
        }

    def run_full_evaluation(
        self,
        k: int = 3,
        test_questions: list[dict[str, Any]] | None = None,
        save_outputs: bool = True,
        resume: bool = True,
        checkpoint_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run retrieval, sequential generation (concurrency=1), evaluation, and failure attribution with checkpointing."""
        start_time = time.perf_counter()
        questions = test_questions if test_questions is not None else self.load_test_questions()

        ckpt_path = (checkpoint_dir or settings.outputs_dir) / self.CHECKPOINT_FILENAME
        completed_map: dict[str, dict[str, Any]] = {}
        if resume and ckpt_path.exists():
            raw_ckpt = read_json(ckpt_path, default={})
            if isinstance(raw_ckpt, dict) and raw_ckpt.get("top_k") == k:
                completed_map = raw_ckpt.get("completed", {})
                logger.info("Resuming evaluation from checkpoint: %d/%d completed.", len(completed_map), len(questions))

        records: list[dict[str, Any]] = []
        retrieval_evals: list[QuestionRetrievalEval] = []
        generation_evals: list[QuestionGenerationEval] = []
        diagnoses: list[FailureDiagnosis] = []

        for item in questions:
            qid = item["question_id"]
            if qid in completed_map:
                rec = completed_map[qid]
                records.append(rec)
                ret_d = rec["retrieval"]
                gen_d = rec["generation"]
                diag_d = rec["failure_diagnosis"]
                retrieval_evals.append(QuestionRetrievalEval(**ret_d))
                generation_evals.append(QuestionGenerationEval(**gen_d))
                diagnoses.append(FailureDiagnosis(**diag_d))
                continue

            q_text = item["question"]
            scenario = item.get("scenario_type", "answer_exists")
            relevant_docs = item.get("relevant_doc_ids", [])

            retrieved_chunks = self.retriever.retrieve(q_text, top_k=k)
            context = Retriever.build_context(retrieved_chunks)
            gen_result = self.generator.generate(q_text, retrieved_chunks)

            ret_eval = evaluate_question_retrieval(
                question_id=qid,
                question=q_text,
                scenario_type=scenario,
                retrieved_chunks=[c.to_dict() for c in retrieved_chunks],
                expected_relevant_doc_ids=relevant_docs,
                k=k,
            )

            gen_eval = self.generation_evaluator.evaluate(
                question_id=qid,
                question=q_text,
                scenario_type=scenario,
                generated_answer=gen_result.answer,
                retrieved_context=context,
                reference_answer=item.get("reference_answer", item.get("expected_answer", "")),
                required_facts=item.get("required_facts", []),
                missing_facts=item.get("missing_facts", []),
                retrieval_scores=[c.score for c in retrieved_chunks],
            )

            diagnosis = self.failure_analyzer.diagnose(
                question_id=qid,
                question=q_text,
                scenario_type=scenario,
                expected_answer=item.get("expected_answer", ""),
                generated_answer=gen_result.answer,
                retrieval_eval=ret_eval,
                generation_eval=gen_eval,
            )

            rec = {
                "question_id": qid,
                "question": q_text,
                "scenario_type": scenario,
                "is_synthetic_scenario": bool(item.get("is_synthetic_scenario", False)),
                "expected_answer": item.get("expected_answer", ""),
                "generated_answer": gen_result.answer,
                "generator_model": gen_result.model_name,
                "generator_provider": gen_result.provider,
                "generator_used_fallback": gen_result.used_fallback,
                "citations": gen_result.citations,
                "retrieval": ret_eval.to_dict(),
                "generation": gen_eval.to_dict(),
                "failure_diagnosis": diagnosis.to_dict(),
            }
            records.append(rec)
            retrieval_evals.append(ret_eval)
            generation_evals.append(gen_eval)
            diagnoses.append(diagnosis)

            # Save checkpoint after each completed question
            completed_map[qid] = rec
            if save_outputs:
                write_json(ckpt_path, {"top_k": k, "completed": completed_map})

        elapsed_sec = round(time.perf_counter() - start_time, 2)
        multi_k = self.run_multi_k_retrieval_evaluation(k_values=(1, 3, 5))

        ret_summary = aggregate_retrieval_metrics(retrieval_evals)
        ret_summary["k"] = k
        gen_summary = aggregate_generation_metrics(generation_evals)
        failure_summary = summarize_failures(diagnoses)
        scenario_summary = self._compute_scenario_breakdown(records)

        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "execution_time_seconds": elapsed_sec,
            "top_k": k,
            "model_configuration": {
                "primary_llm": self.generator.model_name,
                "judge_model": self.generation_evaluator.judge_model,
                "embedding_model": settings.embedding_model_name,
                "context_window": settings.ollama_num_ctx,
                "temperature": settings.ollama_temperature,
                "max_output_tokens": settings.ollama_num_predict,
                "concurrency": settings.ollama_concurrency,
                "embedding_batch_size": settings.embedding_batch_size,
            },
            "generator_model": self.generator.model_name,
            "retrieval_summary": ret_summary,
            "retrieval_multi_k": multi_k["summaries_by_k"],
            "retrieval_multi_k_details": multi_k["details_by_k"],
            "generation_summary": gen_summary,
            "failure_summary": failure_summary,
            "scenario_summary": scenario_summary,
            "results": records,
        }

        if save_outputs:
            self.save_report(report)
            self.save_all_final_reports(report, multi_k=multi_k)

        return report

    @staticmethod
    def _compute_scenario_breakdown(records: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            grouped.setdefault(r["scenario_type"], []).append(r)

        breakdown: dict[str, Any] = {}
        for scenario, items in grouped.items():
            n = len(items)
            passed = sum(1 for i in items if not i["failure_diagnosis"]["is_failure"])
            breakdown[scenario] = {
                "count": n,
                "passed": passed,
                "failed": n - passed,
                "pass_rate": round(passed / n, 4) if n else 0.0,
                "avg_faithfulness": round(sum(i["generation"]["faithfulness"] for i in items) / n, 4),
                "avg_context_relevance": round(sum(i["generation"]["context_relevance"] for i in items) / n, 4),
                "avg_answer_correctness": round(sum(i["generation"]["answer_correctness"] for i in items) / n, 4),
                "hallucination_rate": round(sum(1 for i in items if i["generation"]["has_hallucination"]) / n, 4),
            }
        return breakdown

    @staticmethod
    def save_report(report: dict[str, Any], output_dir: Path | None = None) -> tuple[Path, Path]:
        """Save latest_evaluation.json and latest_evaluation.csv for UI compatibility."""
        out_dir = output_dir or settings.outputs_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        json_path = out_dir / "latest_evaluation.json"
        csv_path = out_dir / "latest_evaluation.csv"
        write_json(json_path, report)

        rows: list[dict[str, Any]] = []
        for rec in report.get("results", []):
            ret = rec["retrieval"]
            gen = rec["generation"]
            diag = rec["failure_diagnosis"]
            rows.append(
                {
                    "question_id": rec["question_id"],
                    "scenario_type": rec["scenario_type"],
                    "question": rec["question"],
                    "precision_at_k": ret["precision_at_k"],
                    "recall_at_k": ret["recall_at_k"],
                    "reciprocal_rank": ret["reciprocal_rank"],
                    "retrieved_doc_ids": ", ".join(ret["retrieved_doc_ids"]),
                    "expected_relevant_doc_ids": ", ".join(ret["expected_relevant_doc_ids"]),
                    "missing_relevant_doc_ids": ", ".join(ret["missing_relevant_doc_ids"]),
                    "faithfulness": gen["faithfulness"],
                    "context_relevance": gen["context_relevance"],
                    "answer_correctness": gen["answer_correctness"],
                    "has_hallucination": gen["has_hallucination"],
                    "evaluation_method": gen["evaluation_method"],
                    "is_failure": diag["is_failure"],
                    "primary_attribution": diag["primary_attribution"],
                    "failure_category": diag["failure_category"],
                    "explanation": diag["explanation"],
                    "suggested_improvement": diag["suggested_improvement"],
                    "generated_answer": rec["generated_answer"],
                }
            )

        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
        logger.info("Saved evaluation outputs to %s and %s", json_path, csv_path)
        return json_path, csv_path

    @staticmethod
    def save_all_final_reports(
        report: dict[str, Any],
        multi_k: dict[str, Any] | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Path]:
        """Generate retrieval_results.csv, generation_results.csv, failure_analysis.csv,
        complete_evaluation.json, and final_evaluation_report.md."""
        out_dir = output_dir or settings.outputs_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. complete_evaluation.json
        complete_json_path = out_dir / "complete_evaluation.json"
        write_json(complete_json_path, report)

        # 2. retrieval_results.csv (with K=1, 3, 5 columns per question)
        ret_rows: list[dict[str, Any]] = []
        details_by_k = (multi_k or {}).get("details_by_k") or report.get("retrieval_multi_k_details", {})
        k1_map = {r["question_id"]: r for r in details_by_k.get("1", [])}
        k3_map = {r["question_id"]: r for r in details_by_k.get("3", [])}
        k5_map = {r["question_id"]: r for r in details_by_k.get("5", [])}

        for rec in report.get("results", []):
            qid = rec["question_id"]
            r1 = k1_map.get(qid, {})
            r3 = k3_map.get(qid, rec["retrieval"])
            r5 = k5_map.get(qid, {})
            ret_rows.append(
                {
                    "question_id": qid,
                    "scenario_type": rec["scenario_type"],
                    "question": rec["question"],
                    "precision_at_1": r1.get("precision_at_k", 0.0),
                    "recall_at_1": r1.get("recall_at_k", 0.0),
                    "precision_at_3": r3.get("precision_at_k", 0.0),
                    "recall_at_3": r3.get("recall_at_k", 0.0),
                    "precision_at_5": r5.get("precision_at_k", 0.0),
                    "recall_at_5": r5.get("recall_at_k", 0.0),
                    "reciprocal_rank_k3": r3.get("reciprocal_rank", 0.0),
                    "retrieved_docs_k3": ", ".join(r3.get("retrieved_doc_ids", [])),
                    "expected_relevant_docs": ", ".join(r3.get("expected_relevant_doc_ids", [])),
                    "missing_relevant_docs_k3": ", ".join(r3.get("missing_relevant_doc_ids", [])),
                }
            )
        retrieval_csv_path = out_dir / "retrieval_results.csv"
        pd.DataFrame(ret_rows).to_csv(retrieval_csv_path, index=False, encoding="utf-8")

        # 3. generation_results.csv
        gen_rows = [
            {
                "question_id": rec["question_id"],
                "scenario_type": rec["scenario_type"],
                "question": rec["question"],
                "faithfulness": rec["generation"]["faithfulness"],
                "context_relevance": rec["generation"]["context_relevance"],
                "answer_correctness": rec["generation"]["answer_correctness"],
                "has_hallucination": rec["generation"]["has_hallucination"],
                "hallucination_score": rec["generation"]["hallucination_score"],
                "evaluation_method": rec["generation"]["evaluation_method"],
                "human_verified": rec["generation"]["human_verified"],
                "generator_model": rec["generator_model"],
                "citations": ", ".join(rec.get("citations", [])),
                "rationale": rec["generation"]["rationale"],
                "generated_answer": rec["generated_answer"],
            }
            for rec in report.get("results", [])
        ]
        generation_csv_path = out_dir / "generation_results.csv"
        pd.DataFrame(gen_rows).to_csv(generation_csv_path, index=False, encoding="utf-8")

        # 4. failure_analysis.csv
        fail_rows = [
            {
                "question_id": rec["question_id"],
                "scenario_type": rec["scenario_type"],
                "is_failure": rec["failure_diagnosis"]["is_failure"],
                "primary_attribution": rec["failure_diagnosis"]["primary_attribution"],
                "failure_category": rec["failure_diagnosis"]["failure_category"],
                "retrieved_documents": ", ".join(rec["failure_diagnosis"]["retrieved_documents"]),
                "relevant_documents": ", ".join(rec["failure_diagnosis"]["relevant_documents"]),
                "explanation": rec["failure_diagnosis"]["explanation"],
                "suggested_improvement": rec["failure_diagnosis"]["suggested_improvement"],
                "question": rec["question"],
                "expected_answer": rec["expected_answer"],
                "generated_answer": rec["generated_answer"],
            }
            for rec in report.get("results", [])
        ]
        failure_csv_path = out_dir / "failure_analysis.csv"
        pd.DataFrame(fail_rows).to_csv(failure_csv_path, index=False, encoding="utf-8")

        # 5. final_evaluation_report.md
        md_path = out_dir / "final_evaluation_report.md"
        md_path.write_text(EvaluationRunner._render_markdown_report(report), encoding="utf-8")

        logger.info("Saved all 5 final evaluation reports to %s", out_dir)
        return {
            "retrieval_results.csv": retrieval_csv_path,
            "generation_results.csv": generation_csv_path,
            "failure_analysis.csv": failure_csv_path,
            "complete_evaluation.json": complete_json_path,
            "final_evaluation_report.md": md_path,
        }

    @staticmethod
    def _render_markdown_report(report: dict[str, Any]) -> str:
        multi_k = report.get("retrieval_multi_k", {})
        gen = report.get("generation_summary", {})
        fail = report.get("failure_summary", {})
        cfg = report.get("model_configuration", {})
        scenarios = report.get("scenario_summary", {})

        lines = [
            "# Final RAG Evaluation Report",
            "",
            f"- **Generated (UTC):** `{report.get('timestamp_utc', '')}`",
            f"- **Execution Time:** `{report.get('execution_time_seconds', 0)}s`",
            "",
            "## 1. Model & Hardware Configuration",
            f"- **Primary LLM:** `{cfg.get('primary_llm', 'qwen2.5:3b')}`",
            f"- **Judge Model:** `{cfg.get('judge_model', 'qwen2.5:3b')}`",
            f"- **Embedding Model:** `{cfg.get('embedding_model', '')}` (batch_size={cfg.get('embedding_batch_size', 8)})",
            f"- **Context Window:** `{cfg.get('context_window', 4096)}` | **Max Output Tokens:** `{cfg.get('max_output_tokens', 256)}` | **Temperature:** `{cfg.get('temperature', 0.1)}` | **Concurrency:** `{cfg.get('concurrency', 1)}`",
            "",
            "## 2. Overall Retrieval Performance",
            "| K | Precision@K | Recall@K | MRR | Questions w/ Ground Truth |",
            "|---|---|---|---|---|",
        ]
        for k_str in ("1", "3", "5"):
            s = multi_k.get(k_str, {})
            if s:
                lines.append(
                    f"| {k_str} | {s.get('avg_precision_at_k', 0):.4f} | {s.get('avg_recall_at_k', 0):.4f} | {s.get('mrr', 0):.4f} | {s.get('questions_with_relevant_docs', 0)}/{s.get('total_questions', 0)} |"
                )

        lines.extend(
            [
                "",
                "## 3. Overall Generation Performance (Automated Estimates)",
                f"- **Average Faithfulness:** `{gen.get('avg_faithfulness', 0):.4f}`",
                f"- **Average Context Relevance:** `{gen.get('avg_context_relevance', 0):.4f}`",
                f"- **Average Answer Correctness:** `{gen.get('avg_answer_correctness', 0):.4f}`",
                f"- **Hallucination Rate:** `{gen.get('hallucination_rate', 0):.2%}`",
                f"- **LLM Judge Evaluations:** `{gen.get('llm_judge_count', 0)}` | **Heuristic Fallbacks:** `{gen.get('heuristic_fallback_count', 0)}`",
                "",
                "## 4. Scenario-by-Scenario Breakdown",
                "| Scenario | Count | Passed | Failed | Pass Rate | Faithfulness | Context Rel. | Correctness | Hallucination Rate |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for sc_name, sc in scenarios.items():
            lines.append(
                f"| `{sc_name}` | {sc['count']} | {sc['passed']} | {sc['failed']} | {sc['pass_rate']:.1%} | "
                f"{sc['avg_faithfulness']:.3f} | {sc['avg_context_relevance']:.3f} | {sc['avg_answer_correctness']:.3f} | {sc['hallucination_rate']:.1%} |"
            )

        lines.extend(
            [
                "",
                "## 5. Failure Attribution Statistics",
                f"- **Total Evaluated:** `{fail.get('total_evaluated', 0)}`",
                f"- **Passed (`no_failure`):** `{fail.get('total_passed', 0)}` (`{fail.get('pass_rate', 0):.1%}`)",
                f"- **Failed:** `{fail.get('total_failed', 0)}`",
                f"- **By Primary Attribution:** `{fail.get('by_attribution', {})}`",
                f"- **By Failure Category:** `{fail.get('by_category', {})}`",
                "",
                "## 6. Known Limitations",
                "- Dense-only FAISS retrieval (`all-MiniLM-L6-v2`) without BM25 hybrid search or cross-encoder reranking.",
                "- Small local CPU model (`qwen2.5:3b`) may hallucinate or miss abstention on partial/out-of-KB queries.",
                "- Automated LLM-as-a-Judge scores are estimates (`human_verified: false`), not human-verified ground truth.",
            ]
        )
        return "\n".join(lines) + "\n"
