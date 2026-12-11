# RAG System Development and Evaluation

## 1. Project Introduction

This project is a modular, end-to-end **Retrieval-Augmented Generation (RAG)** system and **Automated Evaluation & Failure Attribution Suite** built in Python. It ingests publicly available technical documentation and research papers (`.pdf`, `.txt`, `.docx`), indexes semantic chunk embeddings in a local **FAISS** vector store, retrieves relevant evidence for user queries, generates citation-grounded answers using a local **Ollama** LLM, and evaluates both **retrieval quality** and **generation quality**—including **automated failure attribution** to diagnose whether an unsuccessful answer stems from **Retrieval** or **Generation**.

---

## 2. Problem Statement

Standard RAG demos often show only whether a chatbot can answer a question, without measuring *how well* the retriever finds evidence, *whether* the generator hallucinates or ignores context, or *why* a failure occurred. Fixing a retrieval miss by tweaking prompts—or blaming the retriever when the LLM hallucinates—wastes engineering effort. This project solves that by separating retrieval and generation into independent modules and evaluating both systematically across four realistic test scenarios.

---

## 3. Objectives

- Build a reproducible, open-source RAG pipeline that runs locally with zero paid API requirements.
- Support `.pdf`, `.txt`, and `.docx` ingestion with configurable chunk size and overlap.
- Implement semantic retrieval with similarity scores and explicit source citations.
- Evaluate retrieval using **Precision@K**, **Recall@K**, **MRR**, and ranking diagnostics.
- Evaluate generation using **Faithfulness**, **Context Relevance**, **Answer Correctness**, and **Hallucination Rate** via LLM-as-a-Judge with a transparent heuristic fallback.
- Diagnose and attribute failures (**Retrieval Failure** vs. **Generation Failure** and sub-categories).
- Provide an interactive **Streamlit** dashboard for querying, document management, evaluation, failure analysis, and CSV/JSON reporting.

---

## 4. Technologies Used

| Component | Technology |
|---|---|
| Language | Python 3.11+ (tested on Python 3.12) |
| UI Dashboard | Streamlit |
| Text Splitting | LangChain (`langchain-text-splitters`) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | FAISS (`faiss-cpu`, `IndexFlatIP` cosine similarity) |
| Document Loaders | `pypdf` (PDF), `python-docx` (DOCX), built-in UTF-8/Latin-1 (TXT) |
| Local LLM | Ollama (e.g., `qwen2.5:3b`, configurable) |
| Optional External LLM | OpenAI-compatible API via `.env` (`OPENAI_API_KEY`, not required) |
| Data & Metrics | `pandas`, `numpy`, `scikit-learn` (TF-IDF cosine similarity) |
| Visualizations | `plotly`, `matplotlib` |
| Testing | `pytest` |

---

## 5. System Architecture

```text
rag-evaluation/
├── app.py                          # Streamlit multi-page application entry point
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .env.example                    # Environment variable template
├── .gitignore
├── config/
│   └── settings.py                 # Centralized dataclass configuration
├── data/
│   ├── documents/                  # Publicly sourced official docs & papers + metadata.json
│   ├── synthetic_conflicts/        # Controlled synthetic conflict fixtures (isolated & labeled)
│   ├── processed/                  # Cleaned documents & chunk JSON exports
│   ├── test_questions.json         # 22-question benchmark covering all 4 scenarios
│   └── retrieval_ground_truth.json # Manually curated retrieval ground truth
├── vector_store/                   # Persisted FAISS index & chunk metadata
├── src/
│   ├── ingestion/                  # document_loader.py, text_cleaner.py, chunker.py, pipeline.py
│   ├── embeddings/                 # embedding_model.py
│   ├── retrieval/                  # vector_store.py, retriever.py
│   ├── generation/                 # prompt_templates.py, llm_generator.py
│   ├── evaluation/                 # retrieval_metrics.py, generation_metrics.py,
│   │                               # failure_analyzer.py, evaluation_runner.py
│   └── utils/                      # logger.py, file_utils.py
├── ui/                             # Streamlit pages (dashboard, docs, ask, evals, failures, reports)
├── tests/                          # Pytest unit test suite
└── outputs/
    └── evaluation_results/         # Exported JSON & CSV evaluation reports
```

---

## 6. RAG Workflow

1. **Document Loading**: `DocumentLoader` reads `.pdf`, `.txt`, and `.docx` files and attaches metadata (`doc_id`, `title`, `source_url`, `is_synthetic`).
2. **Text Cleaning**: `TextCleaner` normalizes Unicode (`NFKC`), rejoins PDF line-break hyphenations, strips control characters, and collapses excess whitespace.
3. **Chunking**: `DocumentChunker` splits cleaned text using `RecursiveCharacterTextSplitter` with configurable `CHUNK_SIZE` and `CHUNK_OVERLAP`.
4. **Embedding & Indexing**: `EmbeddingModel` encodes chunks into L2-normalized dense vectors; `FaissVectorStore` stores them in `IndexFlatIP` (inner product = cosine similarity).
5. **Retrieval**: `Retriever` embeds the user query, performs Top-K similarity search, and constructs a labeled context block with document IDs and similarity scores.
6. **Grounded Generation**: `LLMGenerator` sends the context and strict citation/refusal/conflict instructions to local Ollama (or falls back transparently if unavailable).

---

## 7. Document Ingestion Process

- Public documents live in `data/documents/` with provenance recorded in `data/documents/metadata.json` and `data/documents/README.md`.
- Controlled synthetic conflict fixtures for **Scenario 4** live separately in `data/synthetic_conflicts/` and are tagged `"is_synthetic": true`.
- Empty or unreadable files are logged and skipped without crashing the pipeline.

---

## 8. Retrieval Evaluation Metrics & Mathematical Formulas

Let $Q$ be the set of evaluated queries with ground-truth relevant document set $R_q$, and let $\text{Ret}_{q,K}$ be the ordered list of the top $K$ unique document IDs retrieved for query $q$.

### A. Precision@K
Measures the proportion of retrieved documents in the top $K$ that are relevant:
$$\text{Precision@}K(q) = \frac{|\text{Ret}_{q,K} \cap R_q|}{K}$$
*Edge case:* If $K \le 0$ or $R_q = \emptyset$, Precision@K returns `0.0`.

### B. Recall@K
Measures the proportion of all known relevant documents retrieved within the top $K$:
$$\text{Recall@}K(q) = \frac{|\text{Ret}_{q,K} \cap R_q|}{|R_q|}$$
*Edge case:* If $|R_q| = 0$ (e.g., out-of-KB `no_answer` questions), Recall@K returns `0.0` without division by zero, and dataset-level averages are computed over questions with non-empty ground truth ($|R_q| > 0$).

### C. Mean Reciprocal Rank (MRR)
Measures how early the first relevant document appears in the ranking:
$$\text{RR}(q) = \begin{cases} \frac{1}{\text{rank}_1(q)} & \text{if } \text{Ret}_{q,K} \cap R_q \neq \emptyset \\ 0 & \text{otherwise} \end{cases}, \qquad \text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \text{RR}(q)$$
where $\text{rank}_1(q) \in \{1, \dots, K\}$ is the 1-based position of the first relevant document.

---

## 9. Generation Evaluation Metrics

All automated generation scores are explicitly marked `is_automated_estimate: true` and `human_verified: false` to distinguish them from human-verified ground truth.

1. **Faithfulness** ($\in [0, 1]$): Whether every factual claim in the generated answer is supported by the retrieved context. Proper refusals when context is absent score `1.0`.
2. **Context Relevance** ($\in [0, 1]$): Whether the retrieved chunks are relevant to the user question.
3. **Answer Correctness** ($\in [0, 1]$): Semantic and factual agreement between the generated answer and the reference answer (plus required-fact coverage and scenario-specific refusal/conflict handling).
4. **Hallucination Rate** ($\in [0, 1]$):
   $$\text{Hallucination Rate} = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{I}(\text{has\_hallucination}(q))$$

**Operational Measurement:**
- **Primary (`llm_judge`)**: Local Ollama LLM-as-a-Judge returns structured JSON scores and evidence rationales.
- **Transparent Fallback (`heuristic_fallback`)**: When Ollama is unavailable, TF-IDF cosine similarity (`scikit-learn`), token grounding overlap, required-fact coverage, and refusal/conflict pattern checks compute reproducible estimates without ever pretending an LLM judge ran.

---

## 10. Failure Attribution Methodology

`FailureAnalyzer` inspects **retrieval evidence first** before attributing any error to generation:

1. **Out-of-KB (`no_answer`)**: Proper refusal $\rightarrow$ `no_failure`; unsupported answer $\rightarrow$ `hallucination` (`GENERATION`).
2. **Retrieval Check**:
   - `recall_at_k == 0` when $R_q \neq \emptyset$ $\rightarrow$ `retrieval_failure` (`RETRIEVAL`).
   - Some expected docs missing from Top-K $\rightarrow$ `partial_retrieval_failure` (`RETRIEVAL`).
   - Docs matched but `context_relevance < threshold` $\rightarrow$ `context_relevance_failure` (`RETRIEVAL`).
3. **Generation Check** (only when retrieval succeeded):
   - `conflicting_info` where generator failed to surface disagreement $\rightarrow$ `conflicting_source_information` (`GENERATION`).
   - `has_hallucination` or `faithfulness < threshold` $\rightarrow$ `hallucination` (`GENERATION`).
   - `partial_answer` missing separation of available vs. missing info $\rightarrow$ `insufficient_knowledge_base_info` (`GENERATION`).
   - Low `answer_correctness` without hallucination $\rightarrow$ `generation_reasoning_failure` (`GENERATION`).

---

## 11. Installation Instructions

```bash
# 1. Create and activate virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template (optional)
cp .env.example .env

# 4. Ensure Ollama is installed and pull a local model (optional but recommended)
ollama pull qwen2.5:3b
```

---

## 12. How to Run the Application

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit (typically `http://localhost:8501`).

---

## 13. How to Add Documents

1. Place any `.pdf`, `.txt`, or `.docx` file into `data/documents/`, **or** upload it via the **Document Management** page in the Streamlit UI.
2. *(Optional)* Add an entry in `data/documents/metadata.json` for a custom `doc_id`, `title`, and `source_url`.
3. Click **Rebuild Vector Index** in **Document Management** (no code changes required).

---

## 14. How to Execute Evaluation

- **Via Streamlit UI**:
  - Go to **Document Management** $\rightarrow$ **Rebuild Vector Index**.
  - Go to **Retrieval Evaluation** $\rightarrow$ select `K` (`1`, `3`, `5`) $\rightarrow$ **Run Retrieval Evaluation**.
  - Go to **Generation Evaluation** $\rightarrow$ **Run Full RAG Evaluation Suite**.
  - Inspect **Failure Analysis** and export CSV/JSON on **Reports**.
- **Via Unit Tests**:
  ```bash
  pytest -v
  ```

---

## 15. How to Interpret Results

- High **Recall@K** + low **Answer Correctness** $\rightarrow$ **Generation** bottleneck (prompting, model capacity, or hallucination).
- Low **Recall@K** / **MRR** $\rightarrow$ **Retrieval** bottleneck (chunk size, overlap, Top-K, or embedding mismatch).
- Use the **Failure Analysis** tab to inspect exact retrieved vs. expected documents alongside the generated answer and recommended fix for every failed question.

---

## 16. Limitations and Future Improvements

- **Dense-only retrieval**: Uses FAISS `IndexFlatIP` with `all-MiniLM-L6-v2`; adding hybrid BM25 + dense retrieval and a cross-encoder reranker would improve precision on exact-keyword queries.
- **Small local LLM**: `qwen2.5:3b` runs fast on CPU/consumer hardware but may occasionally miss nuanced multi-document synthesis compared to larger models.
- **Automated generation metrics**: Both LLM-as-a-Judge and heuristic fallback are automated estimates and should be complemented by periodic human review.
