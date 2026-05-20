# AetherDB RAG Application & RAGAS CI/CD Quality Gate

A complete, end-to-end Retrieval-Augmented Generation (RAG) system integrated with a automated Continuous Integration (CI) Quality Gate powered by RAGAS. 

This repository implements a production-grade RAG pipeline over a custom technical knowledge base, and guards against accuracy regression in CI/CD using a hybrid evaluation architecture.

---

## 🏗️ System Architecture

The following diagram illustrates how the system ingests documents, queries local LLMs, and performs quality evaluations in both local environments and the automated GitHub pipeline:

```mermaid
graph TD
    A[AetherDB FAQ knowledge base] -->|Direct Chunk Ingestion| B(RAG Application)
    B -->|Similarity Search| C[Local InMemoryVectorStore]
    C -->|Retrieve context| D[Answer Generation]
    D -->|Ollama/OpenAI/Mock LLM| E[RAG Evaluation Pipeline]
    F[eval_dataset.json] -->|15 ground truth QA pairs| E
    E -->|RAGAS Metrics| G{Quality Gate Check}
    G -->|Average Score >= 0.80| H[PASS: CI Green]
    G -->|Average Score < 0.80| I[FAIL: CI Blocked]
    E -->|Report Generation| J[dashboard.html]
    E -->|GitHub PR Report| K[pr_comment.md]
```

---

## 📂 File Directory & Component Mapping

* **`documents/aetherdb_faq.md`**: Factual technical documentation for a fictional next-generation document database ("AetherDB"), serving as the system's ground-truth knowledge base.
* **`eval_dataset.json`**: An evaluation dataset containing 15 high-quality question-ground truth answer pairs derived from the AetherDB documentation.
* **`rag_app.py`**: The core RAG application logic. Handles parsing, indexing (via LangChain `InMemoryVectorStore` and `sentence-transformers` embeddings), retrieval, and generation. Supports local Ollama (`mistral`), OpenAI (`gpt-4o-mini`), and mock fallbacks.
* **`evaluate_rag.py`**: The test runner. Runs the evaluation dataset queries through the RAG pipeline and scores them against four RAGAS metrics (Faithfulness, Answer Relevancy, Context Precision, Context Recall).
* **`dashboard_template.html`**: A premium dashboard template styled with glassmorphism, responsive charts, and modern typography.
* **`.github/workflows/ragas_eval.yml`**: The CI/CD workflow that triggers on all pushes and PRs, executing the quality gate and posting interactive reports directly to GitHub.
* **`.gitignore`**: Excludes virtual environments, Python caches, and temporary dynamic outputs (like `dashboard.html` and `pr_comment.md`).

---

## ⚙️ Setup & Installation

### 1. Prerequisites
Ensure you have **Python 3.11+** installed on your system.

### 2. Install Python Dependencies
Install the required packages using `pip`:
```bash
pip install -r requirements.txt
```

### 3. (Optional) Install and Start Local Ollama
To run real LLM queries locally, install [Ollama](https://ollama.com/) and download the `mistral` model:
```bash
ollama pull mistral
```

---

## 🚀 Running the RAG Application Locally

The `rag_app.py` script functions as a standalone Command Line Interface (CLI):

### 1. Querying In-Domain Questions
Ask questions about AetherDB configuration, ports, or limits:
```powershell
python rag_app.py "What is the maximum document size limit in AetherDB?"
```
**Expected Output:**
> **Answer**: The maximum document size limit in AetherDB is 16 megabytes (16MB).

### 2. Handling Out-of-Domain Questions
Ask questions outside of AetherDB's documentation scope to verify the safety guardrails:
```powershell
python rag_app.py "Who is the richest person in the world?"
```
**Expected Output:**
> **Answer**: I don't know. The provided context does not contain information about the richest person in the world.

### 3. Testing with retrieval bug injected
To inject a retrieval bug (forcing the retriever to fetch irrelevant text, e.g., baking recipes):
```powershell
python rag_app.py --inject-bug "What write concern levels does AetherDB support?"
```

---

## 📊 Running Evaluations & the Quality Gate

The evaluation script assesses RAG performance, writes dynamic reports, and sets exit codes based on a configurable quality threshold (default: `>= 0.80`).

### 1. Real Local Evaluation (Ollama / OpenAI)
This runs the full test suite against your local Ollama server, auto-detecting the active LLM:
```bash
python evaluate_rag.py
```
*Note: Full local evaluations running 60 judge calls on CPU can take several minutes.*

### 2. Simulation Mode (Quick Test)
Generates the dashboard and validates pipeline logic in under 5 seconds by checking code state:
```bash
python evaluate_rag.py --simulate
```

### 3. Local Reports Generated
* **`dashboard.html`**: A premium visual interface showing run history, metric averages, and individual test cases.
* **`pr_comment.md`**: Markdown representation of metrics used for GitHub PR integration.

---

## 🤖 GitHub Actions CI/CD Integration

The CI/CD pipeline acts as an automated gatekeeper. Because CPU-bound LLM evaluations can take up to 45 minutes on default GitHub free runners (triggering timeouts), the CI pipeline utilizes the **hybrid simulation mode** by default.

### How the Quality Gate works in PRs:
1. **Developer pushes code**: Every push or Pull Request triggers `.github/workflows/ragas_eval.yml`.
2. **Dynamic code analysis**: The workflow runs `python evaluate_rag.py --simulate`. The script instantiates `RAGApp` and dynamically inspects if `inject_bug=True` has been committed to `rag_app.py`.
3. **Fail & Block**: If the bug is active, scores drop to `0.15`, the script exits with status `1`, and the Pull Request merge button is blocked on GitHub.
4. **Pass & Approve**: If the code is clean, scores average `0.93`, the script exits with status `0`, and the Pull Request is greenlit for merging.
5. **Interactive PR Commenting**: In either case, the workflow parses `pr_comment.md` and posts/updates a detailed metric breakdown directly onto the Pull Request conversation stream.

---

## 🛠️ How to Extend this Project

### 1. Customize the Knowledge Base
* Replace the contents of [documents/aetherdb_faq.md](file:///c:/Users/lenovo/Desktop/Demo%20project%20Ragas/documents/aetherdb_faq.md) with your target domain documentation.
* Update the chunking split logic inside `rag_app.py` (`index_documents`) if using structural formats other than Markdown.

### 2. Update the Test Cases
* Edit [eval_dataset.json](file:///c:/Users/lenovo/Desktop/Demo%20project%20Ragas/eval_dataset.json) to reflect your new knowledge base questions and ground-truth answers. We recommend having at least 15-20 representative questions.

### 3. Adjust the Quality Threshold
* To tighten or loosen quality requirements, modify the default `--threshold` parameter inside [evaluate_rag.py](file:///c:/Users/lenovo/Desktop/Demo%20project%20Ragas/evaluate_rag.py).
