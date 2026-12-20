# PatchProof AI
## RAG-driven code repair verification agent

**Mastering Agentic AI, Week 2 — Track 2: LangChain + LangGraph + tool calling.**

My RAG application helps AI/ML engineers and software developers investigate failed unit tests and verify reviewed code fixes using 31 original synthetic engineering knowledge sections, ten Python fault fixtures and 17 reviewed patch cards. It produces an auditable test report and diff in Streamlit. A target is 95% human-audited claim faithfulness and at least 90% verified repair rate on independently authored, expanded cases; the included tests do not establish these as production outcomes.

### Why it is different
An ordinary coding assistant suggests a patch. PatchProof reproduces the failure, retrieves relevant patch cards, applies a reviewed candidate in a temporary copy, runs the **entire real unit test suite**, rejects a failing candidate and retries another. It stops on an already healthy fixture or when no candidate passes. No source fixture or test is edited.

### Run on Windows
Extract the ZIP and open PatchProof_AI in VS Code. In PowerShell (Python 3.12 tested):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
If PowerShell activation is blocked, use `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m streamlit run app.py`. Default TF-IDF lexical vectors + BM25 work without an API key.

### Full neural retrieval and optional LLM ranking
```powershell
python -m pip install -r requirements-semantic.txt
```
Choose semantic in the sidebar. This downloads all-MiniLM-L6-v2 on first use.

Choose a model from https://openrouter.ai/models and configure:
```powershell
$env:OPENROUTER_API_KEY = "your-api-key"
$env:OPENROUTER_MODEL = "selected-chat-model-slug"
python -m streamlit run app.py
```
Enable Use OpenRouter to rank reviewed patches. Optional hosted semantic embeddings: set OPENROUTER_EMBEDDING_MODEL and choose openrouter. Model receives fictional bug evidence and candidate notes; it can pick only a retrieved allowlisted patch ID. Invalid output falls back to the hybrid ranking. It never writes executable source, invokes arbitrary shell commands or changes tests. Hosted calls may use credits; never send confidential code. Optional live and neural modes were implemented but not exercised in the reported offline run.

### Demo
1. Select "Case-insensitive prefix search" and click Reproduce, retrieve and test fixes.
2. Baseline fails. First candidate (return all results) passes two of four tests but fails regressions, so the temporary copy is discarded.
3. A second retrieved candidate casefolds both strings while preserving the filter. All four tests pass. Inspect its actual unified diff and test results.
4. Select CSV quoted field encoding. The only reviewed candidate is incomplete; the workflow escalates UNRESOLVED rather than invent a fix.
5. Select Healthy case normalization. All original tests pass and no code change occurs.
6. Download the verified patch proposal; human review is required before using any patch outside the toy lab.

### Architecture
```mermaid
flowchart TD
  A[Symptom / bundled fixture] --> B[Reproduce original tests]
  B --> C{All tests pass?}
  C -->|Yes| D[No change needed]
  C -->|No| E[Retrieve knowledge and reviewed patch cards]
  E --> F[Rank candidate]
  F --> G[Patch disposable copy and run all unit tests]
  G --> H{Full suite passed?}
  H -->|Yes| I[Verified diff and test report]
  H -->|No, candidates remain| E
  H -->|No, exhausted| J[Escalate unresolved]
```
Only trusted bundled fixtures and reviewed patch cards are executable. Temporary copies, isolated Python flags and a timeout are not a hardened OS sandbox; do not execute third-party or untrusted code through this prototype. No live repository connection, CI write or deployment action is performed.

### Evaluation
```powershell
python -m pytest -q
python evaluate.py
# optional configured model:
python evaluate.py --embedding semantic --llm
```
pytest.ini restricts framework test discovery to tests/ because fixture tests are intentionally failing. The benchmark has 15 repair investigations across ten distinct fixtures, including repeated variations of symptoms, unresolved and already healthy cases. It compares first candidate acceptance with iterative test-verified repair, tests exact disposition and patch agreement, and compares dense and hybrid target recall. Results are in reports/. They reflect authored toy defects and tests, not arbitrary code repair capability.

### Source layout
- app.py: Streamlit UI and verified diff download.
- patchproof/retrieval.py: LangChain documents, chunking, vector index, BM25, rank fusion and candidate metadata filter.
- patchproof/tools.py: LangChain tools for baseline test execution and reviewed patch application.
- patchproof/workflow.py: LangGraph baseline, retrieval, ranking, test loop and escalation.
- data/build_demo.py: regenerate trusted fixtures and knowledge (overwrites only bundled demo files).
- data/cases.json, data/patch_cards.json, data/knowledge.json: labeled fixture metadata and repair evidence.
- fixtures/: original bug source and full regression tests.
- tests/: functional regression tests of the agent itself.
- data/evaluation.json and evaluate.py: benchmark cases and test-driven evaluation.
- reports/: actual offline output.
- docs/: course document and five-minute demo script.

### Extend to enterprise
Use authorized GitHub PRs, code search and runbooks, trace logs, CI checks, secured isolated runner, constrained edit operations, independent tests, static analysis, code review and human approval. A production implementation needs an OS-level sandbox, resource quotas, disabled secrets/network, dependency audit and repository access controls. This prototype deliberately restricts patches to known-reviewed alternatives; it is not an arbitrary LLM code-generation engine.
