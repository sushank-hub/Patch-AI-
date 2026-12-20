# PatchProof AI — Week 2 project documentation

## Problem
AI-generated code may look plausible but fail the actual software contract. PatchProof combines RAG retrieval with test execution to make candidate patch decisions evidence-backed. It executes trusted toy repository fixtures and reviewed patch-cards only. The test suite runs before and after every candidate; original code is unchanged.

## RAG framework
| Field | Decision |
|---|---|
| Use case | Software engineers diagnose failed tests, retrieve reviewed fix alternatives, verify them and obtain a diff and test report in Streamlit. |
| Corpus | 31 original English engineering knowledge sections: fixture contracts, 17 reviewed patch cards, four repair policies; 10 Python fixtures with real unit tests. |
| Ingestion + cleaning | Structured JSON and reviewed source IDs, fixture metadata, candidate IDs and active status. The candidate tool accepts only enumerated fixture and patch IDs. |
| Freshness | Rebuild the index after authorized local changes; a production system would version code, contracts and test artifacts by commit. |
| Chunking/embeddings | Recursive character splitter 430 characters/70 overlap; TF-IDF lexical vectors offline, optional all-MiniLM-L6-v2 local neural or OpenRouter hosted semantic embeddings. |
| Retrieval | LangChain InMemoryVectorStore + BM25, reciprocal rank fusion and overlap rerank. Query uses language symptom, fixture title and latest real test trace. Fixture metadata scopes candidate search. Re-retrieve after a failure. |
| Orchestration | LangGraph reproduces tests, stops if healthy, ranks matching candidate cards, runs full unit tests in fresh copies, rejects failures, retries up to a bounded limit and accepts or escalates. |
| Optional model | LangChain ChatPromptTemplate with exact allowed candidate IDs and test evidence. OpenRouter chooses an ID only; invalid rankings use the deterministic order. |
| Verification | Real Python unit test output; full suite pass required. The diff is a proposal only and tests are never changed. |
| Refusal | Reject unknown fixture, no repair for healthy baseline, escalate if no reviewed candidate passes. Avoid unsafe arbitrary code execution. |
| Goals | 95% human-reviewed evidence faithfulness, at least 90% verified fixes on independent extended cases; target metrics not production claims. |

## Iterations
1. Retrieved code-fix alternatives and implemented bounded exact-text patch operations. Cards intentionally include incomplete alternatives.
2. Added fixed LangChain test tools and a true subprocess unit test runner with timeout, controlled arguments and temporary copies.
3. Added LangGraph conditional loop to test every candidate against the full suite. A return-all workaround can pass the first search symptom but fails other tests; a second casefold patch passes all bundled tests.
4. Added refusal/escalation and healthy-run handling. The CSV case has no reviewed complete candidate; it remains unresolved.
5. Added optional model ranking, source references and diff report; fallback remains safe if model IDs are invalid.
6. Evaluated 15 investigations across 10 distinct fixtures and compared first-candidate success with iterative verification, source hit rate and exact disposition. Executed independent functional tests verifying original fixture/test hashes unchanged.

## Evaluation limits
Fixtures and patch cards were authored together and deliberately seeded; passing a known finite suite does not prove semantic correctness or broad code repair. There are 15 benchmark investigations on 10 distinct fixtures, not 15 independent repositories. Optional neural embeddings and OpenRouter were not live-tested. A temporary directory is not a secure operating-system sandbox. No unrestricted AI-generated code is executed. For real applications add a secured isolated worker and independent tests, code review, continuous monitoring, authorized access, and release controls.

## Submission
Copy to Google Docs and add your own implementation notes and screenshots. Upload code and synthetic fixtures to GitHub, run optional live evaluation if credits permit, add true observed results, record a <=5 minute demo and submit the Week 2 form. Explain what AI coding assistance was used and what you personally ran/reviewed.
