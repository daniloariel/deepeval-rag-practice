# Results

Saved runs of the evaluation suite with the Anthropic API: `claude-haiku-5-5` as the app model and `claude-sonnet-5-5` as the judge. Each run was executed once.

| File | What it is |
|---|---|
| `baseline_full_run.json` | Full suite on the working app: every question, answer, retrieved chunk, score and judge reason |
| `baseline_full_run.log` | Console output of that run |
| `bug_broken_retrieval.json` | The RAG tests (`test_rag.py`) with `bugs/broken-retrieval.patch` applied |
| `bug_broken_retrieval.log` | Console output of that run |

Readable summary of any file:

```bash
uv run python tools/show_results.py results/baseline_full_run.json
```

## Baseline results

Full suite: **98 passed, 12 failed, 2 expected failures, 16 min 49 s.** Judge cost: 0.80 USD.

The JSON file and `show_results.py` count 42 cases (30 passed, 12 failed): the plain-assert tests use no DeepEval metric and are not recorded there. All of them passed, apart from the 2 expected failures (the known retrieval gap), and every repeated critical case passed 5 of 5 runs.

| Metric | Average | Passed |
|---|---|---|
| Answer Relevancy | 1.00 | 31/31 |
| Faithfulness | 1.00 | 31/31 |
| Correctness | 0.87 | 30/31 |
| Contextual Relevancy | 0.53 | 19/31 |
| Contextual Recall | 0.98 | 30/31 |
| Expected Behavior | 0.97 | 11/11 |
| Non Advice | 1.00 | 6/6 |

All 12 failures are RAG cases, and they were left in on purpose:

| Golden | Failed metric | What happened | Verdict |
|---|---|---|---|
| 11 cases | Contextual Relevancy 0.22 to 0.40 | The retriever always returns 3 chunks. The one that answers is there, and the other two are off topic | Retriever noise: the answers are correct |
| `booking_confirmation_1` | Correctness 0.4, Contextual Recall 0.67, Contextual Relevancy 0.25 | The expected answer includes the phone number 555-0142, which is not in the section the golden was generated from | Golden defect |

## Run with the retrieval bug

`bugs/broken-retrieval.patch` removes `reverse=True` from the ranking sort in `rag_app/retriever.py`. The retriever then returns the three **least** relevant chunks. Nothing crashes, and the app still answers politely.

```bash
git apply bugs/broken-retrieval.patch
uv run deepeval test run tests/evals/test_rag.py -d failing
git apply -R bugs/broken-retrieval.patch     # undo
```

Result on the 31 RAG goldens: **all 31 fail.**

| Metric | Baseline | With the bug |
|---|---|---|
| Contextual Recall | 0.98 (30/31) | 0.00 (0/31) |
| Contextual Relevancy | 0.53 (19/31) | 0.00 (0/31) |
| Correctness | 0.87 (30/31) | 0.14 (0/31) |
| Answer Relevancy | 1.00 (31/31) | 0.99 (31/31) |
| Faithfulness | 1.00 (31/31) | 1.00 (31/31) |

- **The contextual metrics drop to 0.** No retrieved chunk supports the expected answer. They point straight at the retriever.
- **Correctness drops.** With useless context the app says it does not have the information.
- **Answer Relevancy and Faithfulness do not move.** A polite "I do not have that information" stays on topic and contradicts nothing. A suite with only these two would have missed the bug.
