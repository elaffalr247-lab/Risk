# Risk Management Assistant

Risk is a Python notebook prototype for structured incident reporting and policy-based question answering in Arabic and English. It validates mock incident records, simulates a route-risk lookup, and finds policy passages that an assistant can cite. It uses the fictional Darb Transit Authority dataset from SDAIA Academy’s AE-203 course.

The current entry point is a 37-cell notebook. The local runner executes the experiments in order and saves a notebook with their outputs. The upstream course also supplies a separate reference transit assistant and web-service starter.

## Run locally

For an existing setup, run `.venv/bin/python run_risk.py` from the project directory. Open `risk-executed.ipynb` to see each cell’s output.

For a fresh setup, clone this repository or choose **Code → Download ZIP** on GitHub. Open the project directory that contains `run_risk.py` and `Another_copy_of_risk.ipynb`. The verified environment used Python 3.12.13. The upstream lab package supports Python 3.11 through 3.13.

```bash
mkdir -p .local
git clone https://github.com/SDAIAAcademy/ae-203.git .local/ae-203-main
git -C .local/ae-203-main checkout --detach ba00f32aa651c0ed76e0c929ca916b63806a404f

python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'openai>=2.0' 'pydantic>=2.11' 'python-dotenv>=1.1' \
  'httpx>=0.28' 'numpy>=2.0' 'pandas>=2.2' 'rank-bm25>=0.2.2' \
  'tokenizers>=0.21' 'fastapi>=0.115' 'uvicorn>=0.34'
python run_risk.py
```

The setup commands fetch the upstream files and Python packages. After setup, the runner uses the scripted provider and requires no API credentials. Set `RISK_LABS_DIR` to an existing AE-203 `labs/` directory to reuse it. The local Python build needs SQLite FTS5 for the chunking demonstration.

| File or directory | Role |
| --- | --- |
| [Another_copy_of_risk.ipynb](Another_copy_of_risk.ipynb) | Original Colab notebook and source of the 37 exercises |
| [run_risk.py](run_risk.py) | Runs the notebook locally, skips its Colab setup blocks, and captures outputs |
| `risk-executed.ipynb` | Generated output with execution counts, tables, and local run metadata |
| `labs/darb.py` and `labs/data/` | Upstream corpus, fixtures, chunking, retrieval, and simulated transit services |
| `labs/llm.py` | Upstream model interface, scripted replies, token counting, and local API demonstration |
| `labs/wasil.py` | Upstream reference transit assistant and tool definitions |

### What the runner does

1. Resolves the upstream `labs/` directory, loads the notebook, and runs each cell in one shared Python namespace.
2. Skips the Colab-specific repository clone, directory change, and installation commands. The runner uses the prepared local dependencies instead.
3. Selects the rule-based scripted model. Cell 9 compares that provider with the same stand-in behind the lab’s FastAPI endpoint. The runner uses localhost HTTP when the port is available and an in-process request to the same app when the port is unavailable.
4. Saves printed output, errors, and displayed tables to `risk-executed.ipynb`. A cell exception stops the run and returns a nonzero exit status. Individual checks that print `FAIL` appear in the output even if the notebook finishes.

### Demo walkthrough

Run `python run_risk.py` from the prepared virtual environment. A complete run prints `Cell 37: completed` and writes `risk-executed.ipynb`. Open that file in a notebook viewer to show the following outputs.

1. **Cells 14 and 22–23.** Show the validated incident record and the simulated `B27` risk lookup. Compare the valid result with the invalid-route and timeout examples.
2. **Cells 30–33.** Explain how the search methods rank the expected policy section. Cell 32 reports **28 of 30** first-place matches for hybrid search. Cell 33 breaks the results down by language.
3. **Cells 34–37.** Show the evacuation question, the four retrieved passages, and why the scripted model returned `NOT_IN_CORPUS`. In cell 37, excluding P31 improves in-force citations from **27 of 30** to **28 of 30**.
4. **Cell 11 and the evaluation notes.** Explain that a complete execution can include failed behavioral checks. The prompt checks failed in the scripted run, and the results below report search and citation performance on synthetic fixtures.

## How the prototype works

| Cells | Area | What runs |
| --- | --- | --- |
| 1–13 | Model interface and operating assumptions | Token counting across language examples, API message and tool-call formats, a prompt comparison, and cost, latency, streaming, and retry demonstrations |
| 14–25 | Incident records and simulated tools | Pydantic validation, correction attempts, a human-queue example, status lookup, and a fixed-workflow versus tool-loop comparison |
| 26–33 | Policy search | Arabic normalization, document chunking, SQLite full-text search, and a benchmark of keyword, vector, and hybrid retrieval |
| 34–37 | Answers and citations | Prompt construction from retrieved passages, scripted answers, citation checks, and an evaluation with and without superseded policy P31 |

The API comparison in cells 6–8 reads sample Chat Completions, Responses, and Messages payloads. It inspects how each format represents tool names, arguments, stop conditions, and token usage.

### Incident validation and simulated route status

The incident record includes an optional route, optional date, a complaint type, and a required `risk_detected` boolean. Route codes follow patterns such as `M1` or `B27`. Pydantic generates a JSON Schema and validates the sample records against it. The repair example applies two predefined corrections to an invalid record, and a separate example illustrates the path to a human-review queue.

Cell 14 produces the following sample record.

```json
{
  "route": "B27",
  "date": "2026-11-25",
  "complaint_type": "fire",
  "risk_detected": true
}
```

The notebook’s `get_risk_status` tool validates a route and date and returns a simulated risk response. For route `B27` on `2026-11-14`, it returns `high risk` with risk type `flood`. Other inputs demonstrate invalid arguments, an unknown route, and a simulated timeout. The ticket identifier and model-call counts shown in the workflow example are supplied fixtures.

```mermaid
flowchart TD
    Record["Sample incident record"] --> Validate{"Schema valid?"}
    Validate -->|Yes| Saved["Validated incident fields"]
    Validate -->|No| Attempts{"Repair attempts remaining?"}
    Attempts -->|Yes| Repair["Apply example correction"]
    Repair --> Validate
    Attempts -->|No| Queue["Human-review queue example"]
    Lookup["Route and date example"] --> Tool["Validate tool arguments"]
    Tool --> Status["Simulated risk status or error"]
```

### Policy retrieval and answer generation

The course corpus contains 60 policy IDs, each with an Arabic and English page. The run produced 272 section chunks from 120 pages. The notebook also compared 163 fixed windows of 300 characters with 50-character overlap. Each section chunk keeps its policy reference, language, and status so that the answer stage can cite and check it.

1. Normalize Arabic letter variants and digits and remove diacritics and elongation marks. For the indexed search paths, tokenize the resulting text and remove common stop words.
2. Rank section chunks with BM25 keyword matching and with cosine similarity over 3- to 5-character n-gram vectors weighted by term frequency–inverse document frequency (TF-IDF).
3. Combine the top 20 candidates from each ranking using reciprocal rank fusion (RRF). The earlier SQLite FTS5 exercise compares the two chunking strategies independently.
4. Insert the top four fused passages into the answer prompt with their references. The scripted model selects a passage from token overlap or returns `NOT_IN_CORPUS`. The notebook extracts bracketed references and checks them against the attached passages and corpus status.

```mermaid
flowchart TD
    Corpus["Bilingual policy pages"] --> Chunks["Section chunks with IDs and status"]
    Query["User question"] --> Match["Normalize search input"]
    Chunks --> BM["BM25 keyword ranking"]
    Chunks --> Vec["Character-vector ranking"]
    Match --> BM
    Match --> Vec
    BM --> Fuse["Reciprocal rank fusion"]
    Vec --> Fuse
    Fuse --> Prompt["Four referenced passages in prompt"]
    Prompt --> Reply{"Scripted reply"}
    Reply -->|Answer| Check["Extract and check citations"]
    Reply -->|Insufficient overlap| Abstain["Return NOT_IN_CORPUS"]
```

### Upstream reference assistant

`Wasil.answer()` in the upstream package shows how the individual lab techniques can be combined. It masks personal-data patterns, flags instruction-like text, and routes an input to policy retrieval or complaint handling. For policy questions, it filters superseded and flagged passages, applies a minimum keyword score, and checks that the reply cites only the supplied passages. For complaints, it validates extraction, passes repeated failures to an in-memory human queue, and calls typed trip-status and ticket tools when appropriate. It checks the resulting text and logs masked input.

Risk uses `wasil.TOOLS` in its token-budget example. Its notebook evaluates its own answer and incident examples separately from `Wasil.answer()`. The upstream web-service starter provides `/health` and `/ask`. Risk currently runs as a notebook, and the endpoint exercised in cell 9 is the scripted model interface. [Upstream starter and documentation](https://github.com/SDAIAAcademy/ae-203/tree/ba00f32aa651c0ed76e0c929ca916b63806a404f/labs/capstone)

## Evaluation

### Model training and metric scope

The released Risk notebook contains no model-training or fine-tuning step, trained model weights, training logs, or train/validation/test split. The local runner selects a rule-based provider supplied by AE-203. The notebook builds search indexes from the policy corpus, including keyword statistics and character-vector weights.

**Training accuracy is unavailable for this release.** Hit@1, Hit@5, and MRR measure policy retrieval on the labeled questions. The citation checks measure the scripted replies on the same set. The separate 92.5% field-accuracy example uses handcrafted records to illustrate schema evaluation.

### Measured local results

All 37 cells finished without runtime errors with Python 3.12.13 and the scripted provider. The retrieval and citation experiments used 30 labeled, answerable questions from the synthetic corpus, including 20 English and 10 Arabic questions. The benchmark matches policy section IDs across language versions.

**Hit@1** measures whether the labeled section ranks first. **Hit@5** measures whether it appears in the first five results. **Mean reciprocal rank (MRR)** averages the reciprocal rank of the first match and assigns zero when the section is missing from the returned results.

![Hit at rank one and rank five for four retrieval methods](docs/retrieval-results.svg)

| Retrieval method | Hit@1 | Hit@5 | MRR |
| --- | ---: | ---: | ---: |
| First chunks in corpus order | 3/30 (10%) | 4/30 (13%) | 0.11 |
| BM25 | 27/30 (90%) | 29/30 (97%) | 0.92 |
| Character vectors | 27/30 (90%) | 29/30 (97%) | 0.93 |
| Hybrid | 28/30 (93%) | 29/30 (97%) | 0.94 |

Hybrid search found the expected section first on 19 of 20 English questions and 9 of 10 Arabic questions. Character vectors scored 17 of 20 in English and 10 of 10 in Arabic on this sample.

![Citation checks with and without superseded policy P31](docs/citation-results.svg)

| Citation check | P31 included | P31 excluded |
| --- | ---: | ---: |
| Reply included a citation | 28/30 | 28/30 |
| Every citation existed in the corpus | 28/30 | 28/30 |
| Every citation was supplied to the model | 28/30 | 28/30 |
| Every citation referenced an in-force section | 27/30 | 28/30 |
| The answer and a cited passage contained the expected phrase | 22/30 | 22/30 |
| Reply cited the labeled section | 26/30 | 26/30 |

Removing superseded policy P31 increased the in-force citation count by one. The phrase-based check only tests for a known string in the answer and a cited passage. It does not establish that every claim is supported. The experiment used answerable questions and did not measure performance on the separate unanswerable set.

For the example question **مالاجراءات التي نتبعها عند الاخلاء؟**, the four retrieved passages were unrelated to evacuation. The scripted model returned `NOT_IN_CORPUS` with zero citations. The standalone prompt comparison also recorded four failures. The identity test compares a mixed-case expected string against a lowercased reply, and the scripted model returned generic responses to the risk prompts.

### Illustrative notebook outputs

| Exercise | Output | How it was produced |
| --- | --- | --- |
| Schema validity and field accuracy | 50 of 50 records valid and 92.5% field accuracy | Calculated from handcrafted records that vary the complaint type while keeping the other fields fixed |
| Repair target | 80% before repair and 98% after repair | Calculated from preset counts of 40 valid records and nine repairs out of 50 |
| Fixed workflow and tool loop | 14 versus 33 calls and 5,974 versus 24,569 tokens | Printed from predefined aggregates for ten example cases |
| Daily cost | 0.032 and 1.044 cost units per 500 requests | Modeled from 396 estimated input tokens, 60 assumed output tokens, and the notebook’s example prices per million tokens |
| Response time and traffic | 1.43 seconds per response and 75 requests in the peak hour | Modeled from the notebook’s assumed model speed, traffic, and peak share |

The scripted run used a character-based token estimate because the reference tokenizer was unavailable offline. The cost and latency figures are scenario estimates. The corpus and all incident and status examples are synthetic. The current results describe the prototype’s behavior on those inputs.

## Data and attribution

The notebook uses the AE-203 lab helpers and synthetic data from SDAIA Academy’s *Building Applications on Language Models*. The run used the policy pages, a modeled rider-message fixture, API response examples, and the labeled answerable questions. See the [pinned upstream files](https://github.com/SDAIAAcademy/ae-203/tree/ba00f32aa651c0ed76e0c929ca916b63806a404f/labs).
