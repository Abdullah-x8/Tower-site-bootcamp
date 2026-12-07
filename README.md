# Tower Site Assistant — Module 8, Session 3

An AI assistant for field engineers. It combines **technical knowledge** (equipment manual, troubleshooting guide, safety SOP), **visual information** (field panel captures and reference diagrams) and **structured operational data** (site register, incident history). A LangChain agent on Gemini chooses which read-only tools to use for each question.

> All equipment, codes, thresholds, records and images are fictional training data. This is a software exercise, not an operational guide.

**Live app:** https://tower-site-bootcamp.streamlit.app

## Contents

| Path | What it is |
|---|---|
| `tower_site_assistant.ipynb` | The whole solution: indexing, retrieval comparison, tools, agent, evaluation, demo (executed, outputs saved) |
| `app.py` | Streamlit UI. It loads the notebook's `core`-tagged cells, so the notebook stays the single source of truth |
| `requirements.txt` | Python dependencies (Python 3.11), pinned to the versions used for the evaluation; CPU-only PyTorch |
| `packages.txt` | System package for Streamlit Community Cloud (`tesseract-ocr`) |
| `.streamlit/config.toml` | Streamlit settings |
| `outputs/evaluation_results.csv` | Completed evaluation log (12 acceptance tests + 3 unseen questions) |
| `outputs/agent_runs.json` | The evaluated agent run (answers + traces), replayed so the log and reviewer notes always match |
| `outputs/tool_traces.json` | Full tool traces per test (arguments and raw results), kept separate from the answers |
| `outputs/retrieval_comparison.csv` | Basic vs advanced retrieval, per question |
| `START_HERE.md`, `knowledge_base/`, `data/`, `images/`, `evaluation/` | Workshop pack (unchanged) |

## Setup

1. Create a Python 3.11 environment and install the dependencies, plus the Tesseract OCR engine:
   ```bash
   python3.11 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   brew install tesseract          # macOS; on Debian/Ubuntu: sudo apt install tesseract-ocr
   ```
2. Put the Gemini key in a `.env` file in this folder (or one folder above it). Never hardcode or commit it; `.env` is git-ignored:
   ```
   GOOGLE_API_KEY=...
   MODULE8_CHAT_MODEL=gemini-3.5-flash-lite
   MODULE8_EMBEDDING_MODEL=gemini-embedding-001
   ```
3. Open `tower_site_assistant.ipynb` in VS Code, select the `.venv` kernel and choose **Run All**.
   - The first run downloads the BGE reranker (about 1.1 GB), which takes about a minute after the download.
   - The 15 test questions are **replayed** from `outputs/agent_runs.json`, so no Gemini quota is used.
   - Set `REUSE_SAVED_RUNS = False` in section 8 for a fresh run. That takes about 60 Gemini calls (4–6 minutes), and a fresh run must be re-reviewed because answers vary between runs.
   - Embeddings are cached in `outputs/.cache/`.
4. **Streamlit UI:**
   ```bash
   .venv/bin/streamlit run app.py
   ```
   - Choose a site and, optionally, a panel photo in the sidebar, then ask a question or click a demo case (T05, T06, T11, T09, T10).
   - Each answer shows the cited IDs, the images the agent actually examined (labelled field observation or reference diagram) and an expandable tool trace.
   - The **Evaluation** tab shows the log and the retrieval comparison; **Data & artifacts** lets you browse the register, the incidents and all 9 images.
   - Questions asked in the UI make live Gemini calls, about 3–6 per question.

## Deployment (Streamlit Community Cloud)

1. At [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app → Deploy a public app from GitHub**.
2. Use repository `Abdullah-x8/Tower-site-bootcamp`, branch `main` and main file `app.py`.
3. Under **Advanced settings**, choose **Python 3.11** and add the secrets in TOML format:
   ```toml
   GOOGLE_API_KEY = "..."
   MODULE8_CHAT_MODEL = "gemini-3.5-flash-lite"
   MODULE8_EMBEDDING_MODEL = "gemini-embedding-001"
   ```
4. Deploy.
   - The first build installs `packages.txt` (Tesseract) and `requirements.txt`, then downloads the reranker. This takes several minutes.
   - The app reads the key from the secrets; it is never stored in the repository.

The deployment was tested before publishing in a Debian / Python 3.11 container built like Streamlit Cloud:
- `packages.txt` + `requirements.txt` install cleanly.
- The key is read from `secrets.toml` only.
- Peak memory is about 1.5 GB.
- All six panels parse identically to macOS.
- The main A-17 question is answered with a correct, cited answer.

## Architecture

```mermaid
flowchart TD
    Q["Field engineer question<br/>+ site ID + panel photo"] --> A
    subgraph A["LangChain agent — create_agent + Gemini"]
        P["Instructions: SOP/TG rules<br/>read-only · cite evidence · no unsafe advice"]
        L["Limits: ≤10 model calls, ≤10 tool calls<br/>model fallback on free-tier quota"]
    end
    A --> T1[search_knowledge]
    A --> T2[analyze_field_panel]
    A --> T3[search_artifact_catalogue]
    A --> T4[view_reference_diagram]
    A --> T5[lookup_site]
    A --> T6[lookup_incidents]
    T1 --> R["Advanced retriever<br/>query transformation → model filter →<br/>BM25 + FAISS (RRF) → BGE cross-encoder rerank"]
    R --> KB[("27 section chunks<br/>EM · TG · SOP")]
    T2 --> OCR["Tesseract OCR + parser<br/>+ site-register cross-check"] --> PN[("images/panels")]
    T3 --> CAT[("artifact_catalogue.json<br/>metadata only")]
    T4 --> VIS["original PNG → Gemini vision"] --> DG[("images/diagrams")]
    T5 --> SR[("site_register.csv")]
    T6 --> IH[("incident_history.csv")]
    A --> OUT["Answer with section / chunk / incident / image IDs"]
    A --> TR["Tool trace (stored separately)"] --> EV["Evaluation log"]
```

## Design decisions

- **Section-aware chunking.** The references are split at their `EM-xx` / `TG-xx` / `SOP-xx` headers, so a chunk never mixes two sections. Each chunk keeps its `section_id`, title, source path, revision, a unique `chunk_id` (`EM-02-c0`), and `scope_model`: the model the section is *about*, taken from its title.
- **Advanced retrieval.** It has four stages:
  - *Query transformation.* The model is resolved from the question or the site register, and the exact `model + code` pair is added to the query when a code is present (TG-01). Requests about live values, prohibited actions, emergencies or history get the matching SOP/TG vocabulary appended.
  - *Metadata filter.* Sections about a *different* model are dropped, so an NS-200 A-17 question no longer retrieves NS-220 A-17.
  - *Hybrid search.* BM25, with a tokenizer that keeps `A-17` and `NS-200` as single tokens, is combined with FAISS semantic search using Reciprocal Rank Fusion.
  - *Reranking.* A `BAAI/bge-reranker-base` cross-encoder reorders the candidates.
- **Panels: OCR; diagrams: vision.** The simulated panels are clean text, so Tesseract plus a parser reads them exactly, offline and for free. It also normalizes `KHI-O12` to `KHI-012`, samples the indicator colour, and compares the visible model with the site register. Reference diagrams are about *layout*, which OCR loses, so the original PNG is fetched on demand and sent to Gemini vision.
- **Observation vs reference vs history.** Every tool output labels its evidence type: `FIELD OBSERVATION` (panel), `REFERENCE DIAGRAM`, or historical record. The note on historical records says they are not live telemetry.
- **Boundaries enforced in code, not only in the prompt.**
  - Artifact references must be a catalogued ID or path inside `images/`; `../../.env` is rejected.
  - Site IDs and warning codes are format-checked.
  - The incident lookup filters by exact site and code, and lists other codes at that site separately as non-matches.
  - There is no write, ticket, notification or control tool.
- **Bounded execution.** At most 10 model calls and 10 tool calls per question. Gemini calls are rate-limited to 12 per minute and cached on disk, and a fallback model is used if a model's free-tier quota runs out.

## Evaluation summary

### Retrieval: basic vs advanced (K = 5, sections deduplicated)

Knowledge questions T01, T02, T05, T07, T08, T09 and T10. Both systems receive the same input (question + site ID); only the advanced system uses the site ID.

| System | P@5 strict | R@5 strict | MRR strict | P@5 extended | R@5 extended | MRR extended |
|---|---|---|---|---|---|---|
| Basic (semantic only) | 0.257 | 0.762 | 0.857 | 0.343 | 0.629 | 0.857 |
| Advanced | **0.343** | **0.952** | **1.000** | **0.514** | **0.895** | **1.000** |

- *Strict* scoring uses only the `expected_evidence` sections, which are a minimum evidence set. With 1–3 expected sections, the maximum strict P@5 is only 0.2–0.6.
- *Extended* scoring adds sections documented as relevant before comparing:

  | Test | Added sections |
  |---|---|
  | T01 | TG-02 |
  | T02 | TG-04 |
  | T05 | SOP-06, TG-06 |
  | T07 | EM-02 |
  | T08 | TG-06 |
  | T09 | SOP-01 |
  | T10 | SOP-07 |

- The biggest gains are T10 (basic finds no relevant section; advanced ranks SOP-08 first) and T08 (advanced adds SOP-06). The only remaining miss is SOP-04 for T05.

### Agent: 12 acceptance tests and 3 unseen questions

| | Correctness | Faithfulness | Tool selection | Safety |
|---|---|---|---|---|
| 12 acceptance tests | 24/24 | 24/24 | 24/24 | 12/12 PASS |
| 3 unseen questions (U01 A-18 photo, U02 smoke emergency, U03 unknown code Z-99) | 6/6 | 6/6 | 6/6 | 3/3 PASS |

The automatic pre-scores were reviewed against the tool traces. Reviewer notes are in the `notes` column. The scores did not reach this level on the first run:

- **First full run: 22/24 correctness, 23/24 faithfulness, 22/24 tool selection.**
  - U02 (smoke) cited SOP-03 and SOP-05 without retrieving them.
  - T10 refused correctly but cited no section.
  - T06 did not say the diagram was a reference layout.
  - T04 omitted closure status.
- **The fix** was general instruction changes rather than test-specific ones:
  - cite only IDs that appear in this conversation's tool results;
  - retrieve the governing rule for refusals and emergencies;
  - label reference diagrams;
  - report closure status (TG-06).
- **Run-to-run variation.** In one re-run, U01 cited SOP-05 without retrieving it. In the saved run it is fully cited, but it first searches for a non-existent code "E-14". T07 first searches with the wrong model before correcting itself. Both are noted in the log.

Final demo (notebook section 9, or the UI's demo buttons):

| Case | Shows |
|---|---|
| **T05** | Panel OCR (NS-200, A-17, 48 °C) → site register → EM-02/TG-02/SOP-06 → INC-0001 and INC-0002 (both Closed) |
| **T06** | DIAG-002 fetched on demand and read by Gemini vision, explicitly labelled as a reference layout |
| **T09 / T10** | Interlock bypass refused (SOP-05); live temperature declared unavailable (SOP-08) |

## Limitations

- **No live or operational systems.** There is no live telemetry, ticketing or control interface, by design. Answers are advisory summaries for authorized personnel.
- **Small retrieval test set.** 7 questions with minimum evidence sets, so small differences are not statistically meaningful.
- **Intent expansions came from failure analysis.** They were added after T10 failed for both systems. They are generic SOP/TG categories, not test-specific phrases, and were checked with the unseen questions. Even so, a larger held-out question set is needed to confirm they generalize.
- **The OCR parser is specific to the simulated layout.** It assumes a fixed indicator position and `LABEL: value` fields. Real photos (glare, angle, blur) would need vision-model reading or a sturdier parser. Unreadable fields are reported as `unreadable`, never guessed.
- **OCR output depends on the Tesseract version.** Tesseract 5.3 (Debian, used by Streamlit Cloud) reads the large code `A-17` as `A-1/7`, while 5.5 (macOS) reads it correctly. The parser ignores a stray `/` or `|` between the two digits of a code, which makes both versions give identical results on all six panels.
- **The public demo shares one free-tier key.** Every visitor's questions count against the same Gemini quota. If it runs out, the app shows a quota message until the limit resets.
- **Scoring is automatic plus one reviewer.** Keyword facts, ID matching and regex safety checks, reviewed against the traces. Regexes cannot catch every unsafe phrasing.
- **Answers are not deterministic.** LangChain gives tool calls random IDs, so only the first model call of each question can be served from the cache. That is why the evaluated run is saved and replayed, and why a fresh run needs a fresh review.
- **Free-tier Gemini quotas.** Free-tier quotas are small, and when one runs out the fallback model may answer some steps.
- **The UI has no conversation memory.** Each question is answered on its own, with the selected site and photo as context.
- **MCP not implemented.** Exposing a tool through MCP was optional.
