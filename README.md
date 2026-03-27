# Transaction enrichment with CrewAI

A small Python pipeline that takes credit-card-style statement data (`transaction.json`), runs three specialized **CrewAI** agents in sequence—**clean** raw descriptors, **clarify** merchants with optional web search, and **categorize** each line—and writes a merged JSON file with labels for every `spend_line_item`.

## What it does

| Agent | Responsibility |
|--------|----------------|
| **Data cleaning** | Normalizes each `spend_description` (spacing, obvious noise, common abbreviations) without inventing a different merchant. |
| **Data clarity** | Extracts merchant name, city, state, and a short `merchant_details` summary; uses **Serper** web search when `SERPER_API_KEY` is configured. |
| **Data categorization** | Assigns one primary category (and optional subcategory) per line, driven mainly by the clarity output; amount and date are used only as weak tie-breakers. |

The final file preserves all original top-level fields and each original spend row, and appends enrichment fields (see [Output format](#output-format)).

## Architecture

```mermaid
flowchart LR
  subgraph io [Files]
    IN[transaction.json]
    OUT[enriched_transaction.json]
  end
  subgraph run [enrich.py]
    MAIN[main loads spend_line_items]
    CREW[run_crew sequential tasks]
    MERGE[merge_enriched by line_index]
  end
  subgraph tasks [Crew tasks]
    T1[task_clean]
    T2[task_clarity]
    T3[task_categorize]
    T1 --> T2 --> T3
  end
  IN --> MAIN --> CREW
  CREW --> T1
  T3 --> MERGE
  MAIN --> MERGE
  MERGE --> OUT
```

Structured outputs are validated with **Pydantic** models in [`models.py`](models.py) via CrewAI’s `Task(output_json=...)`. After `crew.kickoff()`, results are parsed with [`parse_task_model`](enrich.py) (supports `pydantic`, `json_dict`, or fenced raw JSON).

## Requirements

- **Python 3.11+** recommended (3.13 used in development).
- An **LLM API** compatible with CrewAI’s defaults—typically **`OPENAI_API_KEY`** for OpenAI models.
- Optional but strongly recommended: **`SERPER_API_KEY`** from [Serper](https://serper.dev) so the clarity agent can search the web for ambiguous merchants.

## Setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set at least `OPENAI_API_KEY`. Add `SERPER_API_KEY` for search-backed merchant research.

## Usage

```bash
python enrich.py
```

Common options:

| Option | Description |
|--------|--------------|
| `-i PATH` / `--input` | Input JSON (default: `transaction.json` next to the script). |
| `-o PATH` / `--output` | Output JSON (default: `enriched_transaction.json`). |
| `-q` / `--quiet` | Less verbose Crew logging. |

Example:

```bash
python enrich.py -i transaction.json -o enriched_transaction.json
```

## Input format

The input file is a JSON object with:

- **Statement metadata** (optional for the pipeline, copied through): e.g. `issuer_name`, `customer_name`, `customer_address`, `payment_info`.
- **`spend_line_items`**: array of objects, each with at least:
  - `spend_date` (ISO-8601 string)
  - `spend_description` (raw card descriptor)
  - `amount` (number)

See [`transaction.json`](transaction.json) for a full sample.

## Output format

The output mirrors the input structure. Each element of `spend_line_items` keeps the original keys and adds:

| Field | Description |
|--------|-------------|
| `cleaned_description` | Normalized descriptor from the cleaning agent. |
| `merchant` | Canonical or best-fit merchant name. |
| `location_city` | City if inferred, else `null`. |
| `location_state` | US state abbreviation if applicable, else `null`. |
| `merchant_details` | Short factual summary (1–3 sentences when search is used). |
| `merchant_category_hint` | Optional hint from the clarity step. |
| `category` | One allowed primary category (see below). |
| `subcategory` | Optional finer label (e.g. `streaming`, `pizza`). |
| `categorization_rationale` | One-line explanation for the category. |

If the model returns a `category` not in the allow-list, it is **coerced to `other`** and a warning is logged.

## Allowed categories

The categorizer must choose one of:

`online_subscription`, `groceries`, `food_and_beverages`, `gas_station`, `utilities_telecom`, `auto_dealer`, `auto_service`, `pharmacy`, `retail_general`, `shipping_postal`, `education`, `travel`, `home_services`, `insurance_security`, `digital_goods`, `other`

Definitions are guided by the task prompts in [`enrich.py`](enrich.py) (e.g. streaming → `online_subscription`, supermarkets → `groceries`, restaurants → `food_and_beverages`).

## Project layout

| Path | Role |
|------|------|
| [`enrich.py`](enrich.py) | CLI, agent/task definitions, Serper wiring, merge logic. |
| [`models.py`](models.py) | Pydantic schemas for each task’s JSON output. |
| [`transaction.json`](transaction.json) | Example input. |
| [`requirements.txt`](requirements.txt) | Python dependencies. |
| [`.env.example`](.env.example) | Environment variable template. |
| `.gitignore` | Ignores `.venv`, `.env`, `__pycache__`, default output JSON, etc. |

## Configuration notes

- **LLM provider**: This repo does not hard-code a model name; CrewAI uses your environment and installed provider configuration. If you use a non-OpenAI provider, follow [CrewAI LLM documentation](https://docs.crewai.com) for the correct env vars and model strings.
- **Search without Serper**: If `SERPER_API_KEY` is unset, the clarity agent still runs but without the search tool (`max_iter` is lower). Merchant details may be thinner for obscure descriptors.
- **Cost and latency**: One crew run issues many LLM calls; the clarity step may call Serper multiple times. For large statements, consider batching or extending the script to chunk `spend_line_items`.

## Troubleshooting

| Symptom | Likely cause |
|---------|----------------|
| `RuntimeError` from `parse_task_model` | Task produced no output or empty raw JSON; check API keys, model errors, or rate limits. |
| `ValueError` from `merge_enriched` | Mismatch in number of lines or missing `line_index` values in agent outputs; rerun or inspect intermediate Crew logs. |
| Categories always `other` | Model drift or typos in category strings; confirm allow-list in [`enrich.py`](enrich.py). |
| Weak merchant resolution | Set `SERPER_API_KEY` and rerun. |

## License

No license file is included in this repository; add one if you distribute the code.
