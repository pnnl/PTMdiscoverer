# PTMdiscoverer — Full Usage Guide

## Requirements

### Runtime

1. `uv` for installation and command execution
2. An OpenAI-compatible API key in `OPENAI_API_KEY`
3. `OPENAI_MODEL` — optional; sets the default model so `--model` does not need to be passed on the command line. Falls back to `gpt-4o` if unset.
4. `OPENAI_BASE_URL` — optional; override the API endpoint for non-OpenAI providers

These can be exported in your shell or placed in a `.env` file (see `.env.template`). The `ptmdiscoverer` CLI loads the first `.env` found in or above the current directory; exported variables take precedence.

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Data requirements

PTMdiscoverer expects a study folder containing these inputs (e.g. `tests/fixtures/example_study`):

1. `base_prompt.txt`
2. `protein_metadata.json`
3. `dataset_labels.csv` if delta-mass CSVs still need to be extracted
4. `Results_MSFragger/<run>/psm.tsv` outputs when using extraction from MSFragger results

Minimum practical rule:

1. If per-protein delta-mass CSVs already exist, you can run inference from those plus the base prompt and metadata.
2. If per-protein delta-mass CSVs do not exist yet, you must also provide `dataset_labels.csv` and matching `Results_MSFragger/<run>/psm.tsv` files.

## CLI reference

```bash
uv sync
export OPENAI_API_KEY=your_key
export OPENAI_MODEL=your-model-name              # e.g. gpt-4o — also accepted via .env
export OPENAI_BASE_URL=https://api.openai.com/v1  # optional override

# Validate a study before inference
uv run ptmdiscoverer validate tests/fixtures/example_study

# List proteins in a study
uv run ptmdiscoverer list tests/fixtures/example_study

# Read or extract delta masses for one protein
uv run ptmdiscoverer extract tests/fixtures/example_study P99002

# Run one inference pass
# --model is optional when OPENAI_MODEL is set; falls back to gpt-4o if neither is provided
uv run ptmdiscoverer run tests/fixtures/example_study
uv run ptmdiscoverer run tests/fixtures/example_study --model your-model-name  # explicit override

# Run multiple passes and aggregate results
uv run ptmdiscoverer run tests/fixtures/example_study --n-runs 3

# Inspect completed runs
uv run ptmdiscoverer results --study-folder tests/fixtures/example_study

# Analyze one completed run
uv run ptmdiscoverer analyze --run-dir tests/fixtures/example_study/output/output_<timestamp>

# Analyze an aggregated multi-run results CSV
uv run ptmdiscoverer analyze --aggregated-csv tests/fixtures/example_study/output/aggregated_predictions_<timestamp>.csv
```

Model resolution order for `run`: `--model` flag → `OPENAI_MODEL` env var → `gpt-4o` default. All CLI commands print structured JSON.

### `analyze` output

Both `--run-dir` and `--aggregated-csv` write a timestamped `analysis_<timestamp>/` directory containing:

1. `summary_<timestamp>.json`
2. `summary_<timestamp>.md`
3. timestamped CSV tables in `tables/`
4. timestamped PNG plots in `plots/` (suppress with `--no-plots`)

Reports and provenance include the input path and the exact CSV files used.

**Analysis content:**

1. site-level PTM recurrence summaries
2. top PTM calls per protein
3. peptide-position recurrence summaries
4. PTM composition across top sites
5. protein-level rollups showing dominant sites and dominant PTM types
6. run-to-run disagreement summaries for competing PTM identities
7. delta-mass hotspot summaries across recurring mass shifts

**Plots:**

1. recurrent PTM calls by site
2. top PTM calls across proteins
3. top peptide-position sites
4. PTM composition across top sites
5. protein-by-site heatmap for top recurrent sites
6. recurring delta-mass hotspots
7. PTM composition by protein

## App usage (ADEPT framework)

Use the integrated browser UI when you want the broader multi-tool workflow built on the [ADEPT framework](https://github.com/pnnl/adept-agentic-framework-core).

```bash
cp .env.template .env
# fill in INTERNAL_LLM_API_KEY / INTERNAL_LLM_BASE_URL / INTERNAL_LLM_MODEL
mkdir -p data/app_data/ptm_studies
./scripts/start-app.sh
```

Open `http://localhost:8501` and refer to studies as `ptm_studies/<study_name>`.

**Recommended app flow:**

1. validate the study folder
2. inspect proteins or delta masses if needed
3. run PTM inference
4. retrieve or reference the run outputs
5. analyze the completed run or aggregated CSV deterministically
6. optionally ground the results further with UniProt or PubChem

**Example prompts:**

```text
Validate the study folder ptm_studies/example_study, list the proteins, and extract delta masses for P99002.
```

```text
Run one PTM inference pass for ptm_studies/example_study with model your-model-name and report the run directory that was created.
```

```text
Analyze the completed PTM run in ptm_studies/example_study/output/output_<timestamp> and summarize the key findings.
```

```text
Analyze the aggregated CSV ptm_studies/example_study/output/aggregated_predictions_<timestamp>.csv and tell me which proteins have the most focused signal and which sites show competing PTM identities across runs.
```

## Input processing details

1. Inference reads `protein_metadata.json` from the current working directory or the supplied `base_data_folder`.
2. If a protein's delta-mass CSV is missing, PTMdiscoverer attempts extraction from `dataset_labels.csv` and `Results_MSFragger/<run>/psm.tsv`.
3. Extraction keeps rows with probability `> 0.9`, zero missed cleavages, delta mass `> 10`, and stronger localization (best-position ions `>=` and score `>` the second-best). Multi-site localizations are kept, using the first listed site (e.g. `T13;T14;N15` → `T13`) as the representative position.
4. If extraction finds no qualifying rows for a protein, that protein is skipped and no placeholder file is created.
5. When new delta-mass CSVs are generated, `protein_metadata.json` is updated, so it should remain under version control.

## Development

```bash
uv sync --group dev

uv run ruff check .
uv run ruff format .
uv run mypy src/ptmdiscoverer src/agentic_framework_pkg
uv run pytest -q

# Build API docs
uv run --extra adept pdoc -o docs/api ptmdiscoverer agentic_framework_pkg
```

Full ADEPT stack locally (without Docker):

```bash
uv sync --extra adept --group dev
```

MCP server with MCP Inspector:

```bash
uv sync --extra mcp
mcp dev src/ptmdiscoverer/mcp_server.py
```

A sample standalone MCP client config is at `docs/examples/mcp_config.example.json`.

## Contact

aivett.bilbao@pnnl.gov · august.george@pnnl.gov
