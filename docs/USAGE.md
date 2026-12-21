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

PTMdiscoverer expects a study folder containing these inputs (e.g. `tests/fixtures/example_study`, or the
real case study in `examples/s_elongatus_study`):

1. `base_prompt.txt` (always required)
2. `protein_metadata.json` (always required)
3. `dataset_labels.csv` (optional; needed if delta-mass CSVs still have to be extracted). It must have an
   `MSRUNID` column, and if it is present `Results_MSFragger/` must exist.
4. `Results_MSFragger/<MSRUNID>/psm.tsv`: one MSFragger PSM table per run listed in `dataset_labels.csv`

Minimum practical rule:

1. If per-protein delta-mass CSVs already exist **and** each protein's `delta_mass_file` in
   `protein_metadata.json` points to its CSV (relative to the study folder), you can run inference from those
   plus the base prompt and metadata. A CSV sitting in the folder is ignored if `delta_mass_file` is empty.
2. Otherwise you must also provide `dataset_labels.csv` and matching `Results_MSFragger/<MSRUNID>/psm.tsv` files.
   Extraction keeps only PSM rows whose `Protein ID` exactly equals the protein's UniProt ID.

## CLI reference

> **Tip:** `extract` and `run` write into the study folder. Copy the fixture first
> (`cp -R tests/fixtures/example_study /tmp/`) and point the commands at the copy if you don't want to modify it.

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
# (writes <study>/<ID>_delta-masses.csv if extracted; does not update protein_metadata.json)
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

Model resolution order for `run`: `--model` flag → `OPENAI_MODEL` env var → `gpt-4o` default.

Output and exit codes: successful results and handled errors are printed to stdout as JSON (errors as
`{"error": "..."}` with exit code 1). `validate` always exits 0; check its `valid` field. Argument errors, and
`run` without `OPENAI_API_KEY`, print plain-text messages instead. `run` also prints a status line to stderr.

### Additional options

| Command | Option | Meaning |
|---|---|---|
| `run` | `--base-url URL` | OpenAI-compatible endpoint; overrides `OPENAI_BASE_URL` for this command |
| `run` | `--n-runs N` | Number of inference passes (N ≥ 1). N > 1 creates N `output/output_<timestamp>/` directories plus an aggregated CSV |
| `run` | `--aggregated-csv-path PATH` | Where to write the aggregated CSV when `--n-runs` > 1 (default `output/aggregated_predictions_<timestamp>.csv`) |
| `extract` | `--max-preview-rows N` | Rows shown in the JSON preview (default 10) |
| `results` | `--run-dir DIR` | Inspect one run directory instead of listing all runs in `--study-folder` |
| `results` | `--max-preview-records N` | Records shown per preview (default 20) |
| `analyze` | `--top-k N` | Number of top sites/PTMs in tables and plots (default 25) |
| `analyze` | `--output-dir DIR` | Where to write `analysis_<timestamp>/` |
| `analyze` | `--no-plots` | Skip PNG plots |

Run `uv run ptmdiscoverer <command> --help` for the full list.

### `run` output

Each run directory `output/output_<timestamp>/` contains `ptm_predictions_<ID>_<timestamp>.json` and `.csv`
per protein, an HTML report `output_<ID>_<timestamp>.html`, and a log `output_log_<timestamp>.txt`. An
aggregated CSV (input to `analyze --aggregated-csv`) has the columns `PEPTIDE`, `PTM.NAME`,
`PTM.Protein.Position`, `Protein.ID`, and `Run.Index`.

### `analyze` output

Both `--run-dir` and `--aggregated-csv` write a timestamped `analysis_<timestamp>/` directory (inside the run
directory, or next to the aggregated CSV, unless `--output-dir` is given) containing:

1. `summary_<timestamp>.json`
2. `summary_<timestamp>.md`
3. timestamped CSV tables in `tables/`
4. timestamped PNG plots in `plots/` (suppress with `--no-plots`; a plot is skipped when its table is empty)

Both summaries record the input path; the JSON summary also lists the exact CSV files used (`source.input_files`).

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
Requires Docker with Compose v2.

```bash
cp .env.template .env
# fill in INTERNAL_LLM_API_KEY / INTERNAL_LLM_BASE_URL / INTERNAL_LLM_MODEL
./scripts/start-app.sh   # creates data/app_data/ptm_studies, builds and starts the containers
cp -R tests/fixtures/example_study data/app_data/ptm_studies/   # make a study visible to the app
```

Open `http://localhost:8501` and refer to studies as `ptm_studies/<study_name>`. `data/app_data/ptm_studies` is
mounted into the containers, so studies copied there are available without restarting. The MCP server listens on
`localhost:8080`.

LLM settings for the app:

1. Set both `INTERNAL_LLM_API_KEY` and `INTERNAL_LLM_BASE_URL` (e.g. `https://api.openai.com/v1`). The chat
   agent's LLM layer uses the `INTERNAL_LLM_*` settings only when both are set, and also needs `INTERNAL_LLM_MODEL`.
   The PTM inference tool falls back to `OPENAI_API_KEY` / `OPENAI_BASE_URL` for whichever is missing.
2. The PTM inference model is chosen as `PTM_INFERENCE_MODEL` → `INTERNAL_LLM_MODEL` → `gpt-4o`.
3. `PTM_LLM_CALL_TIMEOUT_SECONDS` sets the per-call LLM timeout (default 300; docker-compose sets 1800).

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

1. Inference reads all inputs from the study folder (`base_data_folder`; when calling `run_inference()` from Python the default is the current working directory).
2. If a protein's delta-mass CSV is missing, PTMdiscoverer attempts extraction from `dataset_labels.csv` and `Results_MSFragger/<run>/psm.tsv`.
3. Extraction keeps rows with probability `> 0.9`, zero missed cleavages, delta mass `> 10`, and stronger localization (best-position ions `>=` and score `>` the second-best). Multi-site localizations are kept, using the first listed site (e.g. `T13;T14;N15` → `T13`) as the representative position.
4. If extraction finds no qualifying rows for a protein, that protein is skipped and no placeholder file is created.
5. When `run` generates new delta-mass CSVs, it sets `delta_mass_file` in `protein_metadata.json` and keeps the previous version as `protein_metadata.json.bak`. `extract` only writes the CSV and does not update the metadata.

## Development

```bash
uv sync --extra adept --extra mcp --group dev   # extras are needed by the full test suite

uv run ruff check .          # auto-fixes (pyproject sets fix = true); add --no-fix to only report
uv run ruff format .
uv run mypy src/ptmdiscoverer src/agentic_framework_pkg
uv run pytest -q

# Preview API docs with live reload at http://localhost:8081 (CI builds and deploys them to
# https://pnnl.github.io/PTMdiscoverer/; docs/api/ is not committed)
uv run --extra adept pdoc -t docs/pdoc-templates -p 8081 ptmdiscoverer agentic_framework_pkg

# Or write static HTML
PYTHONHASHSEED=0 uv run --extra adept pdoc -t docs/pdoc-templates -o docs/api ptmdiscoverer agentic_framework_pkg
```

The API landing-page text lives in `docs/pdoc-templates/index.html.jinja2`; edit that, not generated HTML.

Full ADEPT stack locally (without Docker):

```bash
uv sync --extra adept --group dev

export PTM_STUDIES_BASE_DIR=$PWD/data/app_data/ptm_studies   # default is the Docker path /app/ptm_studies
uv run run-mcp-server            # ADEPT MCP server on http://localhost:8080
uv run run-streamlit-harness     # in another shell: Streamlit UI on http://localhost:8501
```

Standalone PTMdiscoverer MCP server:

```bash
uv run --extra mcp ptmdiscoverer-mcp                               # stdio server
uv run --extra mcp mcp dev src/ptmdiscoverer/mcp_server.py         # with MCP Inspector (needs Node.js / npx)
```

The standalone MCP server reads `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL` from the environment
only; unlike the CLI it does not load `.env`. A sample MCP client config is at
`docs/examples/mcp_config.example.json`; replace the `--directory` path with your checkout.

## Contact

Aivett Bilbao (aivett.bilbao@pnnl.gov) · August George (august.george@pnnl.gov) · Margaret Cheung (margaret.cheung@pnnl.gov)
