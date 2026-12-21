# PTMdiscoverer — Full Usage Guide

## Requirements

- [`uv`](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- An OpenAI-compatible API key in `OPENAI_API_KEY`. `OPENAI_MODEL` (default `gpt-4o`) and `OPENAI_BASE_URL`
  (default `https://api.openai.com/v1`) are optional.

Export these in your shell or put them in a `.env` file (see `.env.template`). The CLI loads the first `.env`
found in or above the current directory; exported variables take precedence.

### Study folder

A study folder (e.g. `tests/fixtures/example_study`, or the case study in `examples/s_elongatus_study`) contains:

| File | Required? |
|---|---|
| `base_prompt.txt` | Always |
| `protein_metadata.json` | Always |
| `dataset_labels.csv` | Only to extract delta masses. Needs an `MSRUNID` column; if present, `Results_MSFragger/` must exist |
| `Results_MSFragger/<MSRUNID>/psm.tsv` | Only to extract delta masses: one MSFragger PSM table per run in `dataset_labels.csv` |

A protein's existing delta-mass CSV is used only if its `delta_mass_file` entry in `protein_metadata.json`
points to it (relative to the study folder). Otherwise PTMdiscoverer extracts delta masses from the PSM tables:

- Keeps rows with probability `> 0.9`, zero missed cleavages, delta mass `> 10`, and stronger localization
  (best-position ions `>=` and score `>` the second-best), whose `Protein ID` exactly equals the UniProt ID.
- For multi-site localizations, keeps the first site (e.g. `T13;T14;N15` → `T13`).
- Skips a protein with no qualifying rows (no placeholder file is created).

## CLI

`extract` and `run` write into the study folder. To keep the fixture clean, copy it first
(`cp -R tests/fixtures/example_study /tmp/`) and use the copy.

```bash
uv run ptmdiscoverer validate tests/fixtures/example_study           # check inputs
uv run ptmdiscoverer list tests/fixtures/example_study               # proteins in the study
uv run ptmdiscoverer extract tests/fixtures/example_study P99002     # delta masses for one protein
uv run ptmdiscoverer run tests/fixtures/example_study                # one inference pass
uv run ptmdiscoverer run tests/fixtures/example_study --n-runs 3     # several passes + aggregated CSV
uv run ptmdiscoverer results --study-folder tests/fixtures/example_study
uv run ptmdiscoverer analyze --run-dir tests/fixtures/example_study/output/output_<timestamp>
uv run ptmdiscoverer analyze --aggregated-csv tests/fixtures/example_study/output/aggregated_predictions_<timestamp>.csv
```

**Model:** `run --model` → `OPENAI_MODEL` → `gpt-4o`.

**Output:** results and handled errors print as JSON on stdout (errors as `{"error": "..."}`, exit code 1).
`validate` always exits 0, so check its `valid` field. Argument errors, and `run` without `OPENAI_API_KEY`, print
plain text.

**Files written:**

- `extract` writes `<ID>_delta-masses.csv` and does not touch `protein_metadata.json`.
- `run` writes the CSV as well, sets `delta_mass_file` in `protein_metadata.json`, and keeps the previous version
  as `protein_metadata.json.bak`.
- Each run creates `output/output_<timestamp>/` containing:
  - `ptm_predictions_<ID>_<timestamp>.json` and `.csv` for each protein
  - an HTML report, `output_<ID>_<timestamp>.html`
  - a log, `output_log_<timestamp>.txt`
- `--n-runs N` also writes `output/aggregated_predictions_<timestamp>.csv`, or the path given by
  `--aggregated-csv-path`. Its columns are `PEPTIDE`, `PTM.NAME`, `PTM.Protein.Position`, `Protein.ID` and
  `Run.Index`.

**Other options:**

| Command | Option | Meaning |
|---|---|---|
| `run` | `--base-url URL` | Override `OPENAI_BASE_URL` |
| `extract` | `--max-preview-rows N` | Rows in the JSON preview (default 10) |
| `results` | `--run-dir DIR` | Inspect one run directory instead of a whole study |
| `results` | `--max-preview-records N` | Records per preview (default 20) |
| `analyze` | `--top-k N` | Top sites/PTMs in tables and plots (default 25) |
| `analyze` | `--output-dir DIR` | Where to write `analysis_<timestamp>/` |
| `analyze` | `--no-plots` | Skip PNG plots |

See `uv run ptmdiscoverer <command> --help` for details.

### `analyze` output

`analyze` writes `analysis_<timestamp>/` inside the run directory, next to the aggregated CSV, or under
`--output-dir` if given. The folder contains:

- `summary_<timestamp>.json` and `.md`. Both record the input; the JSON also lists the exact CSV files used, in
  `source.input_files`.
- `tables/`: CSVs covering:
  - site-level PTM recurrence
  - top PTM calls per protein
  - peptide-position recurrence
  - PTM composition across top sites
  - protein-level rollups
  - run-to-run disagreement between competing PTM identities
  - delta-mass hotspots
- `plots/`: PNGs showing:
  - recurrent calls by site
  - top calls across proteins
  - top peptide positions
  - site composition
  - a protein-by-site heatmap
  - delta-mass hotspots
  - PTM composition by protein

  A plot is skipped when its table is empty.

## App (ADEPT framework)

The browser UI adds a multi-tool chat workflow built on the
[ADEPT framework](https://github.com/pnnl/adept-agentic-framework-core). It requires Docker with Compose v2.

```bash
cp .env.template .env    # fill in INTERNAL_LLM_API_KEY, INTERNAL_LLM_BASE_URL, INTERNAL_LLM_MODEL
./scripts/start-app.sh   # builds and starts the containers
cp -R tests/fixtures/example_study data/app_data/ptm_studies/
```

- **Opening the app:** go to http://localhost:8501 (Streamlit's default port).
- **Referring to studies:** use `ptm_studies/<study_name>` (a plain `<study_name>` also works). `data/app_data/ptm_studies`
  is mounted into the containers, so a newly copied study is available without restarting.
- **MCP server:** the ADEPT MCP server is at http://localhost:8080/mcp from the host. The UI reaches it inside
  Docker as `mcp_server:8080`. Both ports are bound to `127.0.0.1` only.
- **LLM settings:**
  - The chat agent uses the `INTERNAL_LLM_*` settings only when both the key and the base URL are set
    (e.g. `https://api.openai.com/v1`).
  - The PTM tool falls back to `OPENAI_API_KEY` / `OPENAI_BASE_URL` for whichever of the two is missing.
  - The inference model is `PTM_INFERENCE_MODEL` → `INTERNAL_LLM_MODEL` → `gpt-4o`.
  - `PTM_LLM_CALL_TIMEOUT_SECONDS` sets the per-call timeout (default 300; docker-compose sets 1800).

**Typical flow:** validate the study, inspect its proteins or delta masses, run inference, then analyze the run or
the aggregated CSV. Optionally, ground the results with the UniProt or PubChem tools. Example prompts:

```text
Validate the study folder ptm_studies/example_study, list the proteins, and extract delta masses for P99002.
Run one PTM inference pass for ptm_studies/example_study and report the run directory that was created.
Analyze the aggregated CSV ptm_studies/example_study/output/aggregated_predictions_<timestamp>.csv and tell me which sites show competing PTM identities across runs.
```

## Development

```bash
uv sync --extra adept --extra mcp --group dev   # the full test suite needs both extras

uv run ruff check .          # auto-fixes (pyproject sets fix = true); add --no-fix to only report
uv run ruff format .
uv run mypy src/ptmdiscoverer src/agentic_framework_pkg
uv run pytest -q
```

**API docs:** CI builds the docs and deploys them to https://pnnl.github.io/PTMdiscoverer/ (`docs/api/` is not
committed). To preview them locally at http://localhost:8081 (module pages reload when the source changes):

```bash
uv run --extra adept pdoc -t docs/pdoc-templates -p 8081 ptmdiscoverer agentic_framework_pkg
```

Add `-o docs/api` instead of `-p 8081` to write static HTML. The landing-page text lives in
`docs/pdoc-templates/index.html.jinja2`; edit that file, not the generated HTML.

**ADEPT stack without Docker:**

```bash
export PTM_STUDIES_BASE_DIR=$PWD/data/app_data/ptm_studies   # default is the Docker path /app/ptm_studies
uv run run-mcp-server            # MCP server on http://localhost:8080/mcp
uv run run-streamlit-harness     # in another shell: UI on http://localhost:8501
```

**Standalone PTMdiscoverer MCP server:**

```bash
uv run --extra mcp ptmdiscoverer-mcp                         # stdio server
uv run --extra mcp mcp dev src/ptmdiscoverer/mcp_server.py   # with MCP Inspector (needs Node.js / npx)
```

The standalone server reads `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL` from the environment only;
unlike the CLI, it does not load `.env`. For a sample client config, see `docs/examples/mcp_config.example.json`
and replace its `--directory` path with your checkout.

## Contact

Aivett Bilbao (aivett.bilbao@pnnl.gov) · August George (august.george@pnnl.gov) · Margaret Cheung (margaret.cheung@pnnl.gov)
