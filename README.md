# PTMdiscoverer

[![CI](https://github.com/pnnl/PTMdiscoverer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pnnl/PTMdiscoverer/actions/workflows/ci.yml)
[![Security Scan](https://github.com/pnnl/PTMdiscoverer/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/pnnl/PTMdiscoverer/actions/workflows/security.yml)
[![API docs](https://img.shields.io/badge/docs-API-blue.svg)](https://pnnl.github.io/PTMdiscoverer/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: BSD-2-Clause](https://img.shields.io/badge/license-BSD--2--Clause-lightgrey.svg)](LICENSE)

LLM-assisted PTM hypothesis generation from proteomics mass spectrometry data. Identifies delta masses in peptide fragmentation patterns and uses an OpenAI-compatible LLM to annotate and interpret them.

## Install

```bash
# requires uv — https://astral.sh/uv
uv sync
```

To run the full [ADEPT](https://github.com/pnnl/adept-agentic-framework-core) agentic stack locally without Docker:

```bash
uv sync --extra adept
```

## Quick start

Using PTMdiscoverer's validate, run, and analyze commands on example test data. `run` writes into the study
folder, so work on a copy:

```bash
export OPENAI_API_KEY=your_key
export OPENAI_MODEL=your_model_name   # optional, defaults to gpt-4o
export OPENAI_BASE_URL=your_base_url  # optional, any OpenAI-compatible endpoint

cp -R tests/fixtures/example_study /tmp/example_study

uv run ptmdiscoverer validate /tmp/example_study

uv run ptmdiscoverer run /tmp/example_study

uv run ptmdiscoverer analyze --run-dir /tmp/example_study/output/output_<timestamp>
```

Instead of exporting, you can put these variables in a `.env` file (copy `.env.template`). The CLI loads the
first `.env` found in or above the current directory; exported variables take precedence.
Other commands: `list` (proteins in a study), `extract` (delta masses for one protein), and `results`
(inspect run outputs). Run `uv run ptmdiscoverer --help` for details.

For the browser UI (requires Docker with Compose v2):

```bash
cp .env.template .env   # fill in INTERNAL_LLM_API_KEY, INTERNAL_LLM_BASE_URL, INTERNAL_LLM_MODEL
./scripts/start-app.sh  # builds and starts the containers; then browse to http://localhost:8501
```

→ **[Full usage guide](docs/USAGE.md)**: CLI reference, app workflow, data requirements, and development setup.

## Case study

[`examples/s_elongatus_study/`](examples/s_elongatus_study) contains the inputs and MSFragger PSM outputs for the
*S. elongatus* circadian case study. See its [README](examples/s_elongatus_study/README.md) for file descriptions.

## API docs

The API reference is hosted at **https://pnnl.github.io/PTMdiscoverer/**. It is built with [pdoc](https://pdoc.dev)
and deployed by GitHub Actions on every push to `main`. To preview locally with live reload at http://localhost:8081:

```bash
uv run --extra adept pdoc -t docs/pdoc-templates -p 8081 ptmdiscoverer agentic_framework_pkg
```

The landing-page text lives in [`docs/pdoc-templates/index.html.jinja2`](docs/pdoc-templates/index.html.jinja2).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the quality gate, and PR expectations. See [DISCLAIMER](DISCLAIMER)
for the terms under which this software is provided.

## Acknowledgements

This research was funded by the Generative AI for Science, Energy, and Security Science & Technology Investment under the Laboratory Directed Research and Development Program at Pacific Northwest National Laboratory (PNNL), a multiprogram national laboratory operated by Battelle for the U.S. Department of Energy.

Portions of this work were supported by the Center for AI at PNNL, the NW-BRaVE for Biopreparedness project funded by the U.S. Department of Energy (DOE), Office of Science, Biological and Environmental Research program, under FWP 81832, and performed at the Environmental Molecular Sciences Laboratory (EMSL), a DOE Office of Science User Facility sponsored by the Biological and Environmental Research program under Contract No. DE-AC05-76RL01830.

Generative AI tools were used to assist with software development.

## Contact

Aivett Bilbao (aivett.bilbao@pnnl.gov) · August George (august.george@pnnl.gov) · Margaret Cheung (margaret.cheung@pnnl.gov)

## Citation

If you use PTMdiscoverer, please cite the preprint and the software ([`CITATION.cff`](CITATION.cff)):

- Preprint: [https://doi.org/10.64898/2026.05.01.722279](https://doi.org/10.64898/2026.05.01.722279)
- Software, all versions (Zenodo): [https://doi.org/10.5281/zenodo.20030404](https://doi.org/10.5281/zenodo.20030404)
- Software, v1.0.0 archive: [https://doi.org/10.5281/zenodo.20030405](https://doi.org/10.5281/zenodo.20030405)

```bibtex
@article{george2026ptmdiscoverer,
  title     = {An LLM-driven pipeline for proteomics-based detection and structural modeling of post-translational modifications},
  author    = {George, August and Mejia-Rodriguez, Daniel and Li, Xiaolu and Rigor, Paul and Cheung, Margaret S. and Bilbao, Aivett},
  year      = {2026},
  publisher = {openRxiv},
  doi       = {10.64898/2026.05.01.722279}
}

@software{george2026ptmdiscoverer_software,
  title     = {PTMdiscoverer},
  author    = {George, August and Mejia-Rodriguez, Daniel and Li, Xiaolu and Rigor, Paul and Cheung, Margaret S. and Bilbao, Aivett},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20030404},
  url       = {https://github.com/pnnl/PTMdiscoverer}
}
```
