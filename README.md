# PTMdiscoverer

[![CI](https://github.com/pnnl/PTMdiscoverer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pnnl/PTMdiscoverer/actions/workflows/ci.yml)
[![Security Scan](https://github.com/pnnl/PTMdiscoverer/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/pnnl/PTMdiscoverer/actions/workflows/security.yml)
[![API docs](https://img.shields.io/badge/docs-API-blue.svg)](https://pnnl.github.io/PTMdiscoverer/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: BSD-2-Clause](https://img.shields.io/badge/license-BSD--2--Clause-lightgrey.svg)](LICENSE)

LLM-assisted PTM hypothesis generation from proteomics mass spectrometry data. Identifies delta masses in peptide fragmentation patterns and uses an OpenAI-compatible LLM to annotate and interpret them.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). `run` writes into the study folder, so work on a copy:

```bash
uv sync
export OPENAI_API_KEY=your_key        # or put it in .env (see .env.template)
cp -R tests/fixtures/example_study /tmp/example_study

uv run ptmdiscoverer validate /tmp/example_study
uv run ptmdiscoverer run /tmp/example_study
uv run ptmdiscoverer analyze --run-dir /tmp/example_study/output/output_<timestamp>
```

`OPENAI_MODEL` (default `gpt-4o`) and `OPENAI_BASE_URL` (any OpenAI-compatible endpoint) are optional.
Run `uv run ptmdiscoverer --help` for the other commands.

**Agentic workflow / browser UI:** a multi-tool chat app built on the
[ADEPT agentic framework](https://github.com/pnnl/adept-agentic-framework-core). It requires Docker. Run
`cp .env.template .env`, fill in the `INTERNAL_LLM_*` variables, then run `./scripts/start-app.sh` and open
http://localhost:8501.

## Documentation

- [Usage guide](docs/USAGE.md): the CLI reference, the app, data requirements, and development setup
- [API reference](https://pnnl.github.io/PTMdiscoverer/)
- [ADEPT agentic framework](https://github.com/pnnl/adept-agentic-framework-core): the framework behind the agentic workflow
- [*S. elongatus* case study](examples/s_elongatus_study): inputs and MSFragger outputs
- [Contributing](CONTRIBUTING.md) · [Disclaimer](DISCLAIMER)

## Citation

- Preprint: [https://doi.org/10.64898/2026.05.01.722279](https://doi.org/10.64898/2026.05.01.722279)
- Software (Zenodo): [https://doi.org/10.5281/zenodo.20030404](https://doi.org/10.5281/zenodo.20030404)

## Acknowledgements

This research was funded by the Generative AI for Science, Energy, and Security Science & Technology Investment under the Laboratory Directed Research and Development Program at Pacific Northwest National Laboratory (PNNL), a multiprogram national laboratory operated by Battelle for the U.S. Department of Energy.

Portions of this work were supported by the Center for AI at PNNL, the NW-BRaVE for Biopreparedness project funded by the U.S. Department of Energy (DOE), Office of Science, Biological and Environmental Research program, under FWP 81832, and performed at the Environmental Molecular Sciences Laboratory (EMSL), a DOE Office of Science User Facility sponsored by the Biological and Environmental Research program under Contract No. DE-AC05-76RL01830.

Generative AI tools were used to assist with software development.

## Contact

Aivett Bilbao (aivett.bilbao@pnnl.gov) · August George (august.george@pnnl.gov) · Margaret Cheung (margaret.cheung@pnnl.gov)
