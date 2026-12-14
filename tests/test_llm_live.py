"""Live LLM end-to-end test (opt-in).

Makes a real model call against the example study fixture, so it is marked
only ``llm`` (not ``integration``) and is excluded from the default run and
from ``pytest -m integration``. It is skipped unless ``OPENAI_API_KEY`` is set
(``.env`` at the repo root is loaded). ``OPENAI_MODEL`` and ``OPENAI_BASE_URL``
are honored when present.

Run with::

    uv run pytest -m llm -v
"""

from __future__ import annotations

import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
from dotenv import load_dotenv

import ptmdiscoverer.cli as cli

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "example_study"

# Load .env once at import time so os.getenv picks it up for the skipif check.
load_dotenv(Path(__file__).parent.parent / ".env", override=False)

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="OPENAI_API_KEY not set — skipping live LLM test",
    ),
]

_REQUIRED_PREDICTION_COLS = {
    "PEPTIDE",
    "PTM.NAME",
    "PTM.DeltaMass",
    "PTM.Protein.Position",
}


def _run_cli(args: list[str]) -> tuple[int, dict[str, Any], str]:
    """Invoke the CLI in-process, return (exit_code, parsed_json, stderr)."""
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        exit_code = cli.main(args)
    return exit_code, cast(dict[str, Any], json.loads(stdout_buf.getvalue())), stderr_buf.getvalue()


class TestLLMInference:
    """Live LLM call against the example fixture.

    No monkeypatching of the LLM layer.  The test only validates structure
    (file existence, required schema columns).

    Run with::

        uv run pytest -m llm -v
    """

    def test_run_produces_valid_prediction_schema(self, tmp_path: Path) -> None:
        """Call ``ptmdiscoverer run`` with a real LLM and verify output schema."""
        import shutil

        study_copy = tmp_path / "study"
        shutil.copytree(FIXTURE_DIR, study_copy)

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
        # base_url is optional; pass only when explicitly configured
        extra_args: list[str] = []
        if os.getenv("OPENAI_BASE_URL"):
            extra_args += ["--base-url", os.environ["OPENAI_BASE_URL"]]

        exit_code, run_payload, stderr_str = _run_cli(["run", str(study_copy), "--model", model_name, *extra_args])
        assert exit_code == 0, f"ptmdiscoverer run failed:\npayload={run_payload}\nstderr={stderr_str}"

        run_dir = Path(run_payload["run_dir"])
        assert run_dir.is_dir(), "run_dir was not created"

        prediction_csvs = list(run_dir.glob("*.csv"))
        assert prediction_csvs, "No prediction CSV files produced under run_dir"

        non_empty_found = False
        for csv_path in prediction_csvs:
            df = pd.read_csv(csv_path)
            if df.empty:
                continue
            non_empty_found = True
            missing = _REQUIRED_PREDICTION_COLS - set(df.columns)
            assert not missing, f"{csv_path.name} is missing required columns: {missing}"
            assert df["PTM.NAME"].notna().all(), f"{csv_path.name}: PTM.NAME contains null values"
            assert (df["PTM.DeltaMass"] != 0).any(), f"{csv_path.name}: all PTM.DeltaMass values are zero"

        assert non_empty_found, "All prediction CSVs are empty — real LLM call may have failed silently"

        # Validate that the analyze subcommand can consume the run output.
        exit_code_analyze, analyze_payload, analyze_stderr = _run_cli(
            ["analyze", "--run-dir", str(run_dir), "--no-plots"]
        )
        assert exit_code_analyze == 0, f"ptmdiscoverer analyze failed:\n{analyze_stderr}"
        assert Path(analyze_payload["output"]["summary_json"]).is_file()
