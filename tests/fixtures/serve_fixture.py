"""Serve the real API on the synthetic fixture snapshot at 127.0.0.1:8765 (the Playwright suite's backend).

    uv run python tests/fixtures/serve_fixture.py
"""
import os
import sys
import tempfile
from pathlib import Path

root = Path(tempfile.mkdtemp(prefix="pfas_fixture_"))
# Settings are read at import, so the environment comes first.
os.environ.update(FEATURE_STORAGE="parquet", DATA_DIR=str(root / "data"), GEO_DIR=str(root / "geo"),
                  MLFLOW_TRACKING_URI=f"sqlite:///{root / 'mlflow.db'}", BIGQUERY_CACHE="false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/

import uvicorn  # noqa: E402
from fixtures.make_snapshot import make_fixture  # noqa: E402

if __name__ == "__main__":
    make_fixture(root)
    uvicorn.run("pfas_trace.api.app:app", host="127.0.0.1", port=8765, log_level="warning")
