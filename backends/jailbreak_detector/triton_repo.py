"""Jailbreak-Detector backend hooks for the shared tooling
(`tools/make_fixtures.py`, `tools/verify_repo.py`). Needs only `onnx`,
`tokenizers` and `numpy` — no weights, no torch.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import common  # noqa: E402

FAMILY = "jailbreak-detector"
FIXTURE_NAME = "jailbreak-detector-fixture"


def check(conf, meta: dict) -> None:
    """Family-specific config.pbtxt checks (raise AssertionError on failure)."""
    assert len(meta["labels"]) == 2, f"expected a 2-label head: {meta['labels']}"
    assert all(meta["labels"][p] != "BENIGN" for p in meta["positive"]), meta
    assert meta["max_tokens"] <= 512, f"Jailbreak-Detector context is 512, got {meta['max_tokens']}"
    assert set(meta["inputs"]) == {"input_ids", "attention_mask"}, meta["inputs"]


def make_fixture(repo: Path, workdir: Path) -> str:
    """Trigger fixture with the upstream labels."""
    return common.write_fixture(repo, workdir, name=FIXTURE_NAME, family=FAMILY,
                                labels=["BENIGN", "JAILBREAK"], positive=1)
