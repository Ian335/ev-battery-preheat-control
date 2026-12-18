"""Tell tests whether control/data holds the lab dataset or the synthetic stand-in.

Added for the public repository. Tests that pin exact numbers, hashes or archived
run folders from the lab dataset are skipped when the synthetic data is present;
every other test runs unchanged on either dataset.
"""
import json
import unittest
from pathlib import Path

_PROVENANCE = Path(__file__).resolve().parent / "data" / "provenance.json"
SYNTHETIC = bool(json.loads(_PROVENANCE.read_text()).get("synthetic", False)) if _PROVENANCE.exists() else True
requires_lab_data = unittest.skipIf(SYNTHETIC, "pinned to the non-public lab dataset (see README, Data)")
