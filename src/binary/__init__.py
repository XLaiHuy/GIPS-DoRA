"""Passage-level Human vs AI experiments."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/binary_v1"
RESULTS = ROOT / "results/binary_v1"
SPLITS = ("train", "dev", "test")
MAIN_AI = ("g_independent", "p_heavy", "p_medium")
STRESS = "stress_test_p_light"
OOD = "non_cs_human_ood"
