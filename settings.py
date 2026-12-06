"""Paths and season boundaries for the NBA pregame prediction project."""
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
TRAIN_YEARS = (2022, 2023, 2024, 2025)  # Season-ending years
TEST_SIZE = 237
