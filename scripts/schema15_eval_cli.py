"""Standard-library argument parsing for the scratch panel and its full exports."""

import argparse
from pathlib import Path

KEYS = ("raw", "ema5m", "ema")


def parse_scratch_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-full-eval", action="store_true")
    return parser.parse_args()


def parse_full_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--weight-key", choices=KEYS, default="ema5m")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=192)
    parser.add_argument("--idle", action="store_true")
    parser.add_argument("--output", type=Path, help="Override the ema-eval parent directory")
    return parser.parse_args()
