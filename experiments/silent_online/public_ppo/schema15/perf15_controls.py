"""Repeat only the controls and worker clocks when a quieter timing window opens."""

import argparse
from unittest.mock import patch

from . import perf15_audit as audit

MODES = ("off",) * 5 + ("time", "off", "time", "off")
original = audit.worker


def worker(*args):
    with patch.object(audit, "MODES", MODES):
        original(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    with patch.object(audit, "MODES", MODES), patch.object(audit, "worker", worker):
        audit.launch(args.name)
