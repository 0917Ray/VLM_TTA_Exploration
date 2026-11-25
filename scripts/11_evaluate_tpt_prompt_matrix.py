#!/usr/bin/env python3
"""Run standard episodic TPT and save the actual optimized context matrices.

Reuse experiment 10's model, adaptation, prediction, and run-output pipeline.
The experiment 11 config enables FP32 context snapshots and disables plotting.
"""

from __future__ import annotations

import importlib
import sys


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not any(argument == "--config" or argument.startswith("--config=")
               for argument in arguments):
        arguments[:0] = ["--config", "configs/evaluation/11_tpt_prompt_matrix.yaml"]
    importlib.import_module("10_evaluate_tpt_prompt_svd").main(arguments)


if __name__ == "__main__":
    main()
