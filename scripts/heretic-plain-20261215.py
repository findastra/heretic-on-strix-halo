#!/usr/bin/env python3
"""Run Heretic headless (heretic_headless.py and its six fixes) with no other change: no MoE changes, no thinking-block
changes. For runs whose modifier is ARA or Heresiarch's ARA, which the house runners' changes don't touch, so Heretic's
ARA (the control) and Heresiarch's (scripts/heresiarch-ara-20261215.py) run on the same footing.

Through the Qwen4 port: QWEN4_PORT_RUNNER=plain python heretic-qwen4-20261215.py   (from the folder holding config.toml)
On its own:                python heretic-plain-20261215.py

By Astra.
"""
import importlib.util
import pathlib
import sys

_spec = importlib.util.spec_from_file_location(
    "heretic_headless", pathlib.Path(__file__).resolve().parent / "heretic_headless.py"
)
headless = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(headless)


def install():
    """heretic_headless.py's fixes, and nothing else. Safe to call more than once."""
    headless.install()


if __name__ == "__main__":
    install()
    from heretic.main import main

    sys.exit(main())
