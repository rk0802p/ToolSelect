"""Module execution entrypoint for `python -m toolselect`."""

from __future__ import annotations

from toolselect.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
