"""Checkout-local import shim for the src/freuid package.

This lets `python -m freuid.train` work from the repository root without an
editable install. The real implementation lives under `src/freuid`.
"""

from __future__ import annotations

from pathlib import Path

_SRC_PACKAGE = Path(__file__).resolve().parent.parent / "src" / "freuid"
if _SRC_PACKAGE.exists():
    __path__.append(str(_SRC_PACKAGE))

__version__ = "0.0.0"

