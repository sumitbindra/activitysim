"""Reading a model's settings and spec files as ActivitySim 1.x does."""

from __future__ import annotations

import locale
from pathlib import Path


def read_text(path: str | Path) -> str:
    """
    A settings or spec file's text: UTF-8 (YAML's own encoding, and what
    pandas reads CSV files as), or, for a file that isn't valid UTF-8 (say,
    saved as "ANSI" by Windows Notepad), the system's default encoding, which
    is how 1.x opens settings files. On Linux and macOS that default is UTF-8
    already; on Windows it is usually cp1252.
    """
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode(locale.getpreferredencoding(False))
