"""The user's login shell, and a plain stdout-or-None command runner."""

from __future__ import annotations

import contextlib
import os
import pwd
import subprocess


def login_shell() -> str:
    """The account's shell when it speaks POSIX `-lc`, else bash."""
    with contextlib.suppress(KeyError):
        shell = pwd.getpwuid(os.getuid()).pw_shell
        if shell and os.access(shell, os.X_OK) and not shell.endswith("fish"):
            return shell
    return "/bin/bash"


def run_stdout(argv: list[str], timeout: float = 2.0) -> str | None:
    """Stdout of a finished command, or None if it failed or could not run."""
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None
