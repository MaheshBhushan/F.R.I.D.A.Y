"""The user's login shell, for commands that should run as in their terminal."""

from __future__ import annotations

import contextlib
import os
import pwd


def login_shell() -> str:
    """The account's shell when it speaks POSIX `-lc`, else bash."""
    with contextlib.suppress(KeyError):
        shell = pwd.getpwuid(os.getuid()).pw_shell
        if shell and os.access(shell, os.X_OK) and not shell.endswith("fish"):
            return shell
    return "/bin/bash"
