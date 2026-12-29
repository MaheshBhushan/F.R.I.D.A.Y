"""FRIDAY audio device selection.

Playback always follows the system default sink. PipeWire therefore sends
FRIDAY to the internal speaker normally and to a headset when the desktop
selects one. Input remains pinned to the laptop microphone when available.
"""

from __future__ import annotations

import os

from friday.core.shell import run_stdout

# Stable hardware endpoint used by input capture.
MIC_SOURCE = (
    "alsa_input.pci-0000_00_1f.3-platform-skl_hda_dsp_generic.HiFi__Mic1__source"
)

# PortAudio device to open. With no PULSE_SINK, Pulse follows its default.
DEVICE = "pulse"


def _names(kind: str) -> set[str]:
    """Sink or source node names currently present, or an empty set."""
    out = run_stdout(["pactl", "list", "short", kind])
    if out is None:
        return set()
    return {
        line.split("\t")[1]
        for line in out.splitlines()
        if len(line.split("\t")) > 1
    }


def resolve() -> str | None:
    """The laptop mic source when present, else None (system default input)."""
    return MIC_SOURCE if MIC_SOURCE in _names("sources") else None


def apply() -> str | None:
    """Apply input selection while leaving playback on the system default."""
    source = resolve()
    os.environ.pop("PULSE_SINK", None)
    if source:
        os.environ["PULSE_SOURCE"] = source
    else:
        os.environ.pop("PULSE_SOURCE", None)
    return source
