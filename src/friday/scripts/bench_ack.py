"""Ack latency bench: ack_audible must fire off speech_ended_vad, before STT finalizes.

Plays the real ack through the real audio device, so the ack timing is measured.
`stt_final` is simulated: it is marked SIMULATED_STT_DELAY_MS after the ack.
The default sink volume is lowered to BENCH_VOLUME for the run and restored after.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from friday.core.spans import DEFAULT_SPANS_PATH, start_turn
from friday.router import Tier, classify_and_mark
from friday.voice.ack import play_ack

# Longer than the Deepgram endpointing window, so the bench doesn't understate
# how much slower waiting on the network would have been.
SIMULATED_STT_DELAY_MS = 200
BENCH_VOLUME = "0.15"
PARTIAL_TEXT = "can you check if the"  # Tier 3 partial - ack should fire


def _get_volume() -> str:
    out = subprocess.run(
        ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], capture_output=True, text=True, check=True
    ).stdout.strip()
    # "Volume: 0.55" -> "0.55"
    return out.split()[-1]


def _set_volume(value: str) -> None:
    subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", value], check=True)


def run_bench(iterations: int, path=DEFAULT_SPANS_PATH) -> None:
    for _ in range(iterations):
        span = start_turn("reasoning", path=path)
        span.mark("speech_started")
        span.mark("speech_ended_vad")

        decision = classify_and_mark(PARTIAL_TEXT, span, is_final=False)
        assert decision.tier is Tier.REASONING, decision

        play_ack("checking", span=span)

        time.sleep(SIMULATED_STT_DELAY_MS / 1000)
        span.mark("stt_final")

        span.write()


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m friday.scripts.bench_ack")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--spans-path", default=str(DEFAULT_SPANS_PATH))
    args = parser.parse_args()

    original_volume = _get_volume()
    try:
        _set_volume(BENCH_VOLUME)
        run_bench(args.iterations, path=Path(args.spans_path))
    finally:
        _set_volume(original_volume)

    print(f"wrote {args.iterations} turns to {args.spans_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
