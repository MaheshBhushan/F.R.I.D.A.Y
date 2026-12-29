"""FRIDAY's gateway: a WebSocket control plane in front of the voice loop.

Kept as its own package, next to `friday.audio` rather than inside
`friday.voice`, for the same reason: it is a boundary the rest of the system
talks *through*, not a detail of how speech works. The voice loop must remain
runnable with no gateway at all.
"""
