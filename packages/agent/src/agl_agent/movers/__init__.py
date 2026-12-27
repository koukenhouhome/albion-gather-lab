"""Things that move in the picture while the character stands: creatures, other players (#208).

    watch = MoverWatch()
    for each frame:
        found = watch.see(frame.pixels, pan.update(frame.pixels), seconds)    # Movers or Unknown

It says where something moves, not what it is: whether it can be attacked is told by the mouse
pointer (`agl_agent.policy.pointer`), and which creature it is by its target frame. Perception
only: nothing here sends input. How it was measured: docs/trials/2026-12-27-movers.md.
"""

from agl_agent.movers.watch import Mover, Movers, MoverWatch, Unknown, Why

__all__ = ["Mover", "MoverWatch", "Movers", "Unknown", "Why"]
