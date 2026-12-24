"""Creatures and the player, archived without anybody typing anything (Issue #127).

Every look of the fast look (`agl_workbench.combat`) comes here. From the first look at a target to
two seconds after the last one is an encounter; its raw readings are stored, the name is read and
checked, and once the readings agree the creature is looked up in the database or added to it.

- `evidence`: the plain records that go from one part to the next.
- `tracker`: looks in order -> encounters, readings and evidence. Plain logic, one thread.
- `names`: the checked readings of names, each picture read once.
- `store`: the jobs that write the database, and the rules for what is the same creature.
- `known`: the creatures known now, in memory, for whoever has to decide in a moment.
- `monitor`: runs all of it next to the live workbench, on a thread of its own.
- `importer`: runs all of it over recordings, `python -m agl_workbench.archive import`.

Nothing here takes part in deciding whether there is a target or a fight, and nothing here sends
input. When it fails, records are missing and nothing else. How it is used, and what the rules are:
docs/modules/monster-archive.md.
"""
