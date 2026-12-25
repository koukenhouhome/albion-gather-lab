"""The local SQLite database: tables, upgrades, backups, restoring (Issue #137, ADR 0014).

How it is laid out and how to look after it: docs/modules/database.md. The workbench is the only
writer, through `agl_workbench.db.database.Database`; the commands are `python -m agl_workbench.db`.
"""
