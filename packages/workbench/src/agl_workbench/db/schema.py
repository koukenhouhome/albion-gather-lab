"""Opening the database and bringing its tables up to date (Issue #137, ADR 0014).

The tables are built by numbered scripts, `migrations/NNNN_<name>.sql`. SQLite's `user_version`
says which was the last one applied. Each script runs in one transaction together with the new
version number, so a script that fails leaves the database as it was. Scripts that have been
merged are never edited: a database that has run one would not run it again.
"""

import contextlib
import hashlib
import re
import sqlite3
import urllib.parse
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

MIGRATIONS_DIR: Final = Path(__file__).parent / "migrations"
_SCRIPT_NAME: Final = re.compile(r"(\d{4})_[a-z0-9_]+\.sql")
BUSY_TIMEOUT_S: Final = 5.0
"""How long a statement waits for another connection's lock before it fails."""
DAMAGED: Final = frozenset({sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB})
"""SQLite's codes for a file whose content cannot be trusted, unlike one that is only locked."""


class LocalDatabaseError(RuntimeError):
    """The database cannot be used as asked; the message says why and what to do."""


class SchemaTooNewError(LocalDatabaseError):
    """A newer program has upgraded the database; this one does not know its tables."""


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    sql: str


def load_migrations(directory: Path = MIGRATIONS_DIR) -> tuple[Migration, ...]:
    """The scripts in order. Their numbers must be 1, 2, 3, ... without gaps."""
    found: list[Migration] = []
    for path in sorted(directory.glob("*.sql")):
        match = _SCRIPT_NAME.fullmatch(path.name)
        if match is None:
            raise LocalDatabaseError(f"{path.name} is not named NNNN_<name>.sql")
        found.append(Migration(int(match[1]), path.stem, path.read_text(encoding="utf-8")))
    if [m.version for m in found] != list(range(1, len(found) + 1)):
        raise LocalDatabaseError(f"the scripts in {directory} are not numbered 0001, 0002, ...")
    return tuple(found)


def connect(path: Path, *, create: bool = False) -> sqlite3.Connection:
    """A connection that may write: foreign keys on, every commit flushed to the disk."""
    conn = _open(path, "mode=rwc" if create else "mode=rw")
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = FULL")
    except BaseException:
        conn.close()
        raise
    return conn


def connect_query(path: Path) -> sqlite3.Connection:
    """A connection to the live database that cannot change it.

    Not `mode=ro`: such a connection leaves the `-wal` and `-shm` files behind when it closes."""
    conn = _open(path, "mode=rw")
    try:
        conn.execute("PRAGMA query_only = ON")
    except BaseException:
        conn.close()
        raise
    return conn


def connect_file(path: Path) -> sqlite3.Connection:
    """A read-only connection to a file nobody writes (a backup); creates no files next to it."""
    return _open(path, "mode=ro&immutable=1")


def _open(path: Path, query: str) -> sqlite3.Connection:
    name = path.resolve().as_posix()
    if name.startswith("//"):  # a network share: an empty authority, then the share
        name = f"//{name}"
    uri = f"file:{urllib.parse.quote(name)}?{query}"
    return sqlite3.connect(uri, uri=True, autocommit=True, timeout=BUSY_TIMEOUT_S)


@contextlib.contextmanager
def transaction(conn: sqlite3.Connection) -> Generator[None]:
    """All or nothing: commits at the end, rolls back when anything raises."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:  # some errors, e.g. a full disk, have rolled back already
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
        raise


def schema_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def table_names(conn: sqlite3.Connection) -> tuple[str, ...]:
    """Our tables in the order they were created."""
    rows = conn.execute(
        "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite!_%' "
        "ESCAPE '!' ORDER BY rowid"
    )
    return tuple(str(row[0]) for row in rows)


def row_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        name: int(conn.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0])
        for name in table_names(conn)
    }


def content_digest(conn: sqlite3.Connection) -> str:
    """The same text for two databases with the same version and the same rows (Issue #138).

    Files cannot be compared instead: a backup is laid out differently from the database it was
    made of. Every table starts with its key, so sorting by the first column fixes the order."""
    digest = hashlib.sha256(str(schema_version(conn)).encode())
    for name in table_names(conn):
        digest.update(f"\n{name}\n".encode())
        for row in conn.execute(f'SELECT * FROM "{name}" ORDER BY 1'):
            digest.update(repr(row).encode())
    return digest.hexdigest()


def problems(conn: sqlite3.Connection) -> list[str]:
    """What SQLite's integrity check and foreign key check find; empty when all is well."""
    found = [str(row[0]) for row in conn.execute("PRAGMA integrity_check")]
    if found == ["ok"]:
        found = []
    for table, row_id, parent, _ in conn.execute("PRAGMA foreign_key_check"):
        found.append(f"row {row_id} of {table} points to a missing row of {parent}")
    return found


def check_version(conn: sqlite3.Connection, migrations: Sequence[Migration]) -> int:
    """The database's version; refuses one this program cannot work with. Changes nothing."""
    version = schema_version(conn)
    if version > len(migrations):
        raise SchemaTooNewError(
            f"the database has version {version}, this program knows versions up to "
            f"{len(migrations)}. A newer program has upgraded it: run the newer code (git pull), "
            "or restore a backup made before the upgrade (its name contains -pre-v)."
        )
    if version == 0 and table_names(conn):
        raise LocalDatabaseError(
            "the file has tables but no version number, so this program did not create it"
        )
    return version


def migrate(conn: sqlite3.Connection, migrations: Sequence[Migration]) -> int:
    """Run the scripts the database has not run yet; return how many ran.

    The caller backs up first (`maintain.open_for_writing`). Foreign keys are off meanwhile, as
    SQLite asks for when a table is rebuilt, and checked before each commit."""
    version = check_version(conn, migrations)
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        for migration in migrations[version:]:
            with transaction(conn):
                conn.executescript(migration.sql)
                broken = conn.execute("PRAGMA foreign_key_check").fetchall()
                if broken:
                    raise LocalDatabaseError(
                        f"script {migration.name} leaves {len(broken)} row(s) pointing to "
                        "missing rows; the database is unchanged"
                    )
                conn.execute(f"PRAGMA user_version = {migration.version}")
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    return len(migrations) - version
