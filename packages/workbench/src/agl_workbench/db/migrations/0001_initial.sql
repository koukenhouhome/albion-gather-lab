-- Version 1: runs, maps, images, characters, monsters, encounters and raw readings (Issue #137).
--
-- Never edit a script that has been merged; add a new one (docs/modules/database.md). The program
-- runs each script in one transaction, so there is no BEGIN, COMMIT or PRAGMA here.
--
-- Times are UTC with milliseconds, e.g. 2026-12-24T16:30:45.123+00:00: one format, so that text
-- order is time order. CHECK lists values only where new ones are not expected, because SQLite
-- cannot change a CHECK without rebuilding the table.

CREATE TABLE runs (
  run_id TEXT NOT NULL PRIMARY KEY,
  started_at TEXT NOT NULL CHECK (started_at GLOB '????-??-??T??:??:??.???+00:00'),
  ended_at TEXT CHECK (ended_at GLOB '????-??-??T??:??:??.???+00:00'),
  commit_sha TEXT,
  tree_version INTEGER,
  params_json TEXT CHECK (json_valid(params_json))
) STRICT;

CREATE TABLE maps (
  map_id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE CHECK (name <> ''),
  tier INTEGER CHECK (tier BETWEEN 1 AND 8),
  first_seen_at TEXT NOT NULL CHECK (first_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  last_seen_at TEXT NOT NULL CHECK (last_seen_at GLOB '????-??-??T??:??:??.???+00:00')
) STRICT;

CREATE TABLE images (
  image_id INTEGER PRIMARY KEY,
  sha256 TEXT NOT NULL UNIQUE CHECK (length(sha256) = 64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
  kind TEXT NOT NULL,
  path TEXT NOT NULL
    GENERATED ALWAYS AS ('images/' || substr(sha256, 1, 2) || '/' || sha256 || '.png') VIRTUAL,
  width INTEGER NOT NULL CHECK (width > 0),
  height INTEGER NOT NULL CHECK (height > 0),
  created_at TEXT NOT NULL CHECK (created_at GLOB '????-??-??T??:??:??.???+00:00')
) STRICT;

CREATE TABLE characters (
  character_id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE CHECK (name <> ''),
  first_seen_at TEXT NOT NULL CHECK (first_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  last_seen_at TEXT NOT NULL CHECK (last_seen_at GLOB '????-??-??T??:??:??.???+00:00')
) STRICT;

CREATE TABLE character_versions (
  version_id INTEGER PRIMARY KEY,
  character_id INTEGER NOT NULL REFERENCES characters (character_id),
  max_hp INTEGER NOT NULL CHECK (max_hp > 0),
  max_mp INTEGER NOT NULL CHECK (max_mp >= 0),
  portrait_id INTEGER REFERENCES images (image_id),
  first_seen_at TEXT NOT NULL CHECK (first_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  last_seen_at TEXT NOT NULL CHECK (last_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  UNIQUE (character_id, first_seen_at)
) STRICT;

CREATE TABLE monsters (
  monster_id INTEGER PRIMARY KEY,
  name TEXT NOT NULL CHECK (name <> ''),
  tier INTEGER NOT NULL CHECK (tier BETWEEN 1 AND 8),
  status TEXT NOT NULL DEFAULT 'candidate' CHECK (status IN ('candidate', 'confirmed', 'merged')),
  merged_into INTEGER REFERENCES monsters (monster_id),
  name_image_id INTEGER REFERENCES images (image_id),
  first_seen_at TEXT NOT NULL CHECK (first_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  last_seen_at TEXT NOT NULL CHECK (last_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  UNIQUE (name, tier),
  CHECK ((status = 'merged') = (merged_into IS NOT NULL)),
  CHECK (merged_into <> monster_id)
) STRICT;

CREATE TABLE monster_versions (
  version_id INTEGER PRIMARY KEY,
  monster_id INTEGER NOT NULL REFERENCES monsters (monster_id),
  max_hp INTEGER NOT NULL CHECK (max_hp > 0),
  max_mp INTEGER NOT NULL CHECK (max_mp >= 0),
  portrait_id INTEGER REFERENCES images (image_id),
  first_seen_at TEXT NOT NULL CHECK (first_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  last_seen_at TEXT NOT NULL CHECK (last_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  UNIQUE (monster_id, first_seen_at)
) STRICT;

CREATE TABLE encounters (
  encounter_id INTEGER PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs (run_id),
  map_id INTEGER REFERENCES maps (map_id),
  monster_id INTEGER REFERENCES monsters (monster_id),
  started_at TEXT NOT NULL CHECK (started_at GLOB '????-??-??T??:??:??.???+00:00'),
  ended_at TEXT CHECK (ended_at GLOB '????-??-??T??:??:??.???+00:00'),
  outcome TEXT,
  attacked_us INTEGER CHECK (attacked_us IN (0, 1)),
  damage_taken INTEGER CHECK (damage_taken >= 0),
  attacks_made INTEGER CHECK (attacks_made >= 0),
  first_frame_id INTEGER NOT NULL,
  last_frame_id INTEGER CHECK (last_frame_id >= first_frame_id),
  UNIQUE (run_id, first_frame_id)
) STRICT;

CREATE INDEX encounters_monster ON encounters (monster_id);

CREATE TABLE observations (
  observation_id INTEGER PRIMARY KEY,
  run_id TEXT NOT NULL REFERENCES runs (run_id),
  frame_id INTEGER NOT NULL,
  subject TEXT NOT NULL CHECK (subject IN ('target', 'self')),
  seen_at TEXT NOT NULL CHECK (seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  name_raw TEXT,
  name_conf REAL CHECK (name_conf BETWEEN 0 AND 1),
  tier INTEGER,
  hp INTEGER,
  max_hp INTEGER,
  mp INTEGER,
  max_mp INTEGER,
  image_id INTEGER REFERENCES images (image_id),
  monster_id INTEGER REFERENCES monsters (monster_id),
  character_id INTEGER REFERENCES characters (character_id),
  encounter_id INTEGER REFERENCES encounters (encounter_id),
  reader_version TEXT,
  UNIQUE (run_id, frame_id, subject),
  CHECK (monster_id IS NULL OR character_id IS NULL)
) STRICT;

CREATE INDEX observations_encounter ON observations (encounter_id);

CREATE INDEX observations_monster ON observations (monster_id);
