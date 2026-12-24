-- Version 2: what archiving creatures automatically needs (Issue #127).
--
-- A candidate may lack its name (it could not be read for sure, or the program runs without text
-- recognition) or its level (a numeral nobody has cut out yet); a confirmed creature has both. SQLite
-- cannot drop a NOT NULL, so the table is built again. Without a name the picture of the name tells
-- two candidates apart, because one name is drawn with the same pixels every time.
CREATE TABLE monsters_new (
  monster_id INTEGER PRIMARY KEY,
  name TEXT CHECK (name <> ''),
  tier INTEGER CHECK (tier BETWEEN 1 AND 8),
  status TEXT NOT NULL DEFAULT 'candidate' CHECK (status IN ('candidate', 'confirmed', 'merged')),
  merged_into INTEGER REFERENCES monsters (monster_id),
  name_image_id INTEGER REFERENCES images (image_id),
  first_seen_at TEXT NOT NULL CHECK (first_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  last_seen_at TEXT NOT NULL CHECK (last_seen_at GLOB '????-??-??T??:??:??.???+00:00'),
  UNIQUE (name, tier),
  CHECK ((status = 'merged') = (merged_into IS NOT NULL)),
  CHECK (merged_into <> monster_id),
  CHECK (status <> 'confirmed' OR (name IS NOT NULL AND tier IS NOT NULL))
) STRICT;

INSERT INTO monsters_new (
  monster_id, name, tier, status, merged_into, name_image_id, first_seen_at, last_seen_at
)
SELECT monster_id, name, tier, status, merged_into, name_image_id, first_seen_at, last_seen_at
FROM monsters;

DROP TABLE monsters;

ALTER TABLE monsters_new RENAME TO monsters;

-- Who lost health first: the number of encounters the creature opened says whether it attacks.
ALTER TABLE encounters ADD COLUMN first_blow TEXT CHECK (first_blow IN ('us', 'target'));

-- One reading can show two pictures: the name (image_id) and the portrait.
ALTER TABLE observations ADD COLUMN portrait_id INTEGER REFERENCES images (image_id);
