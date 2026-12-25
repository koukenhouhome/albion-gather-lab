-- Sample rows for a database of version 2 (Issue #127): as v1.sql, and what version 2 adds: candidates
-- without a name or a level, who struck first, and the portrait of a reading.
INSERT INTO runs (run_id, started_at, ended_at, commit_sha, tree_version, params_json) VALUES
  ('20261224-225347-97d6', '2026-12-24T13:53:47.000+00:00', '2026-12-24T14:20:00.000+00:00', 'a666acf', 9, '{"agent":{"stuck_s":1.5}}'),
  ('20261225-090000-0001', '2026-12-25T00:00:00.000+00:00', NULL, NULL, NULL, NULL);
INSERT INTO maps (map_id, name, tier, first_seen_at, last_seen_at) VALUES
  (1, '样本地图', 3, '2026-12-24T13:54:00.000+00:00', '2026-12-24T14:10:00.000+00:00');
INSERT INTO images (image_id, sha256, kind, width, height, created_at) VALUES
  (1, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855', 'monster_portrait', 64, 64, '2026-12-24T13:55:00.000+00:00');
INSERT INTO characters (character_id, name, first_seen_at, last_seen_at) VALUES
  (1, 'SampleHero', '2026-12-24T13:54:00.000+00:00', '2026-12-24T14:10:00.000+00:00');
INSERT INTO character_versions (character_id, max_hp, max_mp, portrait_id, first_seen_at, last_seen_at) VALUES
  (1, 2305, 351, NULL, '2026-12-24T13:54:00.000+00:00', '2026-12-24T14:00:00.000+00:00'),
  (1, 2307, 352, NULL, '2026-12-24T14:00:00.000+00:00', '2026-12-24T14:10:00.000+00:00');
INSERT INTO monsters (monster_id, name, tier, status, merged_into, name_image_id, first_seen_at, last_seen_at) VALUES
  (1, '偷猎者', 3, 'confirmed', NULL, NULL, '2026-12-24T13:55:00.000+00:00', '2026-12-24T14:05:00.000+00:00'),
  (2, '偷猪者', 3, 'merged', 1, NULL, '2026-12-24T13:56:00.000+00:00', '2026-12-24T13:56:00.000+00:00'),
  (3, NULL, 3, 'candidate', NULL, 1, '2026-12-24T13:57:00.000+00:00', '2026-12-24T13:57:00.000+00:00'),
  (4, NULL, NULL, 'candidate', NULL, 1, '2026-12-24T13:58:00.000+00:00', '2026-12-24T13:58:00.000+00:00');
INSERT INTO monster_versions (monster_id, max_hp, max_mp, portrait_id, first_seen_at, last_seen_at) VALUES
  (1, 480, 138, 1, '2026-12-24T13:55:00.000+00:00', '2026-12-24T14:05:00.000+00:00');
INSERT INTO encounters (encounter_id, run_id, map_id, monster_id, started_at, ended_at, outcome, attacked_us, damage_taken, attacks_made, first_blow, first_frame_id, last_frame_id) VALUES
  (1, '20261224-225347-97d6', 1, 1, '2026-12-24T13:55:00.000+00:00', '2026-12-24T13:55:30.000+00:00', 'target_gone', 1, 120, 4, 'target', 134, 200);
INSERT INTO observations (run_id, frame_id, subject, seen_at, name_raw, name_conf, tier, hp, max_hp, mp, max_mp, image_id, portrait_id, monster_id, character_id, encounter_id, reader_version) VALUES
  ('20261224-225347-97d6', 134, 'target', '2026-12-24T13:55:00.000+00:00', '偷猎者', 0.97, 3, 480, 480, 138, 138, 1, 1, 1, NULL, 1, 'sample-1'),
  ('20261224-225347-97d6', 134, 'self', '2026-12-24T13:55:00.000+00:00', 'SampleHero', 0.99, NULL, 2305, 2305, 351, 351, NULL, NULL, NULL, 1, 1, 'sample-1');
