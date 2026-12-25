"""Looks in order -> encounters, their readings, and what they say about the target (Issue #127).

`Archivist` is plain logic: it opens no file and starts no thread. The live workbench and the import
of recordings give it the same `Look`s and get the same encounters. What it finds it hands to
`submit` as jobs for the database; a job that is refused is lost, and later ones do not need it.
"""

from collections import Counter, deque
from collections.abc import Callable
from datetime import datetime
from typing import Final

from agl_agent.ocr import CheckedName
from agl_agent.state.combat import same_portrait
from agl_contracts import Gauge, HitEvent, TargetReading
from agl_workbench.archive.evidence import (
    EncounterKey,
    Ending,
    FirstBlow,
    Look,
    Outcome,
    Picture,
    PlayerFacts,
    Row,
    TargetFacts,
    portrait_picture,
)
from agl_workbench.archive.names import NameReader
from agl_workbench.archive.store import ArchiveStore
from agl_workbench.db.records import Job

GONE_S: Final = 2.0
"""An encounter is over when the target frame has been away this long."""
STABLE_LOOKS: Final = 5
"""How many looks must read the same level, and the same maxima, before they count."""
NAME_LOOKS: Final = 2
"""How many looks must show the same plate before it is read, or taken for another target."""
CALM_S: Final = 0.5
"""A portrait that has not changed by one pixel for this long is at rest: the red of a hit is
brightest at once and then fades, all within half a second."""
SAME_READING_S: Final = 0.5
"""How often a reading that did not change is stored again."""
FLUSH_S: Final = 1.0
"""How long readings are collected before they are written together."""
PATIENCE_S: Final = 3.0
"""How long after the first look incomplete evidence is filed all the same, as a candidate."""
HIT_BEFORE_S: Final = 1.0
"""A hit this shortly before the target frame came up belongs to the encounter: an attacker's frame
appears a moment after its first blow (docs/game/combat.md)."""
PLAYER_EVERY_S: Final = 60.0
"""How often "last seen" of an unchanged player is worth writing."""

type Submit = Callable[[Job], bool]
type CurrentMap = Callable[[], str | None]


def no_map() -> str | None:
    """Until somebody reads the zone's name (Issue #92)."""
    return None


class Archivist:
    """One per run of the workbench or per recording. Feed it looks in order; not thread-safe."""

    def __init__(
        self,
        run_id: str,
        submit: Submit,
        store: ArchiveStore,
        names: NameReader,
        *,
        current_map: CurrentMap = no_map,
    ) -> None:
        self._run_id = run_id
        self._submit = submit
        self._store = store
        self._names = names
        self._current_map = current_map
        self._encounter: _Encounter | None = None
        self._other: Look | None = None
        """The last look, when it showed another target than the encounter's."""
        self._loose_hits: deque[HitEvent] = deque(maxlen=8)
        """Hits that belong to no encounter so far."""
        self._player = _Player(run_id, submit, store, names)
        self.encounters = 0
        """How many began."""

    def look(self, look: Look) -> None:
        self._player.look(look)
        now = look.reading.ts.monotonic_ns
        met = self._encounter
        if met is not None and now - met.last_ns >= GONE_S * 1e9:
            self._end(Outcome.CUT_OFF if look.reading.situation is None else Outcome.TARGET_GONE)
            met = None
        for hit in look.hits:
            if met is not None and (hit.target_shown or met.has(hit)):
                met.add_hit(hit)
            else:  # while the target frame is away, somebody else may have struck
                self._loose_hits.append(hit)
        target = look.reading.target
        if target is None or look.name is None or look.portrait is None:
            self._other = None
            return
        name, portrait = Picture(look.name), portrait_picture(look.portrait)
        if met is None:
            met = self._begin(look, name)
        elif not met.is_same(name, target):
            other, self._other = self._other, look
            if other is None or other.name is None or not name.like(Picture(other.name)):
                return  # once is no proof: something may have been drawn over the plate
            self._end(Outcome.TARGET_CHANGED)
            met = self._begin(other, name)
            if other.reading.target is not None and other.portrait is not None:
                met.add(other, other.reading.target, portrait_picture(other.portrait))
        self._other = None
        met.add(look, target, portrait)
        if met.looks >= NAME_LOOKS and met.name is None:
            met.name = self._names.read(met.picture)
        self._write(met, now)

    def close(self) -> None:
        """No more looks: the run or the recording is over."""
        self._end(Outcome.CUT_OFF)

    def _begin(self, look: Look, name: Picture) -> _Encounter:
        self.encounters += 1
        reading = look.reading
        key = EncounterKey(
            self._run_id, reading.frame.frame_id, look.seen, map_name=self._current_map()
        )
        met = self._encounter = _Encounter(key, name, reading.ts.monotonic_ns, look.seen)
        since = met.started_ns - HIT_BEFORE_S * 1e9
        for hit in self._loose_hits:
            if hit.ts.monotonic_ns >= since:
                met.add_hit(hit)
        self._loose_hits.clear()
        return met

    def _write(self, met: _Encounter, now: int) -> None:
        """Hand over what is due: the readings once a second, the evidence when it is complete, or
        has grown, or has been waited for long enough."""
        due = now - met.written_ns >= FLUSH_S * 1e9
        if due:
            self._flush(met)
            met.written_ns = now
        facts = met.facts()
        if facts is None or facts.identity == met.filed:
            return
        first = met.filed is None and facts.complete
        if first or (due and (facts.complete or now - met.started_ns >= PATIENCE_S * 1e9)):
            self._file(met, facts)

    def _file(self, met: _Encounter, facts: TargetFacts) -> None:
        self._flush(met)
        if self._submit(self._store.file(met.key, facts)):
            met.filed = facts.identity
            self._submit(self._store.refresh)

    def _flush(self, met: _Encounter) -> None:
        if met.rows:
            rows, met.rows = tuple(met.rows), []
            self._submit(self._store.note(met.key, rows, met.picture, met.calm, met.name))

    def _end(self, outcome: Outcome) -> None:
        """`outcome` is what the last look says, unless the target had no health left."""
        met, self._encounter = self._encounter, None
        if met is None:
            return
        self._flush(met)
        facts = met.facts()
        if facts is not None:  # also when filed already, for the time it was last seen
            self._file(met, facts)
        self._submit(
            self._store.finish(
                met.key,
                met.ending(outcome if met.hp != 0 else Outcome.DEFEATED),
                met.facts(least=1),
            )
        )


class _Encounter:
    """What the looks at one target have shown so far."""

    def __init__(self, key: EncounterKey, picture: Picture, now: int, seen: datetime) -> None:
        self.key = key
        self.picture = picture
        self.name: CheckedName | None = None
        self.started_ns = self.last_ns = self.written_ns = now
        self.last_seen = seen
        self.last_frame = key.first_frame
        self.looks = 0
        self.rows: list[Row] = []
        self.filed: tuple[object, ...] | None = None
        """The identity of the evidence filed last."""
        self.hp: int | None = None
        """The target's last health that could be read."""
        self._limits: Counter[tuple[int, int]] = Counter()
        self._tiers: Counter[int] = Counter()
        self._still: tuple[Picture, int] | None = None
        """The portrait shown now and since when."""
        self._at_rest: list[tuple[Picture, int]] = []
        """The portraits that stood still, and for how many looks each."""
        self._stored: tuple[tuple[int | None, ...], int] | None = None
        self._hits: dict[str, HitEvent] = {}
        self._struck = 0
        self._first_blow: FirstBlow | None = None
        self._blow_told = False
        """`_first_blow` is final."""

    def is_same(self, name: Picture, target: TargetReading) -> bool:
        """Whether this may still be the encounter's target. Two of a kind look the same: changing
        from one to the other is not noticed."""
        if not name.like(self.picture):
            return False
        limits, settled = _limits(target), _agreed(self._limits, STABLE_LOOKS)
        return limits is None or settled is None or limits == settled

    def has(self, hit: HitEvent) -> bool:
        """Whether an earlier revision of it was added."""
        return hit.hit_id in self._hits

    def add_hit(self, hit: HitEvent) -> None:
        # The damage may only come with a later revision, when the numbers can be read again.
        if hit.damage is not None and not self._blow_told:
            self._first_blow, self._blow_told = FirstBlow.TARGET, True
        self._hits[hit.hit_id] = hit

    def add(self, look: Look, target: TargetReading, portrait: Picture) -> None:
        reading = look.reading
        self.last_ns, self.last_seen = reading.ts.monotonic_ns, look.seen
        self.last_frame = reading.frame.frame_id
        self.looks += 1
        if (limits := _limits(target)) is not None:
            self._limits[limits] += 1
        if target.level is not None:
            self._tiers[target.level] += 1
        self._watch_health(target.hp, struck_now=any(hit.damage for hit in look.hits))
        self._watch_portrait(portrait, self.last_ns)
        values = (
            target.level,
            target.hp.current,
            target.hp.maximum,
            target.mp.current,
            target.mp.maximum,
        )
        stored = self._stored
        if (
            stored is not None
            and stored[0] == values
            and self.last_ns - stored[1] < SAME_READING_S * 1e9
        ):
            return
        self._stored = (values, self.last_ns)
        calm = self.calm
        self.rows.append(
            Row(
                self.last_frame,
                look.seen,
                *values,
                calm=calm is not None and calm.like(portrait),
                reader=f"{reading.detector}/{reading.version}",
            )
        )

    def _watch_health(self, hp: Gauge, *, struck_now: bool) -> None:
        if hp.current is None or hp.maximum is None:
            return
        before, self.hp = self.hp, hp.current
        if before is None:
            if hp.current < hp.maximum:  # the fight was on already: nobody saw who began
                self._first_blow, self._blow_told = None, True
            return
        if hp.current < before:
            self._struck += 1
            if not self._blow_told:
                self._first_blow, self._blow_told = FirstBlow.US, True
            elif struck_now and self._struck == 1 and len(self._hits) == 1:
                self._first_blow = None  # both in the same look

    def _watch_portrait(self, portrait: Picture, now: int) -> None:
        still = self._still
        if still is None or not still[0].like(portrait):
            self._still = (portrait, now)
        elif now - still[1] >= CALM_S * 1e9:
            for index, (known, looks) in enumerate(self._at_rest):
                if known.like(portrait):
                    self._at_rest[index] = (known, looks + 1)
                    return
            self._at_rest.append((portrait, 1))

    @property
    def calm(self) -> Picture | None:
        """The portrait at rest: the one that stood still the longest."""
        return max(self._at_rest, key=lambda entry: entry[1])[0] if self._at_rest else None

    def facts(self, least: int = STABLE_LOOKS) -> TargetFacts | None:
        """What at least `least` looks agree on; None while they do not agree on the maxima."""
        limits = _agreed(self._limits, least)
        if limits is None:
            return None
        return TargetFacts(
            picture=self.picture,
            name=self.name,
            tier=_agreed(self._tiers, least),
            max_hp=limits[0],
            max_mp=limits[1],
            portrait=self.calm,
            first_seen=self.key.started,
            last_seen=self.last_seen,
            last_frame=self.last_frame,
        )

    def ending(self, outcome: Outcome) -> Ending:
        damage = sum(hit.damage or 0 for hit in self._hits.values())
        known = outcome is not Outcome.CUT_OFF and self.hp is not None
        return Ending(
            ended=self.last_seen,
            last_frame=self.last_frame,
            outcome=outcome,
            attacked_us=True if damage else False if known else None,
            damage_taken=damage,
            attacks_made=self._struck,
            first_blow=self._first_blow,
        )


def _limits(target: TargetReading) -> tuple[int, int] | None:
    if target.hp.maximum is None or target.mp.maximum is None or target.hp.maximum == 0:
        return None
    return target.hp.maximum, target.mp.maximum


def _agreed[T](votes: Counter[T], least: int) -> T | None:
    """The value most looks read, if at least `least` did."""
    if not votes:
        return None
    value, count = votes.most_common(1)[0]
    return value if count >= least else None


class _Player:
    """The player's own avatar and maxima, looked at only while nothing is going on: in a fight the
    portrait glows, and after a hit it is red."""

    def __init__(self, run_id: str, submit: Submit, store: ArchiveStore, names: NameReader) -> None:
        self._run_id = run_id
        self._submit = submit
        self._store = store
        self._names = names
        self._seen: tuple[tuple[object, ...], int] | None = None
        """What the last looks agree on, and how many they are."""
        self._written: tuple[tuple[object, ...], int] | None = None

    def look(self, look: Look) -> None:
        reading, baseline = look.reading, look.baseline
        hp, mp = reading.hp, reading.mp
        if look.own_name is None or look.own_portrait is None or baseline is None:
            return
        if hp is None or hp.current is None or hp.maximum is None or not hp.maximum:
            return
        if mp is None or mp.current is None or mp.maximum is None:
            return
        if not same_portrait(look.own_portrait, baseline.portrait):
            self._seen = None  # fading, or another avatar whose baseline is not taken yet
            return
        what = (baseline.record.baseline_id, hp.maximum, mp.maximum)
        count = self._seen[1] + 1 if self._seen is not None and self._seen[0] == what else 1
        self._seen = (what, count)
        now = reading.ts.monotonic_ns
        written = self._written
        if count < STABLE_LOOKS or (
            written is not None and written[0] == what and now - written[1] < PLAYER_EVERY_S * 1e9
        ):
            return
        self._written = (what, now)
        facts = PlayerFacts(
            run_id=self._run_id,
            frame_id=reading.frame.frame_id,
            seen=look.seen,
            name=self._names.read(Picture(look.own_name)),
            portrait=portrait_picture(baseline.portrait),
            hp=hp.current,
            max_hp=hp.maximum,
            mp=mp.current,
            max_mp=mp.maximum,
            reader=f"{reading.detector}/{reading.version}",
        )
        self._submit(self._store.player(facts))
