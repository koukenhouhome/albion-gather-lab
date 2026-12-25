"""`catalog.toml` against the code (Issue #153, criterion 3): nothing left out, nothing left over,
and every reliability with a file to back it."""

from pathlib import Path

import pytest

from agl_agent.node_done import LIVE_LABELS
from agl_agent.nodes.testing import FAKE_NAMES
from agl_agent.state import GAME_TREE
from agl_contracts.assets import repository_root
from agl_workbench.catalog import (
    CATALOG_PATH,
    RULES,
    CatalogError,
    Family,
    Level,
    default_settings,
    load_catalog,
    problems,
    tree_layers,
)

ROOT = Path(__file__).parents[3]


def test_the_catalog_and_the_code_agree() -> None:
    catalog = load_catalog()
    assert problems(catalog) == []
    assert {family: len(rules) for family, rules in catalog.rules.items()} == {
        "gather": 22,
        "fight": 14,
        "defence": 10,
    }


@pytest.mark.parametrize("family", ["gather", "fight", "defence"])
def test_a_rule_added_removed_or_renamed_is_named(family: Family) -> None:
    catalog = load_catalog()
    names = RULES[family]
    assert problems(catalog, rules={**RULES, family: (*names, "brand_new")}) == [
        f"{family} rule brand_new has no text"
    ]
    assert problems(catalog, rules={**RULES, family: names[1:]}) == [
        f"{family} rule {names[0]} is not in the code"
    ]
    renamed = problems(catalog, rules={**RULES, family: ("renamed", *names[1:])})
    assert renamed == [
        f"{family} rule renamed has no text",
        f"{family} rule {names[0]} is not in the code",
    ]


def test_a_state_or_a_layer_added_or_removed_is_named() -> None:
    catalog = load_catalog()
    layers = {name: [s.name for s in layer.states] for name, layer in tree_layers().items()}
    more = {**layers, "game": [*layers["game"], "swimming"]}
    assert problems(catalog, layers=more) == ["state game: swimming has no text"]
    fewer = {**layers, "game": [s for s in layers["game"] if s != "channeling"]}
    assert problems(catalog, layers=fewer) == ["state game: channeling is not in the code"]
    assert problems(catalog, layers={**layers, "weather": ["rain"]}) == [
        "layer weather has no text"
    ]


def test_a_setting_added_or_removed_is_named() -> None:
    catalog = load_catalog()
    names = list(default_settings().values())
    assert problems(catalog, settings=[*names, "gather.luck"]) == [
        "setting gather.luck has no text"
    ]
    assert problems(catalog, settings=[n for n in names if n != "fight.over_s"]) == [
        "setting fight.over_s is not in the code"
    ]


def test_every_piece_of_evidence_is_there() -> None:
    assert repository_root(ROOT / "assets" / "manifest.toml") == ROOT
    missing = [
        f"{key}: {path}"
        for key, reliability in load_catalog().reliabilities()
        for path in reliability.evidence
        if not (ROOT / path).is_file()
    ]
    assert missing == []


def test_the_labels_are_the_detectors() -> None:
    labels = {item.label for item in load_catalog().items.values() if item.label is not None}
    assert labels == set(FAKE_NAMES.values())  # those of `tin_ore_v2`
    assert labels >= LIVE_LABELS


def test_what_nobody_tested_does_not_claim_a_goal() -> None:
    """A level above `pending` names its score, and what only tuning sets have seen has none."""
    levels = {key: r.level for key, r in load_catalog().reliabilities()}
    for key in ("game.channeling", "combat.selected", "combat.fighting", "figures", "hits"):
        assert levels[key] is Level.PENDING
    assert levels["tin_after"] is Level.WEAK
    assert levels["other_nodes"] is Level.UNSUPPORTED
    assert levels["chat_line"] is Level.UNSUPPORTED  # until #142 records an open line


def edited(tmp_path: Path, old: str, new: str) -> Path:
    text = CATALOG_PATH.read_text("utf-8")
    assert text.count(old) >= 1, old
    path = tmp_path / "catalog.toml"
    path.write_text(text.replace(old, new, 1), "utf-8")
    return path


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ("[rules.gather.step_aside]", "[rules.gather.step_asid]", "gather rule step_aside has no"),
        ('level = "weak", score = "8/14"', 'level = "weak"', "tin_after: weak needs a score"),
        ('score = "27/27", tree_version = 4', 'score = "27/27"', "needs its tree_version"),
        ('when = "正在施法，', 'when = "正在施法 30 秒，', "put the number in params"),
        ('params = ["gather.max_give_ups"]', "params = []", "max_give_ups is shown nowhere"),
        ('group = "over"', 'group = "wait"', "no fight group wait"),
        ('about = "游戏窗口', 'abuot = "游戏窗口', "cannot be read"),
    ],
)
def test_a_wrong_file_is_refused_and_says_why(
    tmp_path: Path, old: str, new: str, said: str
) -> None:
    with pytest.raises(CatalogError, match=said):
        load_catalog(edited(tmp_path, old, new))


def test_a_score_of_an_older_tree_is_outdated() -> None:
    reliability = dict(load_catalog().reliabilities())["client.login"]
    assert reliability.outdated
    current = reliability.model_copy(update={"tree_version": GAME_TREE.version})
    assert not current.outdated
