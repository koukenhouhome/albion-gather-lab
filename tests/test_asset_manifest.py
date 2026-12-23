"""The repository's asset manifest is valid and complete (Issue #8, criteria 1, 3 and 4).

Everything except the last test reads only repository files, so it runs in CI. The last test
checks the real files in AGL_DATA_ROOT and is skipped where they are absent (ADR 0006). It hashes
about 10 GB, so it is marked slow and `npm run verify` deselects it (Issue #76); run it with
`npm run assets:verify` or `uv run pytest -m slow` after adding or changing assets.
"""

import os
import re
from pathlib import Path

import pytest

from agl_contracts.assets import (
    DATA_ROOT_ENV,
    MANIFEST_PATH,
    DatasetAsset,
    ModelAsset,
    RecordingAsset,
    load_listing,
    load_manifest,
    repository_root,
    verify_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / MANIFEST_PATH
# Sections every model card has (ADR 0006, decision 3).
MODEL_CARD_SECTIONS = ("训练数据", "训练配置", "评估结果", "已知局限", "许可证")


def test_manifest_loads_and_resolves_to_this_repository() -> None:
    load_manifest(MANIFEST)
    assert repository_root(MANIFEST) == ROOT


def test_v2_and_its_training_data_are_registered() -> None:
    manifest = load_manifest(MANIFEST)
    model = manifest.get("tin_ore_v2")
    assert isinstance(model, ModelAsset)
    assert model.sha256 == "b6952cec960e044338d9cdd229b81b44870c6669f21cf32f9f7cefb6b4f5c37d"
    assert model.trained_on == ("tin_ore_state_v2",)
    assert isinstance(manifest.get("tin_ore_state_v2"), DatasetAsset)


@pytest.mark.parametrize(
    "asset", load_manifest(MANIFEST).assets, ids=lambda asset: str(getattr(asset, "id", asset))
)
def test_repository_files_of_each_asset_are_consistent(
    asset: ModelAsset | DatasetAsset | RecordingAsset,
) -> None:
    if isinstance(asset, ModelAsset):
        card = (ROOT / asset.model_card).read_text(encoding="utf-8")
        headings = re.findall(r"^## (.+)$", card, flags=re.MULTILINE)
        for section in MODEL_CARD_SECTIONS:
            assert any(h.startswith(section) for h in headings), f"no '## {section}' section"
        assert asset.sha256 in card
    else:
        load_listing(asset, ROOT)


@pytest.mark.slow
def test_real_assets_match_the_manifest() -> None:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value:
        pytest.skip(f"{DATA_ROOT_ENV} is not set (no local assets, e.g. in CI)")
    data_root = Path(value)
    manifest = load_manifest(MANIFEST)
    present = [a.id for a in manifest.assets if (data_root / a.path).exists()]
    if not present:
        pytest.skip(f"none of the registered assets is in {data_root}")
    reports = verify_manifest(manifest, data_root, ROOT, present)
    assert {r.asset_id: r.findings for r in reports if not r.ok} == {}
