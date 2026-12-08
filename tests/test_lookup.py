"""Unit tests for offline FSL MNI152 atlas lookup and Neurosynth client."""

import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from nvis.fsl_atlas import (
    FSLAtlasClient,
    FSLCoordinateResult,
    FSLRegionSearchResult,
)
from nvis.neurosynth import NeurosynthClient, NeurosynthResult


def test_fsl_coordinate_math_and_offline_query() -> None:
    """Verify MNI-to-voxel coordinate conversion and offline 20-atlas lookup.

    Parameters
    ------------
    None

    Returns
    --------
        None: NoneType object
            Asserts Left Amygdala decoding, region search, and 20-atlas list.
    """
    client: FSLAtlasClient = FSLAtlasClient()
    assert client.mni_to_voxel_coords(0.0, 0.0, 0.0) == (45, 63, 36)
    assert client.mni_to_voxel_coords(-24.0, -2.0, -20.0) == (57, 62, 26)
    assert client.mni_to_voxel_coords(300.0, 400.0, 500.0) is None

    if not client.is_available():
        pytest.skip("fsl_atlases.db not present on disk")

    atlases: list[dict[str, Any]] = client.list_atlases()
    assert len(atlases) == 20

    res: FSLCoordinateResult = client.query_coordinate(-24.0, -2.0, -20.0)
    assert len(res.hits) > 0
    assert any("amygdala" in h.region_name.lower() for h in res.hits)
    assert "### FSL Anatomy" in res.format_markdown()
    assert "MNI [-24.0, -2.0, -20.0]" in res.to_summary_text()

    matches: list[FSLRegionSearchResult] = client.search_regions("Insular Cortex")
    assert len(matches) > 0
    assert any(m.atlas_key == "HarvardOxford-Cortical" for m in matches)


def test_neurosynth_client_parse_cache_and_fallback(tmp_path: Path) -> None:
    """Verify Neurosynth JSON parsing, disk caching, and offline fallback.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts API parsing, cache reuse, and landmark fallback.
    """
    cache_dir: Path = tmp_path / "ns_cache"
    mock_payload: dict[str, Any] = {
        "data": [
            ["fusiform", "7.12", "0.65", "0.1", "5.2"],
            ["face", "12.45", "0.82", "0.3", "10.1"],
            ["bad_row", "-", "0.0", "0.0", "0.0"],
        ]
    }
    mock_resp: MagicMock = MagicMock()
    mock_resp.status = 200
    mock_resp.read.return_value = json.dumps(mock_payload).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_url:
        client: NeurosynthClient = NeurosynthClient(
            cache_dir=cache_dir, timeout_seconds=1.0
        )
        res1: NeurosynthResult = client.query(40.0, -50.0, -18.0, top_n=5)
        assert res1.source == "live_api"
        assert res1.associations[0].term == "face"
        assert mock_url.call_count == 1

        res2: NeurosynthResult = client.query(40.0, -50.0, -18.0, top_n=5)
        assert res2.source == "cached"
        assert mock_url.call_count == 1

    err = urllib.error.URLError("offline")
    with patch("urllib.request.urlopen", side_effect=err):
        fb_client: NeurosynthClient = NeurosynthClient(
            cache_dir=tmp_path / "ns_fb", timeout_seconds=0.1
        )
        fb_res: NeurosynthResult = fb_client.query(-24.0, -2.0, -20.0, top_n=4)
        assert fb_res.source == "landmark_fallback"
        assert any("amygdala" in a.term.lower() for a in fb_res.associations)
