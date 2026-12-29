"""Synthetic offline registry deploy-guard safety regression suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepcuts.errors import DeepcutsError
from deepcuts.publish import _room_version_timing_hashes, verify_registry_deploy_guard


def _write_json(path: Path, doc: object) -> None:
    path.write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def registry_check(tmp_path: Path):
    out, base = tmp_path / "out", tmp_path / "base"
    ev, lib = tmp_path / "fake_evals", tmp_path / "fake_library"
    for root in (out, base):
        (root / "rooms").mkdir(parents=True)
    ev.mkdir()
    lib.mkdir()
    _write_json(ev / "holdouts.json", {"holdouts": []})

    def room(official: float = 5.05) -> dict:
        def lines(start: float) -> list[dict]:
            return [
                {
                    "anchor": 5,
                    "words": [
                        {"text": "One", "start": start, "end": 5.55},
                        {"text": "two", "start": 5.6, "end": 6.1},
                    ],
                },
                {"anchor": 9, "words": [{"text": "three", "start": 9.05, "end": 9.55}]},
            ]

        doc: dict = {
            "meta": {
                "title": "Locked",
                "artist": "Synthetic",
                "duration": 20,
                "ear_verified": True,
            },
            "lines": lines(5.05),
            "default_lyrics_version": "transcribed",
            "versions": {
                "transcribed": {"lines": lines(5.05)},
                "official": {"lines": lines(official)},
            },
        }
        hashes = _room_version_timing_hashes(doc)
        doc["meta"]["ear_verified_timing_sha256"] = hashes["transcribed"]
        for key, entry in doc["versions"].items():
            entry["ear_verified_timing_sha256"] = hashes[key]
        return doc

    for root in (out, base):
        _write_json(
            root / "tracks.json",
            {
                "tracks": [
                    {
                        "artist": "Synthetic",
                        "title": "Locked",
                        "slug": "locked",
                        "ear_verified": True,
                    }
                ]
            },
        )
        _write_json(root / "rooms" / "locked.json", room())

    def check(allow=()):
        return verify_registry_deploy_guard(
            out,
            baseline_registry_root=base,
            library_root=lib,
            evals_root=ev,
            allowed_overwrite_ear_verified_slugs=allow,
        )

    assert check()["ok"]
    return base, out, room, check


def test_explicit_slug_and_sibling_control(registry_check) -> None:
    _, out, room, check = registry_check
    _write_json(out / "rooms" / "locked.json", room(5.35))
    with pytest.raises(DeepcutsError):
        check("different-room")
    assert check("locked")["ok"]


def test_baseline_missing_ear_verified_room_must_abort(registry_check) -> None:
    base, out, room, check = registry_check
    (base / "rooms" / "locked.json").unlink()
    _write_json(out / "rooms" / "locked.json", room(5.35))
    with pytest.raises(DeepcutsError):
        check()


def test_stale_nondefault_hash_must_abort_even_if_allowlisted(registry_check) -> None:
    _, out, room, check = registry_check
    doc = room()
    doc["versions"]["official"]["lines"][0]["words"][0]["start"] = 5.35
    _write_json(out / "rooms" / "locked.json", doc)
    with pytest.raises(DeepcutsError):
        check("locked")


def test_unlisted_rooms_must_pass_or_be_excluded_from_sync(registry_check) -> None:
    _, out, room, check = registry_check
    orphan = room(5.15)
    orphan["versions"]["official"]["lines"][0]["words"][0]["end"] = 5.95
    _write_json(out / "rooms" / "unlisted.json", orphan)
    with pytest.raises(DeepcutsError):
        check()


def test_empty_baseline_index_with_existing_locked_room_must_abort(registry_check) -> None:
    base, out, room, check = registry_check
    _write_json(base / "tracks.json", {"tracks": []})
    _write_json(out / "rooms" / "locked.json", room(5.35))
    with pytest.raises(DeepcutsError):
        check()


def test_skipped_synthetic_holdout_must_not_be_deployable(tmp_path: Path, registry_check) -> None:
    _, out, room, check = registry_check
    _write_json(
        tmp_path / "fake_evals" / "holdouts.json", {"holdouts": [{"song": "Synthetic - Example"}]}
    )
    tracks = json.loads((out / "tracks.json").read_text(encoding="utf-8"))
    tracks["tracks"].append(
        {"slug": "fake", "artist": "Synthetic", "title": "Example", "ear_verified": False}
    )
    _write_json(out / "tracks.json", tracks)
    doc = room()
    doc["meta"] = {
        "artist": "Synthetic",
        "title": "Example",
        "ear_verified": False,
        "duration": 20.0,
    }
    doc["versions"]["official"]["lines"][0]["words"][0]["end"] = 5.95
    _write_json(out / "rooms" / "fake.json", doc)
    with pytest.raises(DeepcutsError):
        check()


def test_grandfathered_live_permanent_holdout_requires_exact_baseline_parity(
    tmp_path: Path, registry_check
) -> None:
    base, out, room, check = registry_check
    _write_json(
        tmp_path / "fake_evals" / "holdouts.json",
        {"holdouts": [{"song": "Legacy - Live Holdout"}]},
    )
    entry = {
        "slug": "live-holdout",
        "artist": "Legacy",
        "title": "Live Holdout",
        "ear_verified": False,
    }
    doc = room()
    doc["meta"] = {
        "artist": "Legacy",
        "title": "Live Holdout",
        "ear_verified": False,
        "duration": 20.0,
    }
    for root in (base, out):
        td = json.loads((root / "tracks.json").read_text(encoding="utf-8"))
        td["tracks"].append(entry)
        _write_json(root / "tracks.json", td)
        _write_json(root / "rooms" / "live-holdout.json", doc)

    # Byte-identical already-live permanent holdout is grandfathered
    assert check()["ok"]

    # Modifying even a single timestamp on that holdout MUST block
    mutated = json.loads(json.dumps(doc))
    mutated["lines"][0]["words"][0]["start"] = 5.06
    mutated["versions"]["transcribed"]["lines"][0]["words"][0]["start"] = 5.06
    _write_json(out / "rooms" / "live-holdout.json", mutated)
    with pytest.raises(DeepcutsError, match="sealed"):
        check()

    # Prospective blind-freeze tracks are NEVER grandfathered even if identical to baseline
    _write_json(out / "rooms" / "live-holdout.json", doc)
    _write_json(
        tmp_path / "fake_evals" / "sealed_prospective_tracks.json",
        {"prospective_tracks": ["Legacy - Live Holdout"]},
    )
    _write_json(tmp_path / "fake_evals" / "holdouts.json", {"holdouts": []})
    with pytest.raises(DeepcutsError, match="sealed"):
        check()


def test_delta_acoustic_preflight_still_catches_structural_fails_on_unchanged_rooms(
    tmp_path: Path, registry_check
) -> None:
    base, out, room, check = registry_check
    res = check()
    assert res["acoustic_checked_count"] == 0
    assert res["acoustic_skipped_unchanged_count"] == 1

    # Even when an unchanged room is byte-identical to baseline, structural FAIL (overlap) MUST still block!
    bad = room()
    bad["lines"][0]["words"][0]["end"] = 5.95
    bad["versions"]["transcribed"]["lines"][0]["words"][0]["end"] = 5.95
    hashes = _room_version_timing_hashes(bad)
    bad["meta"]["ear_verified_timing_sha256"] = hashes["transcribed"]
    for k, entry in bad["versions"].items():
        entry["ear_verified_timing_sha256"] = hashes[k]
    for root in (base, out):
        _write_json(root / "rooms" / "locked.json", bad)
    with pytest.raises(DeepcutsError, match="room-JSON preflight"):
        check()

    # Modifying a room triggers full acoustic check on that room (acoustic_checked_count == 1)
    good = room()
    _write_json(base / "rooms" / "locked.json", good)
    _write_json(out / "rooms" / "locked.json", room(5.15))
    res_mod = check("locked")
    assert res_mod["acoustic_checked_count"] == 1
    assert res_mod["acoustic_skipped_unchanged_count"] == 0
