# ruff: noqa: E402
"""Phase 9.7.1 Adversarial & Property-Based Audit Regression Suite (38 checks).

Covers all engine integrity invariants surfaced by Astra's Phase 9.7 audit:
- Exact integer-millisecond feasible-base decoding (`exact_40ms` IEEE-754 float boundary + `<40ms` base preservation)
  and all-pairs directional (`max(0, e_i - s_j)`) + physical (`max(0, min(e_i, e_j) - max(s_i, s_j))`) overlap
  non-enlargement across 576 random backward-jump & `line_guard` rollback trials.
- Cross-line editorial parenthesis invariance in Stage 9.4A + Phase 9.6 / 9.7 (`role` / `audio_route` / `(...)`).
- Partial `None` / `NaN` base and Nano word preservation without neighbor corruption.
- 4-argument near-phonetic Free-ASR cue wiring (`extract_phonetic_onset_asr_cues`).
- Uncovered window-family (`win`) missingness masking (`0` duplicate full-song Nano votes).
- Independent lead/backing stem-gain shift equivariance near quiet breath thresholds (`+6 dB` lead shift).
- Nested outer-fold held-out target isolation and `Pipeline.align` same-path bundle-calibration cache invalidation.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_phase97_joint_span_seam_benchmark import _nested_fold_worker

from deepcuts import acoustic_stem_chooser as p96
from deepcuts import endpoint_chooser as p95
from deepcuts import joint_span_seam_viterbi as p97
from deepcuts.config import Config
from deepcuts.dual_lane import count_evaluation_lane_overlaps
from deepcuts.models import Line, StemSet, Word
from deepcuts.pipeline import Pipeline
from deepcuts.seam_sequence_selector import extract_phonetic_onset_asr_cues
from test_phase96_acoustic_stem_chooser import _make_synthetic_profile


@pytest.fixture(scope="module")
def frozen_p96_p97_models():
    folder = REPO_ROOT / "evals" / "models"
    b96, sha = p96.FrozenAcousticStemChooserBundle.load(
        folder / "phase96_acoustic_stem_chooser_frozen.json"
    )
    b97, _ = p97.FrozenJointSpanSeamBundle.load(
        folder / "phase97_joint_span_seam_frozen.json",
        expected_parent_phase96_sha256=sha,
    )
    return b96, b97


def _mk_line(*entries: tuple[str, float | None, float | None]) -> Line:
    return Line(words=[Word(text=text, start=s, end=e) for text, s, e in entries])


def _run_chooser(
    models, version: int, base: list[Line], nano: list[Line], guard: float = 0.0
) -> list[Line]:
    b96, b97 = models
    args = (base, nano, None, [], _make_synthetic_profile())
    if version == 96:
        return p96.run_canonical_phase96_acoustic_stem_chooser(
            *args, replace(b96, line_guard_thresh=guard)
        ).lines
    return p97.run_canonical_phase97_joint_span_seam_viterbi(
        *args, b96, replace(b97, line_guard_thresh=guard)
    ).lines


def _span_values(lines: list[Line]) -> list[tuple[float | None, float | None]]:
    return [(w.start, w.end) for ln in lines for w in ln.words]


def _assert_all_pairs_directional_and_physical_non_enlarging(before, after, lanes) -> None:
    for a, b in combinations(range(len(before)), 2):
        if lanes[a] != lanes[b]:
            continue
        old_dir = max(0.0, float(before[a][1]) - float(before[b][0]))
        new_dir = max(0.0, float(after[a][1]) - float(after[b][0]))
        assert new_dir <= old_dir + 1e-7, ("directional", a, b, before, after)

        old_phys = max(
            0.0,
            min(float(before[a][1]), float(before[b][1]))
            - max(float(before[a][0]), float(before[b][0])),
        )
        new_phys = max(
            0.0,
            min(float(after[a][1]), float(after[b][1]))
            - max(float(after[a][0]), float(after[b][0])),
        )
        assert new_phys <= old_phys + 1e-7, ("physical", a, b, before, after)


@pytest.mark.parametrize("version", [96, 97])
@pytest.mark.parametrize("threshold", [0.0, 0.35])
@pytest.mark.parametrize("edge", [1.14, 1.12], ids=["exact_40ms", "compressed_20ms"])
def test_inherited_prefix_overlap_cannot_hide_a_new_pair(
    frozen_p96_p97_models, version: int, threshold: float, edge: float
) -> None:
    b = [_mk_line(("oh", 1.05, 1.55), ("oh", 1.10, edge), ("oh", edge, 1.85))]
    n = [_mk_line(("oh", 1.05, 1.55), ("oh", 1.10, 1.30), ("oh", edge, 1.85))]
    for w in b[0].words + n[0].words:
        w.acoustic_lane = 0
    old = _span_values(b)
    out = _run_chooser(frozen_p96_p97_models, version, b, n, threshold)
    assert count_evaluation_lane_overlaps(out, b)[0] <= count_evaluation_lane_overlaps(b, b)[0]
    _assert_all_pairs_directional_and_physical_non_enlarging(old, _span_values(out), [0, 0, 0])


@pytest.mark.parametrize("version", [96, 97])
@pytest.mark.parametrize("threshold", [0.0, 0.9])
def test_unrelated_parentheses_never_change_earlier_release(
    frozen_p96_p97_models, version: int, threshold: float
) -> None:
    def _one(styled: bool):
        tail = _mk_line(("rain", 4.2, 5.4), ("(shine)" if styled else "shine", 5.1, 6.1))
        b = [_mk_line(("blue", 1.40, 2.05), ("sky", 2.10, 3.55)), tail]
        n = [_mk_line(("blue", 1.0, 2.05), ("sky", 2.10, 3.55)), tail.model_copy(deep=True)]
        assert p96._infer_safe_word_lanes_for_song(b)[0] == [[0, 0], [0, 0]]
        return _span_values(_run_chooser(frozen_p96_p97_models, version, b, n, threshold))

    assert _one(False) == _one(True)


@pytest.mark.parametrize("version", [96, 97])
def test_role_and_route_do_not_set_lanes_or_timing(frozen_p96_p97_models, version: int) -> None:
    base = [
        _mk_line(("blue", 1.40, 2.05), ("sky", 2.10, 3.55)),
        _mk_line(("rain", 4.2, 5.4), ("shine", 5.1, 6.1)),
    ]
    nano = [
        _mk_line(("blue", 1.00, 2.05), ("sky", 2.10, 3.55)),
        base[-1].model_copy(deep=True),
    ]
    for seq in (base, nano):
        seq[-1].words[-1].acoustic_lane = 1
    old = _span_values(_run_chooser(frozen_p96_p97_models, version, base, nano))
    for route in ("auto", "sing", "keep"):
        for seq in (base, nano):
            for ln in seq:
                ln.role = "backing"
                ln.audio_route = route
                for w in ln.words:
                    w.role = "backing"
                    w.audio_route = route
        assert p96._infer_safe_word_lanes_for_song(base)[0] == [[0, 0], [0, 1]]
        assert old == _span_values(_run_chooser(frozen_p96_p97_models, version, base, nano))


@pytest.mark.parametrize("version", [96, 97])
@pytest.mark.parametrize(
    "s,e",
    [(None, None), (None, 2.0), (1.0, None), (float("nan"), 2.0), (1.0, float("nan"))],
)
def test_partial_word_preserved_and_neighbors_stay_legal(
    frozen_p96_p97_models, version: int, s: float | None, e: float | None
) -> None:
    bad = [_mk_line(("blue", 1.0, 1.2), ("missing", s, e), ("sky", 2.10, 3.55))]
    complete = [_mk_line(("blue", 1.4, 1.9), ("missing", 1.95, 2.0), ("sky", 2.10, 3.55))]
    for base, nano in ((bad, complete), (complete, bad)):
        y = _span_values(_run_chooser(frozen_p96_p97_models, version, base, nano, 0.35))
        assert y[0][0] < y[0][1] <= y[2][0] < y[2][1]  # type: ignore[operator]
        if base is bad:
            for a, b_val in zip(y[1], (s, e), strict=True):
                if b_val is None:
                    assert a is None
                else:
                    np.testing.assert_equal(a, b_val)
        else:
            assert np.isfinite(np.asarray(y, dtype=float)).all()


@pytest.mark.parametrize("version", [95, 96])
def test_near_phonetic_free_asr_is_offered_to_the_chooser(version: int) -> None:
    b = [_mk_line(("blue", 0.92, 1.9), ("sky", 2.1, 3.4))]
    n = [_mk_line(("blue", 1.0, 2.05), ("sky", 2.1, 3.4))]
    ch = [
        {"text": "blur", "start": 1.071, "end": 1.93},
        {"text": "sky", "start": 2.1, "end": 3.4},
    ]
    assert extract_phonetic_onset_asr_cues(b, n, ch, [[None, 2.10]])[0][0] == (1.071, 0.75)
    args = (b, n, {"chunks": ch}, [], _make_synthetic_profile())
    record = (
        p95.build_endpoint_lattice_features(*args)
        if version == 95
        else p96.build_phase96_dual_view_features(*args)[0]
    )
    owner, t, _ = record["S"]
    assert np.any((owner == 0) & np.isclose(t, 1.071)), t


@pytest.mark.parametrize("version", [96, 97])
def test_feasible_backward_jumps_and_guard_rollbacks(version: int) -> None:
    rng = np.random.default_rng(97169)
    for _ in range(96):
        nw = 10
        s = rng.integers(120, 8800, nw)
        e = s + rng.integers(60, 1350, nw)
        base = np.stack([s, e], 1) / 1000.0
        lane = rng.integers(0, 2, nw)
        record = {"base": base, "line": np.arange(nw) // 2, "lane": lane}
        pred = {}
        for name, seed in (("S", s), ("E", e)):
            t = (
                np.stack(
                    (seed, rng.integers(0, 10000, nw), rng.integers(0, 10000, nw)), axis=1
                ).ravel()
                / 1000.0
            )
            record[name] = (np.repeat(np.arange(nw), 3), t, None)
            pred[name + "_good"] = rng.uniform(size=len(t))
            pred[name + "_harm"] = rng.uniform(size=len(t))
        for th in (0.0, 0.2, 0.75):
            if version == 96:
                y = p96.decode_phase96_per_lane_endpoints(record, pred, line_guard_thresh=th)
            else:
                ss = {"span_slices": [0], "seam_slices": [0], "span_meta": [], "seam_meta": []}
                y = p97.decode_phase97_joint_span_seam_viterbi(
                    record, pred, ss, {}, line_guard_thresh=th
                )
            assert (y[:, 0] < y[:, 1]).all()
            _assert_all_pairs_directional_and_physical_non_enlarging(base, y, lane)


@pytest.mark.parametrize(
    "version,initial_end,nano_start,nano_end", [(96, 1.75, 1.40, 3.60), (97, 1.35, 2.10, 2.70)]
)
def test_independent_lead_gain_invariance_at_quiet_threshold(
    frozen_p96_p97_models, version: int, initial_end: float, nano_start: float, nano_end: float
) -> None:
    b96, b97 = frozen_p96_p97_models
    profile = _make_synthetic_profile()
    base = [Line(words=[Word(text="oh", start=0.82, end=initial_end)])]
    nano = [Line(words=[Word(text="oh", start=nano_start, end=nano_end)])]

    def _run_shift(add_db: float):
        lead = [(-46.0 if 1.0 <= i * 0.05 <= 3.60 else -68.0) + add_db for i in range(160)]
        kw = {"lead_levels_db": lead, "backing_levels_db": [-52.0] * 160}
        inputs = (base, nano, None, [], profile, b96)
        res = (
            p96.run_canonical_phase96_acoustic_stem_chooser(*inputs, **kw)
            if version == 96
            else p97.run_canonical_phase97_joint_span_seam_viterbi(*inputs, b97, **kw)
        )
        w = res.lines[0].words[0]
        return (w.start, w.end)

    assert _run_shift(0.0) == _run_shift(6.0)


@pytest.mark.parametrize("version", [95, 96])
def test_unexecuted_window_does_not_count_as_a_second_nano_vote(version: int) -> None:
    b = [Line(words=[Word(text="oh", start=1.10, end=1.90)])]
    n = [Line(words=[Word(text="oh", start=1.40, end=2.30)])]
    args = (b, n, None, [], _make_synthetic_profile())
    kwargs = {"vit_base_lines": [], "vit_nano_lines": []}
    if version == 95:
        r = p95.build_endpoint_lattice_features(*args, **kwargs)
        offsets = [15, 16]
    else:
        r, _ = p96.build_phase96_dual_view_features(*args, **kwargs)
        offsets = [17, 20]
    for name, t_val, offset in zip(("S", "E"), (1.40, 2.30), offsets, strict=True):
        _, times, features = r[name]
        marker = features[np.isclose(times, t_val)][0]
        np.testing.assert_allclose(marker[offset : offset + 4], [1, 1, 1, 0.5])


def _sample_evidence(db: float = -39.0, anchored: bool = False):
    prof = _make_synthetic_profile()
    base = [
        Line(words=[Word(text="blue", start=1.0, end=2.05), Word(text="sky", start=2.10, end=3.20)])
    ]
    nano = [
        Line(words=[Word(text="blue", start=1.0, end=2.05), Word(text="sky", start=2.10, end=3.60)])
    ]
    lead = [db if 1 <= i * 0.05 <= 3.60 else db - 30 for i in range(160)]
    back = [-60.0] * 160
    ra, rr = p96.build_phase96_dual_view_features(
        base,
        nano,
        None,
        [],
        prof,
        lead_levels_db=lead,
        backing_levels_db=back,
        has_machine_anchors=False,
        anchored_lines=nano if anchored else None,
        truth_lines=nano,
    )
    return ra, rr, {"prof": prof, "lead_db": lead, "back_db": back, "stem_fs": 0.05}


def test_unavailable_window_yields_no_independent_vote() -> None:
    a, _, _ = _sample_evidence()
    assert not np.any(a["S"][2][:, 5])
    assert not np.any(a["E"][2][:, 5])


def test_constant_lead_gain_preserves_release_candidates_near_floor() -> None:
    a, _, _ = _sample_evidence(-39.0)
    b, _, _ = _sample_evidence(-33.0)
    np.testing.assert_array_equal(a["E"][1], b["E"][1])


def test_direct_held_labels_cannot_change_fixed_upstream_predictions() -> None:
    def _run_fold(poison: bool):
        data = {k: _sample_evidence() for k in ("train", "held")}
        if poison:
            for r in data["held"][:2]:
                r["T"][:] = np.nan
        args = tuple({k: d[i] for k, d in data.items()} for i in range(3))
        return _nested_fold_worker((*args, ["train"], ["held"], None, "held_artist"))[1]["held"]

    clean, poisoned = _run_fold(False), _run_fold(True)
    for key in ("p_marg", "ss_preds"):
        for q, v in clean[key].items():
            np.testing.assert_array_equal(v, poisoned[key][q])


def test_same_path_new_calibration_must_invalidate_cached_alignment(tmp_path: Path) -> None:
    cfg = Config()
    cfg.align.use_selector = True
    cfg.align.use_phase621_production_recipe = True
    cfg.align.use_phase72a_guarded_phrase_alts = True
    cfg.align.use_phase72b_raw_vocal_choir_rescue = True
    cfg.align.use_phase97_joint_span_seam_viterbi = True
    cfg.align.use_phase105_zero_encoder_damping = False
    cfg.align.use_mixed_performance_lattice = False
    cfg.align.use_f0 = True
    cfg.singer_attribution.enabled = False
    original, _ = p97.FrozenJointSpanSeamBundle.load(
        REPO_ROOT / "evals" / "models" / "phase97_joint_span_seam_frozen.json"
    )
    model_path = tmp_path / "active.json"
    cfg.align.phase97_viterbi_model = str(model_path)
    cached = SimpleNamespace(ear_verified=False, aligner="mock", strategy="mock")
    song = SimpleNamespace(
        root=tmp_path,
        name="synthetic cache probe",
        alignment_path=tmp_path / "alignment.json",
        load_alignment=lambda: cached,
        load_meta=lambda: SimpleNamespace(language="en"),
    )
    song.alignment_path.touch()
    lyrics = SimpleNamespace(path=tmp_path / "lyrics.txt")
    lyrics.path.write_text("sample", encoding="utf-8")
    stems = StemSet(
        vocals=tmp_path / "vocals.wav",
        instrumental=tmp_path / "inst.wav",
        karaoke=tmp_path / "karaoke.wav",
    )
    for wav in (stems.vocals, stems.instrumental, stems.karaoke):
        wav.touch()
    digests, keys = [], []
    for gamma in (0.35, 0.85):
        replace(original, gamma_span=gamma).save(model_path)
        _, digest = p97.FrozenJointSpanSeamBundle.load(model_path)
        digests.append(digest)
        song.is_fresh = Mock(return_value=True)
        Pipeline(cfg).align(song, lyrics, stems)  # type: ignore[arg-type]
        keys.append(song.is_fresh.call_args.args[1])
    assert digests[0] != digests[1]
    assert keys[0] != keys[1]
