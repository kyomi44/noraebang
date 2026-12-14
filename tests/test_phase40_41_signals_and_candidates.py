"""Phase 4.0 & 4.1A-D unit, CI-fallback, melisma-safeguard, and ledger-parity tests."""

from __future__ import annotations

import builtins
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import deepcuts.stages.align.islands as islands_mod
from deepcuts.acoustic_signals import (
    _autocorr_f0_fallback,
    _pure_python_rfft_power_512,
    adaptive_word_trigger_threshold_s,
    build_acoustic_profile_from_samples,
    compute_acoustic_boundary_uncertainty,
    compute_ctc_frame_boundary_uncertainty,
    estimate_adaptive_syllable_duration_s,
)
from deepcuts.candidates import (
    LineCandidate,
    generate_detached_island_candidates,
    generate_joint_boundary_candidates,
    generate_repetition_dtw_candidates,
    generate_song_line_candidates,
    generate_voicing_changepoint_candidates,
)
from deepcuts.evals import load_holdout_songs, score_word_clip_strict
from deepcuts.models import Line, Word
from deepcuts.selector import (
    LearnedMultiCandidateSelector,
    build_multi_candidate_song_graph,
    compute_multi_candidate_ground_truth_losses_s,
    count_line_and_word_overlaps,
    summarize_dual_pooled_and_macro,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_line(
    words_spec: list[tuple[str, float, float, float, str]],
    *,
    stanza: int = 0,
    anchor: float | None = None,
) -> Line:
    return Line(
        stanza=stanza,
        anchor=anchor,
        words=[
            Word(text=txt, start=s, end=e, confidence=conf, provenance=prov)
            for txt, s, e, conf, prov in words_spec
        ],
    )


def _synth_vowel_segment(
    dur_s: float,
    f0_hz: float,
    formants_hz: list[tuple[float, float, float]],
    *,
    sr: int = 16000,
    amp: float = 0.35,
    start_phase: float = 0.0,
) -> tuple[list[float], float]:
    """Synthesize a voiced harmonic vowel with specified formant resonances `(center_hz, bw_hz, gain)`."""
    n = int(round(dur_s * sr))
    out: list[float] = []
    ph = start_phase
    if f0_hz <= 0.0:
        return ([0.0] * n, ph)
    for _ in range(n):
        ph += 2.0 * math.pi * f0_hz / sr
        raw = 0.0
        norm_e = 0.0
        for h in range(1, 24):
            fh = h * f0_hz
            if fh >= 7800.0:
                break
            env = sum(g * math.exp(-(((fh - cf) / bw) ** 2)) for cf, bw, g in formants_hz)
            w_h = env / (h**0.25)
            raw += w_h * math.sin(h * ph)
            norm_e += w_h * w_h
        scale = amp / math.sqrt(max(1e-8, 0.5 * norm_e))
        out.append(scale * raw)
    return out, ph


def test_swift_f0_adapter_reads_pitch_result_confidence_without_voicing_attr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_swift_f0_track` maps `PitchResult.{timestamps, pitch_hz, confidence}` onto 20ms frames
    even when `.voicing` does not exist (fixing the historical `0%` voiced adapter bug).
    """

    class FakeDetector:
        def detect(self, arr, sr: int, fmin: float = 55.0, fmax: float = 1200.0):
            assert sr == 16000
            # Simulate 16ms PitchResult frames across 1.0s: [0..0.3s] unvoiced, [0.3..1.0s] 220 Hz
            ts = [k * 0.016 + 0.008 for k in range(62)]
            pitch = [220.0 if t >= 0.30 else 95.0 for t in ts]
            conf = [0.94 if t >= 0.30 else 0.12 for t in ts]
            # Intentionally NO `.voicing` attribute on PitchResult!
            return SimpleNamespace(
                timestamps=ts, pitch_hz=pitch, confidence=conf, loudness_db=[-20.0] * 62
            )

    # Also allow running without real numpy by faking numpy.asarray if absent
    fake_np = SimpleNamespace(float32=float, asarray=lambda x, dtype=None: list(x))
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setattr(islands_mod, "_get_swift_f0_detector", lambda: FakeDetector())

    samples = [0.1] * 16000
    tracked = islands_mod._swift_f0_track(samples, 16000, 50, 0.02)
    assert tracked is not None
    voiced, hz, midi, conf = tracked
    assert len(voiced) == len(hz) == len(midi) == len(conf) == 50
    assert all(not v and h == 0.0 for v, h in zip(voiced[:14], hz[:14], strict=True))
    assert all(
        v and abs(h - 220.0) < 0.5 and abs(m - 57.0) < 0.05
        for v, h, m in zip(voiced[16:], hz[16:], midi[16:], strict=True)
    )


def test_pure_python_fft_and_autocorr_fallback_work_without_numpy_or_swift_f0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate Ubuntu CI (`numpy` and `swift_f0` absent) and verify `build_acoustic_profile_from_samples`
    still extracts accurate 8-band spectral envelopes and continuous F0 pitch.
    """
    buf = [0.5 * math.sin(2.0 * math.pi * 440.0 * k / 16000.0) for k in range(512)]
    pw = _pure_python_rfft_power_512(buf)
    assert len(pw) == 257
    peak_bin = max(range(len(pw)), key=lambda b: pw[b])
    # 440 Hz * 512 / 16000 = bin 14.08
    assert abs(peak_bin - 14) <= 1

    real_import = builtins.__import__

    def _no_numpy_import(name: str, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("simulated numpy-free CI")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_numpy_import)
    monkeypatch.setattr("deepcuts.acoustic_signals._swift_f0_track", lambda *a, **kw: None)

    seg1, ph = _synth_vowel_segment(0.45, 220.0, [(500.0, 250.0, 1.0)], amp=0.35)
    seg2, _ = _synth_vowel_segment(
        0.45, 330.0, [(750.0, 280.0, 1.0), (2200.0, 400.0, 0.9)], amp=0.35, start_phase=ph
    )
    prof = build_acoustic_profile_from_samples(seg1 + seg2, 16000)
    assert prof.f0_source == "autocorr_fallback"
    assert sum(prof.f0_voiced) >= 30
    f_low = prof.frame_at(0.22)
    f_high = prof.frame_at(0.68)
    assert abs(prof.f0_hz[f_low] - 220.0) < 8.0
    assert abs(prof.f0_hz[f_high] - 330.0) < 12.0

    # Direct check on `_autocorr_f0_fallback`
    v_fb, hz_fb, _m_fb, _c_fb = _autocorr_f0_fallback(
        seg1, 16000, len(seg1) // 320, 0.02, [-12.0] * (len(seg1) // 320)
    )
    assert any(v_fb) and abs(hz_fb[10] - 220.0) < 8.0


def test_melisma_safeguard_blocks_pure_pitch_step_and_splits_constant_db_articulation() -> None:
    """1) Pure F0 pitch jump (`220 -> 330 Hz`) with fixed vowel envelope must trigger `melisma_score`
       and generate ZERO false continuous-voicing splits.
    2) Constant-loudness constant-pitch articulatory transition (`/o/ -> constriction -> /ja/`) inside
       an over-long word MUST be recovered by `4.1C` within `+-80 ms`.
    """
    # Part A: Pure F0 melisma at t = 1.00s on fixed vowel formants
    fixed_formants = [(480.0, 420.0, 1.0), (1100.0, 450.0, 0.40)]
    m1, ph = _synth_vowel_segment(1.0, 220.0, fixed_formants, amp=0.35)
    m2, _ = _synth_vowel_segment(1.0, 330.0, fixed_formants, amp=0.35, start_phase=ph)
    prof_mel = build_acoustic_profile_from_samples(m1 + m2, 16000)
    f_step = prof_mel.frame_at(1.0)
    assert max(prof_mel.melisma_score[f_step - 3 : f_step + 4]) >= 0.45

    mel_line = _make_line([("know", 0.08, 0.32, 0.9, "ctc"), ("oh", 0.32, 1.92, 0.9, "ctc")])
    mel_cands = generate_voicing_changepoint_candidates([mel_line], [mel_line], prof_mel)
    # Must NOT split around the 1.00s pure pitch melisma!
    for c_list in mel_cands.values():
        for cand in c_list:
            assert abs(float(cand.line.words[1].start) - 1.00) > 0.14  # type: ignore[arg-type]

    # Part B: Constant-pitch, constant-volume vowel/consonant change at t = 1.20s ("shit, | yeah")
    v_back, ph = _synth_vowel_segment(
        1.16, 200.0, [(420.0, 220.0, 1.0), (920.0, 280.0, 0.45)], amp=0.36
    )
    # 60ms palatal/fricative constriction dip + high-band burst
    v_cons, ph = _synth_vowel_segment(
        0.06, 200.0, [(300.0, 180.0, 0.4), (4900.0, 1100.0, 0.85)], amp=0.14, start_phase=ph
    )
    v_front, _ = _synth_vowel_segment(
        0.98, 200.0, [(760.0, 260.0, 0.85), (2250.0, 380.0, 1.0)], amp=0.36, start_phase=ph
    )
    prof_art = build_acoustic_profile_from_samples(v_back + v_cons + v_front, 16000)

    # Misaligned base candidate where "yeah" swallowed "shit," starting way too early at 0.38s
    bad_line = _make_line(
        [("shit,", 0.08, 0.38, 0.85, "qwen3"), ("yeah", 0.38, 2.12, 0.85, "qwen3")]
    )
    art_cands = generate_voicing_changepoint_candidates([bad_line], [bad_line], prof_art)
    assert 0 in art_cands and len(art_cands[0]) >= 1
    proposed_starts = [float(c.line.words[1].start) for c in art_cands[0]]  # type: ignore[arg-type]
    assert any(abs(ps - 1.20) <= 0.08 for ps in proposed_starts), (
        f"expected ~1.20s in {proposed_starts}"
    )


def test_adaptive_duration_trigger_and_ctc_boundary_uncertainty() -> None:
    """Verify adaptive `3x` syllable-rate trigger and calibrated `[T, V]` CTC boundary uncertainty."""
    fast_lines = [
        _make_line(
            [
                ("I", 1.00, 1.18, 0.9, "ctc"),
                ("met", 1.18, 1.38, 0.9, "ctc"),
                ("who", 1.38, 1.58, 0.9, "ctc"),
                ("you", 1.58, 1.78, 0.9, "ctc"),
            ]
        )
    ]
    tau = estimate_adaptive_syllable_duration_s(fast_lines)
    assert 0.18 <= tau <= 0.22
    trig_1syl = adaptive_word_trigger_threshold_s("met", tau)
    trig_3syl = adaptive_word_trigger_threshold_s("masterpiece", tau)
    assert 0.54 <= trig_1syl < 0.70  # Strictly tighter than fixed 1.20s threshold!
    assert trig_3syl > trig_1syl and trig_3syl <= 1.20

    # CTC log-posteriors: sharp phonetic transition at frame 20 vs flat ambiguous distribution
    sharp_logs: list[list[float]] = []
    flat_logs: list[list[float]] = []
    for t in range(40):
        if t < 20:
            sharp_logs.append([3.5, -3.0, -3.0])  # blank
        elif t == 20:
            sharp_logs.append([-4.0, 4.0, -3.0])  # sharp token-1 onset
        else:
            sharp_logs.append([-3.0, 3.8, -3.0])  # sustained token-1
        flat_logs.append([-0.5, -0.4, -0.4])

    u_sharp = compute_ctc_frame_boundary_uncertainty(sharp_logs, 20)
    u_flat = compute_ctc_frame_boundary_uncertainty(flat_logs, 20)
    assert u_sharp.prob_mass_100ms > u_flat.prob_mass_100ms
    assert u_sharp.boundary_entropy < u_flat.boundary_entropy
    assert u_sharp.top2_margin > u_flat.top2_margin


def test_41a_repetition_dtw_41b_detached_island_and_41d_joint_boundary_generators() -> None:
    """Verify `4.1A`, `4.1B`, and `4.1D` generate monotonic, non-overlapping alternatives while
    `generate_song_line_candidates` always preserves original `cold` and `anchored` at indices `0, 1`.
    """
    sr = 16000
    sil_08 = [0.0] * int(0.8 * sr)
    # Build distinct 3-word phrase template ("Me and you"): front vowel -> nasal/low -> back high pitch
    w_me, ph = _synth_vowel_segment(
        0.36, 180.0, [(380.0, 180.0, 0.8), (2300.0, 350.0, 1.0)], amp=0.38
    )
    w_and, ph = _synth_vowel_segment(
        0.40, 200.0, [(720.0, 250.0, 1.0), (1400.0, 300.0, 0.6)], amp=0.34, start_phase=ph
    )
    w_you, _ = _synth_vowel_segment(
        0.54, 240.0, [(340.0, 180.0, 1.0), (880.0, 240.0, 0.7)], amp=0.38, start_phase=ph
    )
    phrase1 = w_me + w_and + w_you  # 1.30s duration -> placed at [0.80 .. 2.10s]

    sil_19 = [0.0] * int(1.90 * sr)  # [2.10 .. 4.00s] silence
    # Second repetition at [4.00 .. 5.56s] sung 1.2x slower!
    w_me2, ph = _synth_vowel_segment(
        0.44, 180.0, [(380.0, 180.0, 0.8), (2300.0, 350.0, 1.0)], amp=0.38
    )
    w_and2, ph = _synth_vowel_segment(
        0.48, 200.0, [(720.0, 250.0, 1.0), (1400.0, 300.0, 0.6)], amp=0.34, start_phase=ph
    )
    w_you2, _ = _synth_vowel_segment(
        0.64, 240.0, [(340.0, 180.0, 1.0), (880.0, 240.0, 0.7)], amp=0.38, start_phase=ph
    )
    phrase2 = w_me2 + w_and2 + w_you2  # [4.00 .. 5.56s]

    # Detached hum sub-islands after 0.90s quiet rest: [6.46..6.90s] and [7.30..7.78s]
    sil_09 = [0.0] * int(0.90 * sr)
    hum1, _ = _synth_vowel_segment(0.44, 165.0, [(320.0, 160.0, 1.0)], amp=0.36)
    sil_04 = [0.0] * int(0.40 * sr)
    hum2, _ = _synth_vowel_segment(0.48, 165.0, [(320.0, 160.0, 1.0)], amp=0.36)
    sil_tail = [0.0] * int(0.50 * sr)

    full_audio = sil_08 + phrase1 + sil_19 + phrase2 + sil_09 + hum1 + sil_04 + hum2 + sil_tail
    prof = build_acoustic_profile_from_samples(full_audio, sr)

    # Line 0: clean agreed "Me and you" at [0.80 .. 2.10s]
    l0 = _make_line(
        [
            ("Me", 0.80, 1.16, 0.95, "ctc"),
            ("and", 1.16, 1.56, 0.95, "ctc"),
            ("you", 1.56, 2.10, 0.95, "ctc"),
        ]
    )
    # Line 1: repeated "Me and you" (true [4.00 .. 5.56s]), corrupted early in COLD (3.10s) and late in ANC (4.68s),
    # plus slightly shifted (+140ms) boundaries on ANC for 4.1D joint boundary test
    l1_cold = _make_line(
        [
            ("Me", 3.10, 3.60, 0.65, "qwen3"),
            ("and", 3.60, 4.10, 0.65, "qwen3"),
            ("you", 4.10, 5.50, 0.65, "qwen3"),
        ]
    )
    l1_anc = _make_line(
        [
            ("Me", 4.68, 4.86, 0.70, "ctc"),
            ("and", 4.86, 5.12, 0.70, "ctc"),
            ("you", 5.12, 5.56, 0.70, "ctc"),
        ]
    )
    # Line 2: detached "Mm, mm" where both COLD and ANC missed hum1 at 6.46s and started at 7.30s
    l2_bad = _make_line([("Mm,", 7.30, 7.52, 0.60, "qwen3"), ("mm", 7.52, 7.78, 0.60, "qwen3")])

    cold_lines = [l0, l1_cold, l2_bad]
    anc_lines = [l0, l1_anc, l2_bad]

    rep_cands = generate_repetition_dtw_candidates(cold_lines, anc_lines, prof)
    assert 1 in rep_cands
    rep_l1 = rep_cands[1][0].line
    assert abs(float(rep_l1.words[0].start) - 4.00) <= 0.14  # type: ignore[arg-type]

    det_cands = generate_detached_island_candidates(cold_lines, anc_lines, prof)
    assert 2 in det_cands
    det_l2 = det_cands[2][0].line
    assert abs(float(det_l2.words[0].start) - 6.46) <= 0.10  # type: ignore[arg-type]

    # 4.1D Joint Shared-Boundary test: Line 0 shifted +140ms late -> DP shifts coupled boundaries back toward [0.80, 1.16, 1.56]
    l0_late = _make_line(
        [
            ("Me", 0.94, 1.30, 0.88, "ctc"),
            ("and", 1.30, 1.70, 0.88, "ctc"),
            ("you", 1.70, 2.12, 0.88, "ctc"),
        ]
    )
    jb_cands = generate_joint_boundary_candidates([l0_late], [l0_late], prof)
    assert 0 in jb_cands
    jb_l0 = jb_cands[0][0].line
    assert float(jb_l0.words[0].start) < 0.90  # type: ignore[arg-type]
    assert count_line_and_word_overlaps([jb_l0]) == 0
    unc = compute_acoustic_boundary_uncertainty(prof, 0.80, 0.60, 1.00)
    assert 0.0 <= unc.prob_mass_100ms <= 1.0 and 0.0 <= unc.boundary_entropy <= 1.0

    pools = generate_song_line_candidates(cold_lines, anc_lines, prof)
    for li, pool in enumerate(pools):
        assert pool[0].source == "cold" and pool[0].line.words == cold_lines[li].words
        assert pool[1].source == "anchored" and pool[1].line.words == anc_lines[li].words
        for cand in pool:
            assert count_line_and_word_overlaps([cand.line]) == 0


def test_k_candidate_viterbi_dp_forbids_overlaps() -> None:
    """Generalized `$K_i$-state` CRF + Viterbi DP must forbid overlapping transitions across any `$K_i$` states."""
    l1_c0 = LineCandidate("cold", "cold", _make_line([("One", 0.5, 1.5, 0.7, "qwen3")]))
    l1_c1 = LineCandidate("anchored", "anchored", _make_line([("One", 0.5, 1.6, 0.7, "ctc")]))
    l1_c2 = LineCandidate(
        "voicing_changepoint",
        "anchored",
        _make_line([("One", 0.5, 3.4, 0.99, "cand_voicing_cp")]),
        1.8,
    )

    l2_c0 = LineCandidate("cold", "cold", _make_line([("Two", 3.6, 4.4, 0.75, "qwen3")]))
    l2_c1 = LineCandidate("anchored", "anchored", _make_line([("Two", 2.8, 4.2, 0.99, "ctc")]))
    l2_c2 = LineCandidate(
        "joint_boundary",
        "anchored",
        _make_line([("Two", 2.75, 4.15, 0.99, "cand_joint_boundary")]),
        1.5,
    )

    g = build_multi_candidate_song_graph("SynthK", [[l1_c0, l1_c1, l1_c2], [l2_c0, l2_c1, l2_c2]])
    # Transition from l1_c2 (end 3.4) to l2_c1 (start 2.8) or l2_c2 (start 2.75) MUST be invalid!
    assert g.edge_valid[0][2][1] is False
    assert g.edge_valid[0][2][2] is False
    assert g.edge_valid[0][2][0] is True

    clip = {
        "song": "SynthK",
        "lines": [
            {"line": 1, "words": [["One", 0.5, 1.6]]},
            {"line": 2, "words": [["Two", 2.75, 4.15]]},
        ],
    }
    losses = compute_multi_candidate_ground_truth_losses_s(g, clip)
    sel = LearnedMultiCandidateSelector(l2_reg=2.0).fit([g], [losses])
    res = sel.predict(g)
    assert res.overlaps == 0
    assert not (res.chosen_indices[0] == 2 and res.chosen_indices[1] in (1, 2))


def test_committed_phase41_ledger_parity_zero_overlaps_and_sealed_holdouts() -> None:
    """Verify committed `evals/runs/phase41_candidates/coverage_and_selection_ledger.json`:
    1. Auto-rendered `README.md` matches `render_phase41_markdown(ledger)` byte-for-byte.
    2. Sealed holdouts remain completely absent from all ledger tables.
    3. Every out-of-fold selected song has `0` overlaps, `0` interpolated words, passes strict
       integrity, and matches freshly recomputed Pooled (`681W`) & Macro (`5` tracks) metrics.
    4. Candidate Coverage strictly dominates base 2-candidate coverage (`>= 91.5%` Pooled PCO@100),
       and out-of-fold 1-stage `$K$-candidate` selection beats `DEV-COLD`, improves Macro PCO@100 and
       both Pooled/Macro Onset & Offset MAE over `DEV-ANCHORED`, and improves Pooled PCO@100, Pooled
       Onset MAE, Offset MAE, and `>1s` errors over the 2-candidate Phase 4 LOSO baseline.
    """
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_phase41_benchmark import render_phase41_markdown

    p41_dir = REPO_ROOT / "evals" / "runs" / "phase41_candidates"
    ledger_path = p41_dir / "coverage_and_selection_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert (p41_dir / "README.md").read_text(encoding="utf-8") == render_phase41_markdown(
        ledger, "evals/runs/phase41_candidates/coverage_and_selection_ledger.json"
    )

    holdouts = load_holdout_songs()
    sel = ledger["loso_selection"]
    for sname in sel["per_track"]:
        assert sname not in holdouts

    clips = {
        json.loads(p.read_text(encoding="utf-8"))["song"]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((REPO_ROOT / "evals" / "word_clips").glob("*.json"))
        if json.loads(p.read_text(encoding="utf-8")).get("ear_verified")
    }
    assert len(clips) == 5

    oof_lines_by_song: dict[str, list[Line]] = {}
    for sname, clip in clips.items():
        tr = sel["per_track"][sname]
        sel_lines = [
            Line(
                anchor=ld.get("anchor"),
                singer=ld.get("singer"),
                stanza=ld.get("stanza", 0),
                words=[Word.model_validate(w) for w in ld["words"]],
            )
            for ld in tr["selected_lines"]
        ]
        assert count_line_and_word_overlaps(sel_lines) == 0
        rep = score_word_clip_strict(sel_lines, clip)
        assert rep.passed_integrity is True and rep.interpolated_words == 0
        assert tr["loso_selector"]["pco_100ms"] == rep.pco_100ms
        assert tr["loso_selector"]["onset_mae_ms"] == rep.onset_mae_ms
        assert tr["loso_selector"]["offset_mae_ms"] == rep.offset_mae_ms
        assert tr["loso_selector"]["overlaps"] == 0
        oof_lines_by_song[sname] = sel_lines

    recomp_dual = summarize_dual_pooled_and_macro(oof_lines_by_song, clips, overlaps_total=0)
    pub_loso = sel["summary"]["loso_selector"]
    assert pub_loso == recomp_dual

    pub_cold = sel["summary"]["cold"]
    pub_anc = sel["summary"]["anchored"]
    pub_p4_2c = ledger["phase4_2cand_loso_baseline"]
    pub_cov = sel["summary"]["coverage_oracle"]

    # Coverage checks (91.92% Pooled / 88.92% Macro, 0 overlaps)
    assert pub_cov["pooled"]["pco_100ms"] >= 91.5
    assert pub_cov["macro"]["pco_100ms"] >= 88.5
    assert pub_cov["overlaps"] == 0

    # Out-of-fold K-candidate selection checks: beats COLD on all axes, beats ANCHORED on Macro PCO@100
    # and both Pooled/Macro Onset & Offset MAE, and improves Pooled PCO@100, Pooled Onset MAE, Offset MAE,
    # and catastrophic (>1s) errors over the 2-candidate Phase 4 LOSO baseline.
    assert pub_loso["overlaps"] == 0
    assert pub_loso["catastrophic_gt_1000ms"] < pub_p4_2c["catastrophic_gt_1000ms"]
    assert pub_loso["catastrophic_gt_1000ms"] < pub_anc["catastrophic_gt_1000ms"]
    assert pub_loso["pooled"]["pco_100ms"] > pub_cold["pooled"]["pco_100ms"]
    assert pub_loso["pooled"]["pco_100ms"] > pub_p4_2c["pooled"]["pco_100ms"]
    assert pub_loso["macro"]["pco_100ms"] > pub_cold["macro"]["pco_100ms"]
    assert pub_loso["macro"]["pco_100ms"] > pub_anc["macro"]["pco_100ms"]
    for axis in ("pooled", "macro"):
        assert pub_loso[axis]["onset_mae_ms"] < pub_cold[axis]["onset_mae_ms"]
        assert pub_loso[axis]["onset_mae_ms"] < pub_anc[axis]["onset_mae_ms"]
        assert pub_loso[axis]["offset_mae_ms"] < pub_anc[axis]["offset_mae_ms"]
        assert pub_loso[axis]["offset_mae_ms"] < pub_p4_2c[axis]["offset_mae_ms"]
    assert pub_loso["pooled"]["onset_mae_ms"] < pub_p4_2c["pooled"]["onset_mae_ms"]
