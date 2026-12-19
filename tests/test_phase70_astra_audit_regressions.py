"""Permanent P0 regression tests incorporating Astra's Phase 7.0 & 6.2.1 safety audit probes:
1. Mixed word-level `sing` and `keep` overrides within a single same-role line never collapse.
2. Conflicting simultaneous overlapping `sing` vs `keep` overrides raise `DeepcutsError`.
3. Neighboring crossfade ramps never touch protected backing replies (`max(beta[reply]) == 0`).
4. Opposite adjacent transfers (`recover_lead_to_back` -> `transfer_back_to_lead`) transition smoothly
   with `max(|diff(alpha - beta)|) < 0.01` and `alpha[n] * beta[n] == 0`.
5. Sparse unison F0 frames (`3` frames over a `4s` line) cannot authorize unreviewed whole-line mute.
6. Missing roles (`role=None` -> `role_state='unknown'`) preserve backing-dominant solo responses and
   polyphonic counter-melodies conservatively (`needs_review=True`) instead of defaulting to `solo_lead`.
7. Unresolved `uncovered_vocal_spans` abstain from automatic stem transfers (`needs_review=True`).
8. Mismatched raw stem PCM lengths and non-finite (`NaN`/`Inf`) samples fail closed with `DeepcutsError`.
9. Phase 7.1 harmonic overlap debleed protects octave harmonies (`+12 st` / `-12 st`, loss `< 0.25 dB`).
10. Stale `intra_phrase_fusion` window cache entries with mismatched `cache_binding_sha256` or bounds
    never suppress `window_runner` or pollute onset/ALT evidence.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import deepcuts.stem_router as r
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import run_phase62_intraphrase_fusion
from deepcuts.models import Alignment, Line, Word

_TESTS_DIR = Path(__file__).resolve().parent


def _load_sibling_module(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, (_TESTS_DIR / filename).resolve())
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_router_fix = _load_sibling_module("_p70_router_fix", "test_phase70_stem_router.py")
_fusion_fix = _load_sibling_module("_p621_fusion_fix", "test_phase621_hardened_fusion.py")
_make_synthetic_profile = _router_fix._make_synthetic_profile
_paint_voiced_span = _router_fix._paint_voiced_span
_fusion_lines = _fusion_fix._lines
_fusion_profile = _fusion_fix._profile

SR = 44100


def _word(t: str, s: float, e: float, role: str | None = "lead", route: str | None = None) -> Word:
    return Word(text=t, start=s, end=e, role=role, audio_route=route)  # type: ignore[arg-type]


def _active(s: float, e: float, db: float = -18.0, midi: float = 60.0):
    p = _make_synthetic_profile(5.0)
    _paint_voiced_span(p, s, e, db=db, midi=midi)
    return p


def _curves(lines: list[Line], lead_profile, back_profile):
    plan = r.plan_bidirectional_stem_routing(lines, lead_profile, back_profile)
    return r.build_complementary_gain_envelopes(plan, SR * 5, SR)


def test_word_specific_routes_must_not_silently_collapse() -> None:
    lead_profile, b = _active(1, 3), _active(1, 3, -25)
    ln = Line(words=[_word("sing", 1, 2, route="sing"), _word("keep", 2, 3, route="keep")])
    _, beta = _curves([ln], lead_profile, b)
    assert beta[round(1.5 * SR)] == 1
    assert beta[round(2.5 * SR)] == 0


def test_conflicting_overlapping_sing_and_keep_routes_rejected() -> None:
    ln = Line(
        words=[
            _word("main", 1.0, 2.4, role="lead", route="sing"),
            _word("(reply)", 1.8, 2.6, role="backing", route="keep"),
        ]
    )
    with pytest.raises(DeepcutsError, match="Conflicting overlapping audio_route"):
        r.decompose_alignment_vocal_events([ln])


def test_protected_reply_not_touched_by_neighbor_fades() -> None:
    lead_profile, b = _active(1, 3), _active(1, 3, -25)
    ln = Line(
        words=[
            _word("main", 1, 2.1),
            _word("reply", 1.8, 2.5, "backing"),
            _word("new", 2.2, 3),
        ]
    )
    _, beta = _curves([ln], lead_profile, b)
    assert np.max(beta[round(1.8 * SR) : round(2.5 * SR)]) == 0


def test_opposite_transfers_do_not_create_single_sample_gain_jump() -> None:
    lead_profile, b = _active(1, 3), _active(1, 3, -25)
    lines = [
        Line(words=[_word("reply", 1, 2, "backing")]),
        Line(words=[_word("verse", 2, 3)]),
    ]
    alpha, beta = _curves(lines, lead_profile, b)
    assert np.max(np.abs(np.diff(alpha - beta))) < 0.01
    assert np.max(alpha * beta) == 0.0


def test_sparse_unison_frames_are_not_sufficient_to_mute_whole_line() -> None:
    lead_profile = _active(0.5, 4.5)
    b = _active(0.5, 4.5, -25, midi=0)
    _paint_voiced_span(b, 1.0, 1.06, db=-25, midi=60)
    plan = r.plan_bidirectional_stem_routing(
        [Line(words=[_word("lead", 0.5, 4.5)])], lead_profile, b
    )
    assert plan[0].action != "transfer_back_to_lead" or plan[0].needs_review


def test_unknown_role_preserves_backing_dominant_and_polyphonic_responses() -> None:
    lead_p = _make_synthetic_profile(8.0)
    back_p = _make_synthetic_profile(8.0)

    # 1. Solo backing echo with role=None (Play P34 archetype: back -20 dB >> lead -36 dB)
    _paint_voiced_span(lead_p, 1.0, 2.2, db=-36.0, midi=64.0, active_chars="orloseit")
    _paint_voiced_span(back_p, 1.0, 2.2, db=-20.0, midi=64.0, active_chars="orloseit")

    # 2. Unannotated call-and-response line with role=None: unison half [3.5-4.8s] + 5-st reply [4.8-6.0s]
    _paint_voiced_span(lead_p, 3.5, 6.0, db=-17.0, midi=64.0, active_chars="buticannotforget")
    _paint_voiced_span(back_p, 3.5, 4.8, db=-27.0, midi=64.0, active_chars="buticannot")
    _paint_voiced_span(back_p, 4.8, 6.0, db=-23.0, midi=69.0, active_chars="nomatter")

    lines = [
        Line(words=[_word("(Or lose it!)", 1.0, 2.2, role=None)]),
        Line(
            words=[
                _word("But I cannot", 3.5, 4.8, role=None),
                _word("(no matter)", 4.8, 6.0, role=None),
            ]
        ),
    ]
    plan = r.plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert len(plan) == 2
    assert plan[0].action == "preserve_backing"
    assert plan[0].needs_review is True
    assert plan[1].action == "preserve_backing"
    assert plan[1].needs_review is True


def test_uncovered_vocal_gap_abstains_from_automatic_stem_mute() -> None:
    lead_profile, b = _active(1.0, 3.0, -18, 60), _active(1.0, 3.0, -25, 60)
    plan = r.plan_bidirectional_stem_routing(
        [Line(words=[_word("lead", 1.0, 3.0, role="lead")])],
        lead_profile,
        b,
        uncovered_vocal_spans=[(1.8, 2.8)],
    )
    assert plan[0].action == "preserve_backing"
    assert plan[0].needs_review is True


def test_mismatched_raw_pcm_lengths_do_not_silently_truncate(tmp_path: Path) -> None:
    lead_profile, b = _active(1, 3), _active(1, 3, -25)
    r.write_wav_pcm16(tmp_path / "stems" / "lead.wav", np.zeros((5 * SR, 2)), SR)
    r.write_wav_pcm16(tmp_path / "stems" / "backing.wav", np.zeros((4 * SR, 2)), SR)
    alignment = Alignment(
        aligner="test",
        strategy="test",
        stem="lead",
        lines=[Line(words=[_word("verse", 1, 2)])],
    )
    with pytest.raises(DeepcutsError):
        r.route_song_karaoke_stems(
            tmp_path,
            alignment=alignment,
            lead_profile=lead_profile,
            back_profile=b,
            write_outputs=False,
        )


def test_nonfinite_pcm_does_not_pass_sum_check(tmp_path: Path) -> None:
    lead_profile, b = _active(1, 3), _active(1, 3, -25)
    x = np.zeros((5 * SR, 2))
    r.write_wav_float32(tmp_path / "stems" / "lead.wav", x, SR)
    x[100, :] = np.nan
    r.write_wav_float32(tmp_path / "stems" / "backing.wav", x, SR)
    alignment = Alignment(
        aligner="test",
        strategy="test",
        stem="lead",
        lines=[Line(words=[_word("verse", 1, 2)])],
    )
    with pytest.raises(DeepcutsError):
        r.route_song_karaoke_stems(
            tmp_path,
            alignment=alignment,
            lead_profile=lead_profile,
            back_profile=b,
            write_outputs=False,
        )


def test_protected_octave_with_no_leak_is_not_subtracted_as_bleed() -> None:
    lead_profile, b = _active(0.5, 4.5, -12, 57), _active(0.5, 4.5, -23, 69)
    lines = [Line(words=[_word("main", 0.5, 4.5), _word("other", 0.5, 4.5, "backing")])]
    plan = r.plan_bidirectional_stem_routing(lines, lead_profile, b)
    t = np.arange(SR * 5)[:, None] / SR
    lead = 0.5 * np.cos(2 * np.pi * 220 * t) + 0.3 * np.cos(2 * np.pi * 440 * t)
    wanted = 0.1 * np.sin(2 * np.pi * 440 * t)
    _, out, _count, _ = r.subtract_simultaneous_unison_lead_bleed(
        lead, wanted, plan, lead_profile, b, SR
    )
    s = slice(SR, SR * 4)
    loss = 10 * np.log10(np.mean(wanted[s] ** 2) / np.mean(out[s] ** 2))
    assert loss < 0.25


def test_same_window_id_wrong_cache_binding_is_never_evidence() -> None:
    p = _fusion_profile(("a", 2.28, 0.90))
    base = _fusion_lines(("go", 1.0, 2.0), ("away", 2.0, 2.90))
    nano = _fusion_lines(("go", 1.0, 1.95), ("away", 2.28, 2.90))
    candidate = dict(
        window_id="song::L01-L01",
        line_start_idx=0,
        line_end_idx=0,
        cache_binding_sha256="a" * 64,
        window_start_s=0.0,
        window_end_s=3.0,
    )

    def result(t: float) -> dict:
        return dict(
            candidate,
            unaligned_subwords=0,
            lines=[[dict(text="go", start=1.0, end=1.95), dict(text="away", start=t, end=2.9)]],
        )

    stale = dict(result(2.28), cache_binding_sha256="b" * 64, window_end_s=3.5)

    def run(cache_list: list[dict]) -> tuple[float | None, int]:
        calls: list[dict] = []

        def runner(specs: list[dict]) -> list[dict]:
            calls.extend(specs)
            return [result(2.01)]

        res = run_phase62_intraphrase_fusion(
            base,
            nano,
            {},
            cache_list,
            p,
            candidate_windows=[candidate],
            window_runner=runner,
            enable_62b_releases=False,
            enable_62c_review_queue=False,
        )
        return res.lines[0].words[1].start, len(calls)

    assert run([]) == (2.0, 1)
    assert run([stale]) == (2.0, 1)


def test_silence_coasting_f0_and_inflated_breath_floor_do_not_block_unison_bleed_transfer() -> None:
    """Eyes On Me P03 & P24 regression:
    - P03: active unison vocal [1.0-3.2s] followed by lead stem dropping to -48 dBFS silence
      [3.2-4.2s] while SwiftF0 coasts at 67.0 MIDI and backing sings 71.5 MIDI at -12 dBFS.
      Phantom <-40 dBFS coasting frames must not count as two-voice polyphonic harmony.
    - P24: loud misplaced lead elsewhere inflates `back_profile.breath_floor_db` to -32 dB;
      a -35 dB unison bleed phrase must still retain valid `f0_coverage` and transfer cleanly.
    """
    lead_p = _make_synthetic_profile(9.0)
    back_p = _make_synthetic_profile(9.0)
    back_p.breath_floor_db = -32.0

    # P03 archetype: unison at -18.5/-20.5 dB [1.0-3.5s], then lead drops to -48 dB while F0 coasts [3.5-4.2s]
    _paint_voiced_span(lead_p, 1.0, 3.5, db=-18.5, midi=62.0, active_chars="wheneversaidmy")
    _paint_voiced_span(back_p, 1.0, 3.5, db=-20.5, midi=62.0, active_chars="wheneversaidmy")
    _paint_voiced_span(lead_p, 3.5, 4.2, db=-48.0, midi=67.0, active_chars="")
    _paint_voiced_span(back_p, 3.5, 4.2, db=-15.5, midi=71.5, active_chars="words")

    # P24 archetype: -16 dB lead + -35 dB unison backing bleed under inflated -32 dB breath floor
    _paint_voiced_span(lead_p, 5.0, 7.5, db=-16.0, midi=64.0, active_chars="nodreamer")
    _paint_voiced_span(back_p, 5.0, 7.5, db=-35.0, midi=64.0, active_chars="nodreamer")

    lines = [
        Line(words=[_word("Whenever said my words", 1.0, 4.2, role=None)]),
        Line(words=[_word("no dreamer", 5.0, 7.5, role="lead")]),
    ]
    plan = r.plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert plan[0].evidence.joint_harmony_frames == 0
    assert plan[0].action == "transfer_back_to_lead"
    assert plan[1].evidence.f0_coverage >= 0.90
    assert plan[1].action == "transfer_back_to_lead"

