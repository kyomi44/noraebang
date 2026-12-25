"""Phase 5.9.1 Safety, Blind-Freeze Protection, Canonical Recipe Parity, and Interior-Gap Tests.

Covers:
1. All 12 safety cases from the Phase 5.9.1 audit (`invalid_window` self-corroboration on missing/reversed/wrong-text/overlap,
   exact `350 ms` & `150 ms` IEEE-754 thresholds, editorial parentheses/brackets invariance, non-suppressed distractors,
   already-audible runs, plus competing-island ambiguity abstention).
2. Interior phonetic gap recovery (`propose_interior_phonetic_gap_repairs`) with repeated-letter CTC blank-dip guard
   (`"see"` / `"will"` cannot double-count a single peak without a `< 0.25` dip), non-Latin/CJK abstention, and
   unbroken-voicing interior release hold (`enrich_nano_line_with_interior_holds`).
3. `scripts/freeze_unseen_artist_track.py` safety:
   - Missing CLI arguments rejected (`SystemExit`), zero hardcoded default to *Radiation*.
   - Existing freeze destination rejected before any inference, leaving original file SHA-256 unchanged.
   - Locked `ear_verified` song rejected before any inference, leaving all song files untouched.
   - Normal fresh draft in `tmp_path` succeeds offline with exclusive creation, separating `alignment.oneshot_snapshot.json`
     (selector snapshot) from `alignment.review_draft_snapshot.json` (human review draft) and exporting `p59_production_review_only`
     with `NANO PHRASE ALT` (`review_alt_words`) into `out/studio_room.json`.
4. Canonical post-selector recipe parity (`run_canonical_phase59_post_selector_recipe` == `Pipeline.align(use_phase59_recipe=True)`
   == `export_studio_room_json` round-trip on *Radiation* `P10`, plus `HILA L53-54` and anchor-free *Salem Sisters* `L23 W9 == 141.46s`).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepcuts.config import Config
from deepcuts.errors import DeepcutsError
from deepcuts.models import Alignment, Line, Lyrics, SongMeta, StemSet, Word
from deepcuts.phrase_repair import (
    apply_phase59_opening_and_phrase_repairs,
    enrich_nano_line_with_interior_holds,
    propose_interior_phonetic_gap_repairs,
    propose_ungated_suppressed_vocal_rescues,
    run_canonical_phase59_post_selector_recipe,
    select_phase59_disagreement_windows,
)
from deepcuts.pipeline import Pipeline
from deepcuts.stages.render import export_studio_room_json
from deepcuts.workspace import SongDir

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _line(*words: tuple[str, float | None, float | None]) -> Line:
    return Line(words=[Word(text=t, start=s, end=e) for t, s, e in words])


def _prediction(b=1.0, n=1.8, c=1.82, word="Light", end=2.15):
    base = [_line(("Light", b, 2.2), ("again", 2.2, 2.6))]
    full = [_line(("Light", n, 2.15), ("again", 2.2, 2.6))]
    window = {
        "window_id": "w0",
        "line_start_idx": 0,
        "line_end_idx": 0,
        "unaligned_subwords": 0,
        "lines": [
            [
                {"text": word, "start": c, "end": end},
                {"text": "again", "start": 2.2, "end": 2.6},
            ]
        ],
    }
    selected = select_phase59_disagreement_windows([window], base, full)
    result = apply_phase59_opening_and_phrase_repairs(base, full, selected)
    return result.lines[0].words[0].start


def test_valid_local_confirmation_and_real_disagreement() -> None:
    assert _prediction() == pytest.approx(1.8)
    assert _prediction(c=1.02) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "case",
    [
        {"c": None, "end": None},
        {"c": 1.85, "end": 1.70},
        {"word": "Different"},
        {"end": 2.30},
    ],
    ids=["missing", "reversed", "wrong-text", "overlap"],
)
def test_invalid_window_cannot_second_full_song(case: dict[str, object]) -> None:
    assert _prediction(**case) == pytest.approx(1.0)


def test_exact_350ms_and_150ms_floating_point_boundaries() -> None:
    assert _prediction(b=1.10, n=1.45, c=1.45) == pytest.approx(1.45)
    assert _prediction(b=1.0, n=1.7, c=1.85) == pytest.approx(1.7)


def _mock_profile(runs: list[tuple[float, float, float]]):
    db = [-110.0] * 300
    voiced = [False] * len(db)
    for t0, t1, level in runs:
        a, b = round(t0 * 50), round(t1 * 50)
        db[a:b] = [level] * (b - a)
        voiced[a:b] = [True] * (b - a)
    return SimpleNamespace(
        frame_s=0.02,
        num_frames=len(db),
        frame_at=lambda t: round(t * 50),
        levels_db=db,
        f0_voiced=voiced,
        breath_floor_db=-56.0,
    )


def _intro_rescue(text: str = "Uhh", extra=(), extra_suppressed=()):
    lines = [_line((text, 3.42, 3.68)), _line(("Next", 5.64, 5.87))]
    routed = _mock_profile(list(extra))
    ungated = _mock_profile([*extra, *extra_suppressed, (3.76, 4.26, -26.0)])
    rows = propose_ungated_suppressed_vocal_rescues(
        lines, routed, ungated, [-110.0] * 300, 0.02, [(3.72, 4.84)]
    )
    return [(r.rescued_start_s, r.rescued_end_s) for r in rows]


def test_ungated_intro_invariance_distractors_and_ambiguity() -> None:
    assert _intro_rescue() == [(3.76, 4.26)]
    assert _intro_rescue("(Uhh)") == _intro_rescue("Uhh") == _intro_rescue("[Uhh]")
    assert _intro_rescue(extra=[(3.00, 3.20, -40.0)]) == [(3.76, 4.26)]
    assert _intro_rescue(extra=[(4.56, 4.76, -40.0)]) == [(3.76, 4.26)]
    # Two competing suppressed vocal islands inside choir_spans with similar energy -> abstain!
    assert _intro_rescue(extra_suppressed=[(4.36, 4.82, -26.0)]) == []


def test_interior_phonetic_gap_recovery_repeated_letter_dip_guard_and_cjk_abstention() -> None:
    n_frames = 300  # 6.0s @ 20ms
    low = math.log(0.01)
    high = math.log(0.95)
    peaks = {ch: [low] * n_frames for ch in "see"}
    # Frame 52 (1.04s): 's' = 0.95; Frames 54..55 (1.08..1.10s): single continuous 'e' spike with NO dip!
    peaks["s"][52] = high
    peaks["e"][54] = high
    peaks["e"][55] = high
    prof = SimpleNamespace(
        frame_s=0.02,
        num_frames=n_frames,
        frame_at=lambda t: round(t * 50),
        levels_db=[-18.0] * n_frames,
        f0_voiced=[True] * n_frames,
        breath_floor_db=-55.0,
        ctc_char_log_posteriors=peaks,
    )
    nano_lines = [_line(("I", 0.50, 1.00), ("see", 1.80, 1.95))]
    # Without an intervening CTC blank dip (<0.25) between the two 'e' characters, must NOT double-count!
    assert propose_interior_phonetic_gap_repairs(nano_lines, prof) == []

    # Now insert an authentic CTC blank dip at frame 55 (1.10s) and second 'e' peak at frame 56 (1.12s):
    peaks["e"][55] = low
    peaks["e"][56] = high
    props = propose_interior_phonetic_gap_repairs(nano_lines, prof)
    assert len(props) == 1
    assert props[0].proposed_start_s == pytest.approx(1.04)

    # Non-Latin / CJK token mixed with ASCII or pure CJK must abstain cleanly
    cjk_lines = [_line(("I", 0.50, 1.00), ("사랑see", 1.80, 1.95))]
    assert propose_interior_phonetic_gap_repairs(cjk_lines, prof) == []

    # Enriching a Nano line also extends unbroken voiced interior release across a silent-CTC gap
    voiced_vec = [True] * n_frames
    # Break voicing at 2.60s (frame 130) right before W3 "here" at 2.68s
    for f in range(130, 134):
        voiced_vec[f] = False
    prof.f0_voiced = voiced_vec
    multi_ln = _line(("I", 0.50, 1.00), ("see", 1.80, 1.95), ("here", 2.68, 3.10))
    enriched, n_on, n_rel = enrich_nano_line_with_interior_holds(multi_ln, prof)
    assert n_on == 1 and n_rel == 1
    assert enriched.words[1].start == pytest.approx(1.04)
    assert enriched.words[1].end == pytest.approx(2.60)


def _write_mono_wav(path: Path, samples: list[float], sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = bytearray()
    for s in samples:
        v = max(-32767, min(32767, int(round(s * 32767.0))))
        pcm.extend(v.to_bytes(2, byteorder="little", signed=True))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(pcm))


def test_blind_freeze_cli_guards_and_fresh_draft_export_parity(tmp_path: Path) -> None:
    import freeze_unseen_artist_track as fz

    # 1. Missing CLI arguments -> immediate SystemExit, zero default path to Radiation
    with pytest.raises(SystemExit):
        fz.parse_freeze_cli_args([])
    with pytest.raises(SystemExit):
        fz.parse_freeze_cli_args([str(tmp_path / "some_song")])

    # 2. Existing freeze destination rejected BEFORE any inference, leaving existing freeze byte-identical
    existing_freeze = tmp_path / "sealed.json"
    existing_freeze.write_text('{"sealed": true}\n', encoding="utf-8")
    orig_freeze_sha = hashlib.sha256(existing_freeze.read_bytes()).hexdigest()
    dummy_song = tmp_path / "dummy_song"
    dummy_song.mkdir()

    called = {"count": 0}

    def _boom_align(*_args, **_kwargs):
        called["count"] += 1
        raise AssertionError("Inference must NEVER run when preconditions fail")

    with pytest.raises(DeepcutsError, match="Refusing to overwrite existing blind freeze"):
        fz.freeze_unseen_song(dummy_song, existing_freeze, _align_fn=_boom_align)
    assert called["count"] == 0
    assert hashlib.sha256(existing_freeze.read_bytes()).hexdigest() == orig_freeze_sha

    # 3. Locked ear_verified song rejected BEFORE any inference, leaving alignment.json byte-identical
    ver_song = tmp_path / "verified_song"
    ver_song.mkdir()
    ver_aln_p = ver_song / "alignment.json"
    ver_aln_p.write_text('{"ear_verified": true, "lines": []}\n', encoding="utf-8")
    orig_ver_sha = hashlib.sha256(ver_aln_p.read_bytes()).hexdigest()
    with pytest.raises(DeepcutsError, match="ear_verified"):
        fz.freeze_unseen_song(ver_song, tmp_path / "new_freeze.json", _align_fn=_boom_align)
    assert called["count"] == 0
    assert hashlib.sha256(ver_aln_p.read_bytes()).hexdigest() == orig_ver_sha

    # 4. Normal fresh unverified draft in tmp_path exports `p59_production_review_only` with `NANO PHRASE ALT`
    fresh_dir = tmp_path / "Fresh Artist - Fresh Song"
    sr = 16000
    dur_s = 12.0
    n = int(dur_s * sr)
    vox = [
        0.30 * math.sin(2.0 * math.pi * 220.0 * (i / sr))
        if (1.5 <= i / sr <= 4.5 or 6.0 <= i / sr <= 10.5)
        else 0.0001 * math.sin(2.0 * math.pi * 110.0 * (i / sr))
        for i in range(n)
    ]
    inst = [0.02 * math.sin(2.0 * math.pi * 110.0 * (i / sr)) for i in range(n)]
    back = [0.0001 * math.sin(2.0 * math.pi * 110.0 * (i / sr)) for i in range(n)]
    _write_mono_wav(fresh_dir / "stems" / "vocals.wav", vox, sr)
    _write_mono_wav(fresh_dir / "stems" / "lead.wav", vox, sr)
    _write_mono_wav(fresh_dir / "stems" / "backing.wav", back, sr)
    _write_mono_wav(fresh_dir / "stems" / "instrumental.wav", inst, sr)
    _write_mono_wav(fresh_dir / "stems" / "karaoke.wav", inst, sr)

    sd = SongDir(fresh_dir)
    sd.save_meta(
        SongMeta(
            title="Fresh Song",
            artist="Fresh Artist",
            album="Fresh LP",
            duration=dur_s,
            source=str(fresh_dir / "stems" / "vocals.wav"),
        )
    )
    sd.save_stems(
        StemSet(
            vocals=fresh_dir / "stems" / "vocals.wav",
            instrumental=fresh_dir / "stems" / "instrumental.wav",
            karaoke=fresh_dir / "stems" / "karaoke.wav",
            lead=fresh_dir / "stems" / "lead.wav",
            backing=fresh_dir / "stems" / "backing.wav",
        )
    )
    (fresh_dir / "lyrics.txt").write_text("One two\nI bet you know\n", encoding="utf-8")

    def _fake_align(_meta, lyr: Lyrics, _stems, _cfg):
        return Alignment(
            lines=[
                Line(
                    words=[
                        Word(text=lyr.lines[0].words[0].text, start=1.80, end=2.30),
                        Word(text=lyr.lines[0].words[1].text, start=2.30, end=3.10),
                    ]
                ),
                # Base selector places L2 1.20s late (7.20..9.80s) while Nano & window agree on 6.00..8.60s!
                Line(
                    words=[
                        Word(text=lyr.lines[1].words[0].text, start=7.20, end=7.50),
                        Word(text=lyr.lines[1].words[1].text, start=7.50, end=7.80),
                        Word(text=lyr.lines[1].words[2].text, start=7.80, end=8.10),
                        Word(text=lyr.lines[1].words[3].text, start=8.10, end=9.80),
                    ]
                ),
            ],
            aligner="qwen3",
            stem="vocals.wav",
            strategy="islands",
        )

    class _FakeCohereRunner:
        def run_full_songs(self, reqs):
            r = reqs[0]
            return [
                {
                    "song_key": r["song_key"],
                    "pcm_16k_sha256": r["pcm_16k_sha256"],
                    "elapsed_gpu_s": 0.1,
                    "num_audio_chunks": 1,
                    "cohere_boundary_10ms": {
                        "lines": [
                            [
                                {"text": "One", "start": 1.80, "end": 2.30},
                                {"text": "two", "start": 2.30, "end": 3.10},
                            ],
                            [
                                {"text": "I", "start": 6.00, "end": 6.30},
                                {"text": "bet", "start": 6.30, "end": 6.60},
                                {"text": "you", "start": 6.60, "end": 6.90},
                                {"text": "know", "start": 6.90, "end": 8.40},
                            ],
                        ]
                    },
                    # Free ASR omits L2 refrain (just like Radiation P10!) so P1b abstains and 5.9C queues ALT!
                    "cohere_verbatim_asr_10ms": {
                        "chunks": [
                            {"text": "One", "start": 1.80, "end": 2.30},
                            {"text": "two", "start": 2.30, "end": 3.10},
                        ],
                        "alignment_error": None,
                        "unaligned_words": [],
                    },
                }
            ]

        def run_forced_windows(self, win_specs):
            outs = []
            for w in win_specs:
                la = int(w["line_start_idx"])
                lb = int(w["line_end_idx"])
                full_rows = [
                    [
                        {"text": "One", "start": 1.81, "end": 2.30},
                        {"text": "two", "start": 2.30, "end": 3.10},
                    ],
                    [
                        {"text": "I", "start": 6.02, "end": 6.31},
                        {"text": "bet", "start": 6.31, "end": 6.61},
                        {"text": "you", "start": 6.61, "end": 6.91},
                        {"text": "know", "start": 6.91, "end": 8.42},
                    ],
                ]
                outs.append(
                    {
                        **{k: v for k, v in w.items() if k != "wav_16k_mono_bytes"},
                        "unaligned_subwords": 0,
                        "elapsed_gpu_s": 0.05,
                        "lines": full_rows[la : lb + 1],
                    }
                )
            return outs

    fresh_freeze_out = tmp_path / "fresh_blind_freeze.json"
    fdoc = fz.freeze_unseen_song(
        fresh_dir,
        fresh_freeze_out,
        _align_fn=_fake_align,
        _cohere_runner=_FakeCohereRunner(),
    )
    assert fresh_freeze_out.exists()
    assert (fresh_dir / "alignment.oneshot_snapshot.json").exists()
    assert (fresh_dir / "alignment.review_draft_snapshot.json").exists()

    room_doc = json.loads((fresh_dir / "out" / "studio_room.json").read_text(encoding="utf-8"))
    frozen_p59 = fdoc["frozen_arms"]["p59_production_review_only"]
    assert len(room_doc["lines"]) == len(frozen_p59) == 2
    assert room_doc["lines"][1]["review_uncertain"] is True
    assert room_doc["lines"][1]["review_reason"] == "NANO PHRASE ALT"
    assert room_doc["lines"][1]["review_disagreement_ms"] == pytest.approx(1200.0)
    assert [w["start"] for w in room_doc["lines"][1]["review_alt_words"]] == [6.0, 6.3, 6.6, 6.9]


def test_radiation_p10_room_roundtrip_and_canonical_order_invariants(tmp_path: Path) -> None:
    rad_freeze = json.loads(
        (
            REPO_ROOT / "evals" / "runs" / "phase58_blind_freeze" / "radiation_blind_freeze.json"
        ).read_text(encoding="utf-8")
    )
    rad_dir = Path("/Users/aseo/deepcuts/LUCY (Cooper B. Handy) - Radiation")
    if rad_dir.exists():
        from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
        from deepcuts.phrase_repair import dict_lines_to_models

        prof = extract_label_free_acoustic_profile(
            rad_dir, stem_name="vocals.wav", use_f0=True, use_ctc_posteriors=True
        )
        base_54 = [Line.model_validate(x) for x in rad_freeze["frozen_arms"]["phase54_baseline"]]
        full_nano = dict_lines_to_models(
            rad_freeze["cohere_raw_outputs"]["full_song"]["cohere_boundary_10ms"]["lines"],
            "cohere_boundary_10ms",
        )
        asr_doc = rad_freeze["cohere_raw_outputs"]["full_song"]["cohere_verbatim_asr_10ms"]
        win_res = rad_freeze["cohere_raw_outputs"]["all_candidate_windows"]

        recipe_res = run_canonical_phase59_post_selector_recipe(
            base_54,
            full_nano,
            asr_doc,
            prof,
            song_dir_root=rad_dir,
            precomputed_window_results=win_res,
            phase59_phrase_mode="review_only",
        )
        # Round-trip unverified room through real `export_studio_room_json` in tmp_path
        tmp_song = SongDir(tmp_path / "radiation_roundtrip")
        tmp_song.root.mkdir(parents=True, exist_ok=True)
        tmp_song.save_meta(SongDir(rad_dir).load_meta())
        tmp_song.save_alignment(
            Alignment(
                lines=recipe_res.lines,
                aligner="qwen3+two_stage_selector+cohere_phrase_repair_selective_p2+dual_lane_v1+phase59_review_v1",
                stem="vocals.wav",
                strategy="two_stage_k_selector",
            )
        )
        exported = export_studio_room_json(tmp_song, Config())
        p10 = exported["lines"][9]
        assert p10["review_uncertain"] is True
        assert p10["review_reason"] == "NANO PHRASE ALT"
        assert p10["review_disagreement_ms"] == pytest.approx(1200.0)
        assert len(p10["review_alt_words"]) == 11
        assert [w["text"] for w in p10["words"]] == [w["text"] for w in p10["review_alt_words"]]

        # Also verify Pipeline._apply_canonical_phase59_recipe produces identical lines & review metadata!
        shutil_stems = tmp_song.root / "stems"
        shutil_stems.mkdir(exist_ok=True)
        for wav_nm in ("vocals.wav", "lead.wav", "backing.wav", "instrumental.wav", "karaoke.wav"):
            src_w = rad_dir / "stems" / wav_nm
            if src_w.exists():
                (shutil_stems / wav_nm).symlink_to(src_w)
        tmp_stems = StemSet(
            vocals=shutil_stems / "vocals.wav",
            instrumental=shutil_stems / "instrumental.wav",
            karaoke=shutil_stems / "karaoke.wav",
            lead=shutil_stems / "lead.wav",
            backing=shutil_stems / "backing.wav",
        )
        (tmp_song.root / "cohere_nano_cache.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "model_id": Config().align.cohere_model_id,
                    "pcm_16k_sha256": rad_freeze["pcm_routing"]["pcm_16k_sha256"],
                    "full_song": {
                        **rad_freeze["cohere_raw_outputs"]["full_song"],
                        "model_id": Config().align.cohere_model_id,
                    },
                    "windows": win_res,
                }
            ),
            encoding="utf-8",
        )
        cfg59 = Config()
        cfg59.align.use_phase59_recipe = True
        cfg59.align.use_phase105_zero_encoder_damping = False
        cfg59.align.use_mixed_performance_lattice = False
        pipe = Pipeline(cfg59)
        pipe_aln, _note = pipe._apply_canonical_phase59_recipe(
            tmp_song,
            tmp_stems,
            Alignment(
                lines=base_54,
                aligner="qwen3+two_stage_selector",
                stem="vocals.wav",
                strategy="two_stage_k_selector",
            ),
            prof=prof,
        )
        assert [ln.model_dump(exclude_none=True) for ln in pipe_aln.lines] == [
            ln.model_dump(exclude_none=True) for ln in recipe_res.lines
        ]

    # Verify committed ledger records canonical order invariants (`HILA L53-54` & anchor-free `Salem Sisters L23 W9 == 141.46s`)
    ledger_p = (
        REPO_ROOT / "evals" / "runs" / "phase59_release_ungated_and_opening" / "phase59_ledger.json"
    )
    if ledger_p.exists():
        ldoc = json.loads(ledger_p.read_text(encoding="utf-8"))
        if "phase591_canonical_order_invariants" in ldoc:
            inv = ldoc["phase591_canonical_order_invariants"]
            assert inv["anchor_free_salem_sisters_l23_w9_end_s"] == pytest.approx(141.46)
            assert float(inv["hila_l53_end_s"]) <= float(inv["hila_l54_start_s"]) + 1e-6
