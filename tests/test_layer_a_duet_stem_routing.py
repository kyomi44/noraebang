"""Hermetic tests for Layer A Duet-Aware & RoFormer-Agnostic Vocal Stem Routing."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from deepcuts.models import Alignment, Line, Word
from deepcuts.research_harness import sha256_file
from deepcuts.stem_router import (
    build_singer_routing_context,
    plan_bidirectional_stem_routing,
    read_wav_float32,
    route_song_karaoke_stems,
    write_wav_pcm16,
)

_TESTS_DIR = Path(__file__).resolve().parent


def _load_router_helpers():
    spec = importlib.util.spec_from_file_location(
        "_p70_layer_a_fix", (_TESTS_DIR / "test_phase70_stem_router.py").resolve()
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_H = _load_router_helpers()
_make_profile = _H._make_synthetic_profile
_paint = _H._paint_voiced_span


def test_layer_a_duet_colead_recovers_yaelle_solo_and_protects_harmonies() -> None:
    """Ceremony archetype: Jonah (A) + Yaelle (B) duet with role=None.
    - RoFormer puts Jonah in lead.wav and dumps Yaelle's solo lines into backing.wav (-80 dB lead).
    - Genuine simultaneous 4th/5th duet harmony stays protected on backing.wav.
    """
    lead_p = _make_profile(duration_s=16.0)
    back_p = _make_profile(duration_s=16.0)

    # P01 [1.0-3.0s]: Jonah solo in lead.wav
    _paint(lead_p, 1.0, 3.0, db=-17.0, midi=55.0, active_chars="areyouwaiting")
    # P02 [3.5-5.5s]: Yaelle solo reply dumped into backing.wav (-85 dB lead vs -19 dB back!)
    _paint(back_p, 3.5, 5.5, db=-19.0, midi=67.0, active_chars="areyouwaiting")
    # P03 [6.5-9.0s]: Jonah + Yaelle simultaneous 5th harmony (55 MIDI vs 62 MIDI, 7.0 st)
    _paint(lead_p, 6.5, 9.0, db=-16.0, midi=55.0, active_chars="wheninotice")
    _paint(back_p, 6.5, 9.0, db=-20.0, midi=62.0, active_chars="wheninotice")
    # P04 [10.0-12.5s]: Yaelle solo outro dumped into backing.wav (-75 dB lead vs -18 dB back!)
    _paint(back_p, 10.0, 12.5, db=-18.0, midi=66.0, active_chars="imloggingin")

    lines = [
        Line(
            words=[Word(text="Are", start=1.0, end=1.6), Word(text="waiting", start=1.6, end=3.0)]
        ),
        Line(
            words=[Word(text="Are", start=3.5, end=4.2), Word(text="waiting", start=4.2, end=5.5)]
        ),
        Line(
            words=[Word(text="When", start=6.5, end=7.5), Word(text="notice", start=7.5, end=9.0)]
        ),
        Line(
            words=[
                Word(text="Im", start=10.0, end=10.8),
                Word(text="logging", start=10.8, end=12.5),
            ]
        ),
    ]
    sa_doc = {
        "diagnosis": {
            "is_likely_multi_singer": True,
            "estimated_singer_count": 2,
            "roster": [{"id": "A", "name": "Jonah"}, {"id": "B", "name": "Yaelle"}],
        },
        "lines": [
            {
                "line_index": 0,
                "predicted_label": "A",
                "predicted_singer_name": "Jonah",
                "confidence": "sure",
                "also_heard": None,
                "text": "Are waiting",
            },
            {
                "line_index": 1,
                "predicted_label": "B",
                "predicted_singer_name": "Yaelle",
                "confidence": "sure",
                "also_heard": None,
                "text": "Are waiting",
            },
            {
                "line_index": 2,
                "predicted_label": "A",
                "predicted_singer_name": "Jonah",
                "confidence": "sure",
                "also_heard": "Yaelle",
                "text": "When notice",
            },
            {
                "line_index": 3,
                "predicted_label": "B",
                "predicted_singer_name": "Yaelle",
                "confidence": "sure",
                "also_heard": None,
                "text": "Im logging",
            },
        ],
    }

    s_ctx = build_singer_routing_context(lines, singer_attribution_doc=sa_doc)
    assert s_ctx.song_vocal_mode == "duet"
    assert s_ctx.co_lead_singers == ("A", "B")

    decs = plan_bidirectional_stem_routing(lines, lead_p, back_p, singer_context=s_ctx)
    assert len(decs) == 4
    # P01 Jonah clean lead
    assert decs[0].classification == "clean_solo_lead"
    assert decs[0].singer_name == "Jonah"
    assert decs[0].simultaneity == "solo_moment"
    # P02 Yaelle solo co-lead -> recovered into lead!
    assert decs[1].classification == "misplaced_duet_colead"
    assert decs[1].action == "transfer_back_to_lead"
    assert decs[1].beta_back_to_lead == 1.0
    assert decs[1].singer_name == "Yaelle"
    assert decs[1].simultaneity == "solo_moment"
    # P03 Simultaneous 5th harmony -> PROTECTED!
    assert decs[2].classification == "non_unison_harmony_swell"
    assert decs[2].action == "preserve_backing"
    assert decs[2].simultaneity == "simultaneous_harmony"
    # P04 Yaelle solo outro -> recovered into lead!
    assert decs[3].classification == "misplaced_duet_colead"
    assert decs[3].action == "transfer_back_to_lead"
    assert decs[3].singer_name == "Yaelle"


def test_layer_a_orthogonal_keep_recovers_lead_without_purple_role() -> None:
    """Dsco preferential (woah-oh) archetype: `audio_route='keep'` on a non-purple solo line
    where RoFormer put the voice in lead.wav (-18 dB) and left backing.wav empty (-60 dB)
    MUST recover 100% of lead->backing so it stays audible in karaoke regardless of white/purple role!
    """
    lead_p = _make_profile(duration_s=8.0)
    back_p = _make_profile(duration_s=8.0)
    _paint(lead_p, 2.0, 4.0, db=-18.0, midi=65.0, active_chars="woahoh")

    lines = [
        Line(
            audio_route="keep",
            role="lead",  # Visual white text, NOT purple!
            words=[Word(text="woah-oh", start=2.0, end=4.0)],
        )
    ]
    decs = plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert len(decs) == 1
    assert decs[0].classification == "explicit_keep_override"
    assert decs[0].action == "recover_lead_to_back"
    assert decs[0].alpha_lead_to_back == 1.0
    assert decs[0].beta_back_to_lead == 0.0


def test_layer_a_song_level_roformer_collapse_rescues_solo_lines_and_preserves_harmony() -> None:
    """Milk archetype: unannotated song (role=None, no singer sidecar) where RoFormer dumped
    >=40% of the song's solo lines into backing.wav, while several chorus lines have real lower
    harmonies (4th/5th interval). Solo lines recover cleanly; genuine harmonies stay protected!
    """
    lead_p = _make_profile(duration_s=36.0)
    back_p = _make_profile(duration_s=36.0)
    lines: list[Line] = []

    # 6 collapsed solo lines dumped completely into backing.wav (-80 dB lead, -20 dB back)
    for idx in range(6):
        s0 = 1.0 + idx * 3.0
        s1 = s0 + 2.0
        _paint(back_p, s0, s1, db=-20.0, midi=60.0 + idx, active_chars="sleeponthisbed")
        lines.append(Line(words=[Word(text=f"solo{idx}", start=s0, end=s1)]))

    # 2 normal clean lead lines
    for idx in range(2):
        s0 = 20.0 + idx * 3.0
        s1 = s0 + 2.0
        _paint(lead_p, s0, s1, db=-18.0, midi=64.0, active_chars="normallead")
        lines.append(Line(words=[Word(text=f"clean{idx}", start=s0, end=s1)]))

    # 2 genuine lower-harmony lines (intact lead -25 dB at 67 MIDI + backing -18 dB at 60 MIDI = 7.0 st)
    for idx in range(2):
        s0 = 27.0 + idx * 4.0
        s1 = s0 + 2.5
        _paint(lead_p, s0, s1, db=-25.0, midi=67.0, active_chars="driftaway")
        _paint(back_p, s0, s1, db=-18.0, midi=60.0, active_chars="driftaway")
        lines.append(Line(words=[Word(text=f"harm{idx}", start=s0, end=s1)]))

    decs = plan_bidirectional_stem_routing(lines, lead_p, back_p)
    assert len(decs) == 10
    for idx in range(6):
        assert decs[idx].classification == "misplaced_primary_vocal"
        assert decs[idx].action == "transfer_back_to_lead"
    for idx in (6, 7):
        assert decs[idx].classification == "clean_solo_lead"
    for idx in (8, 9):
        assert decs[idx].classification == "non_unison_harmony_swell"
        assert decs[idx].action == "preserve_backing"
        assert decs[idx].simultaneity == "simultaneous_harmony"


def test_layer_a_stale_singer_sidecar_ignored_and_duet_per_singer_stems_conserve_pcm(
    tmp_path: Path,
) -> None:
    """Verify:
    1. Stale/mismatched `singer_attribution.json` line text is safely ignored.
    2. Valid duet `route_song_karaoke_stems(..., export_singer_stems=True)` exports lossless
       `routed_singer_A.wav` + `routed_singer_B.wav` + `routed_singer_shared.wav` whose sample sum
       equals `routed_lead.wav` (`< 1e-6`), while raw stems and word timestamps remain untouched!
    """
    # 1. Stale sidecar mismatch check
    lines_mismatch = [Line(words=[Word(text="Completely different lyrics", start=1.0, end=2.0)])]
    stale_doc = {
        "diagnosis": {
            "is_likely_multi_singer": True,
            "roster": [{"id": "A", "name": "Jonah"}, {"id": "B", "name": "Yaelle"}],
        },
        "lines": [
            {
                "line_index": 0,
                "predicted_label": "B",
                "predicted_singer_name": "Yaelle",
                "confidence": "sure",
                "text": "Ah ah ah",
            }
        ],
    }
    stale_ctx = build_singer_routing_context(lines_mismatch, singer_attribution_doc=stale_doc)
    assert stale_ctx.by_line == {}
    assert stale_ctx.song_vocal_mode == "solo"

    # 2. End-to-end duet stem routing + per-singer stem conservation
    song_dir = tmp_path / "ear - Synth Duet"
    stems_dir = song_dir / "stems"
    stems_dir.mkdir(parents=True)

    sr = 16000
    dur_s = 8.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr

    # Jonah active [1.0-3.0s] in lead.wav; Yaelle active [4.5-6.5s] dumped into backing.wav!
    lead_sig = np.zeros((n, 2), dtype=np.float32)
    back_sig = np.zeros((n, 2), dtype=np.float32)
    m_a = (t >= 1.0) & (t <= 3.0)
    m_b = (t >= 4.5) & (t <= 6.5)
    lead_sig[m_a, 0] = 0.35 * np.sin(2.0 * math.pi * 165.0 * t[m_a])
    lead_sig[m_a, 1] = 0.30 * np.cos(2.0 * math.pi * 165.0 * t[m_a])
    back_sig[m_b, 0] = 0.30 * np.sin(2.0 * math.pi * 392.0 * t[m_b])
    back_sig[m_b, 1] = 0.28 * np.cos(2.0 * math.pi * 392.0 * t[m_b])

    raw_lead_wav = stems_dir / "lead.wav"
    raw_back_wav = stems_dir / "backing.wav"
    write_wav_pcm16(raw_lead_wav, lead_sig, sr)
    write_wav_pcm16(raw_back_wav, back_sig, sr)
    sha_l = sha256_file(raw_lead_wav)
    sha_b = sha256_file(raw_back_wav)

    lead_p = _make_profile(duration_s=dur_s)
    back_p = _make_profile(duration_s=dur_s)
    _paint(lead_p, 1.0, 3.0, db=-18.0, midi=52.0, active_chars="jonahline")
    _paint(back_p, 4.5, 6.5, db=-19.0, midi=67.0, active_chars="yaelleline")

    lines = [
        Line(words=[Word(text="jonah", start=1.0, end=2.0), Word(text="line", start=2.0, end=3.0)]),
        Line(
            words=[Word(text="yaelle", start=4.5, end=5.5), Word(text="line", start=5.5, end=6.5)]
        ),
    ]
    orig_times = [(w.start, w.end) for ln in lines for w in ln.words]
    aln = Alignment(lines=lines, aligner="phase12", stem="audio.wav", strategy="singing_full_mix")

    (song_dir / "singer_attribution.json").write_text(
        json.dumps(
            {
                "diagnosis": {
                    "is_likely_multi_singer": True,
                    "estimated_singer_count": 2,
                    "roster": [{"id": "A", "name": "Jonah"}, {"id": "B", "name": "Yaelle"}],
                },
                "lines": [
                    {
                        "line_index": 0,
                        "predicted_label": "A",
                        "predicted_singer_name": "Jonah",
                        "confidence": "sure",
                        "text": "jonah line",
                    },
                    {
                        "line_index": 1,
                        "predicted_label": "B",
                        "predicted_singer_name": "Yaelle",
                        "confidence": "sure",
                        "text": "yaelle line",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    rep = route_song_karaoke_stems(
        song_dir,
        alignment=aln,
        lead_profile=lead_p,
        back_profile=back_p,
        export_singer_stems=True,
        write_outputs=True,
    )

    # 1. Raw stems & word timings are 100% immutable
    assert sha256_file(raw_lead_wav) == sha_l
    assert sha256_file(raw_back_wav) == sha_b
    assert [(w.start, w.end) for ln in aln.lines for w in ln.words] == orig_times

    # 2. Duet mode detected, Yaelle transferred to lead, per-singer stems exported
    assert rep.song_vocal_mode == "duet"
    assert rep.co_lead_singers == ("A", "B")
    assert rep.transferred_back_to_lead_count == 1
    assert set(rep.singer_stem_paths.keys()) == {"A", "B", "shared"}
    assert rep.max_singer_sum_residual < 1e-6

    # 3. Sample-for-sample conservation across BOTH (routed_lead + routed_back) AND sum(singer_stems)
    r_lead, _ = read_wav_float32(Path(rep.routed_lead_path))
    r_back, _ = read_wav_float32(Path(rep.routed_backing_path))
    s_a, _ = read_wav_float32(Path(rep.singer_stem_paths["A"]))
    s_b, _ = read_wav_float32(Path(rep.singer_stem_paths["B"]))
    s_sh, _ = read_wav_float32(Path(rep.singer_stem_paths["shared"]))

    assert float(np.max(np.abs((s_a + s_b + s_sh) - r_lead))) < 1e-6
    # Jonah stem carries Jonah [1.2-2.8s] and is silent during Yaelle [4.7-6.3s]
    assert float(np.sqrt(np.mean(s_a[int(1.2 * sr) : int(2.8 * sr)] ** 2))) > 0.15
    assert float(np.sqrt(np.mean(s_a[int(4.7 * sr) : int(6.3 * sr)] ** 2))) < 1e-4
    # Yaelle stem carries Yaelle [4.7-6.3s] (recovered from backing.wav!) and backing is now silent there!
    assert float(np.sqrt(np.mean(s_b[int(4.7 * sr) : int(6.3 * sr)] ** 2))) > 0.15
    assert float(np.sqrt(np.mean(r_back[int(4.7 * sr) : int(6.3 * sr)] ** 2))) < 1e-4
