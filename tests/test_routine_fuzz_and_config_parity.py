"""Routine maintenance regression & property-based fuzzing tests.

Locks in:
1. Exact schema and default parity between `deepcuts.example.toml` and `Config()`.
2. Cryptographic `verify_code_sha=True` integrity across all frozen model bundles (`phase591`..`phase99`).
3. Property-based WAV reader resilience against truncated `WAVE_FORMAT_EXTENSIBLE` headers, partial
   multi-channel frames, and extreme IEEE float64 casts without `RuntimeWarning` or `ValueError`.
4. Open-ended / `[None, None]` / `NaN` HuggingFace & Cohere ASR chunk resilience in Phase 6.2.1/6.2.2.
5. Fail-closed `DeepcutsError` handling across malformed room JSON preflight payloads and empty stems.
6. Pure in-memory multi-version room JSON assembly without mutating `alignment.json` on disk.
"""

from __future__ import annotations

import json
import random
import struct
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest

from deepcuts.acoustic_signals import TrackAcousticProfile
from deepcuts.acoustic_stem_chooser import FrozenAcousticStemChooserBundle
from deepcuts.clean_evidence_viterbi import FrozenCleanEvidenceViterbiBundle
from deepcuts.config import Config, load_config
from deepcuts.connected_phrase_optimizer import FrozenConnectedPhraseBundle
from deepcuts.endpoint_chooser import FrozenEndpointChooserBundle
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import (
    apply_phase62a_cross_encoder_intraphrase_onsets,
    apply_phase62b_unbroken_sustained_releases,
    apply_phase622_early_onset_and_seam_fusion,
    attach_phase62c_intraphrase_review_alts,
)
from deepcuts.joint_span_seam_viterbi import FrozenJointSpanSeamBundle
from deepcuts.learned_refiner import FrozenLearnedRefinerBundle
from deepcuts.models import Alignment, Line, SongMeta, Word
from deepcuts.phase101_mbr_lattice import FrozenPhase101MbrLatticeBundle
from deepcuts.phase103_dedup_max_marginal import FrozenPhase103DedupMaxMarginalBundle
from deepcuts.phase104_anchorfree_lineage_coherence import FrozenPhase104LineageCoherenceBundle
from deepcuts.phase105_zero_encoder_damping import FrozenPhase105ZeroEncoderDampingBundle
from deepcuts.phase113_symmetric_backbone import FrozenPhase113SymmetricBackboneBundle
from deepcuts.preflight import alignment_from_room_doc, run_room_json_preflight
from deepcuts.publish import build_publishable_room_json
from deepcuts.research_harness import LOCKED_HISTORICAL_SELECTOR_BUNDLES, ReadOnlyBenchmarkGuard
from deepcuts.seam_sequence_selector import FrozenSeamSequenceSelectorBundle
from deepcuts.selector import FrozenSelectorBundle, compute_selector_pipeline_code_sha256
from deepcuts.sequence_selector import FrozenSequenceSelectorBundle
from deepcuts.stem_router import (
    VocalRoutingEvent,
    measure_event_stem_evidence,
    read_wav_float32,
    route_song_karaoke_stems,
    write_wav_float32,
)
from deepcuts.workspace import SongDir

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_profile(n_frames: int) -> TrackAcousticProfile:
    rng = random.Random(42)
    eff = [-24.0 if (f % 7) else -56.0 for f in range(n_frames)]
    ctc = {
        ch: [rng.uniform(-8.0, -0.1) for _ in range(n_frames)]
        for ch in "abcdefghijklmnopqrstuvwxyz"
    }
    return TrackAcousticProfile(
        frame_s=0.02,
        duration=n_frames * 0.02,
        levels_db=list(eff),
        eff_db=eff,
        sbr_weights=[0.9] * n_frames,
        active=[e > -45.0 for e in eff],
        onset_strength=[0.3] * n_frames,
        f0_voiced=[e > -45.0 for e in eff],
        f0_hz=[220.0 if e > -45.0 else 0.0 for e in eff],
        f0_midi=[57.0 if e > -45.0 else 0.0 for e in eff],
        f0_confidence=[0.85 if e > -45.0 else 0.0 for e in eff],
        f0_source="swiftf0",
        f0_vel_st_per_s=[0.0] * n_frames,
        f0_acc_st_per_s2=[0.0] * n_frames,
        note_step_st=[0.0] * n_frames,
        band_db={b: list(eff) for b in ("sub", "body", "presence", "air")},
        shape_db={b: [0.0] * n_frames for b in ("tilt", "flatness")},
        harmonicity=[0.8] * n_frames,
        sibilant_ratio=[0.1] * n_frames,
        articulatory_flux=[0.2] * n_frames,
        melisma_score=[0.1] * n_frames,
        word_changepoint_score=[0.2] * n_frames,
        offset_release_score=[0.2] * n_frames,
        cross_stem_coherence=[0.5] * n_frames,
        loud_floor_db=-16.0,
        breath_floor_db=-52.0,
        ctc_char_log_posteriors=ctc,
    )


def test_example_toml_matches_default_config_exactly() -> None:
    toml_path = REPO_ROOT / "deepcuts.example.toml"
    example_cfg = load_config(toml_path)
    default_cfg = Config()
    assert example_cfg == default_cfg
    raw_toml = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    align_toml = raw_toml.get("align", {})
    for field_name in type(default_cfg.align).model_fields:
        if field_name.startswith(
            ("use_phase10", "phase10", "use_phase11", "phase11", "use_phase12", "phase12")
        ):
            assert field_name in align_toml, (
                f"AlignConfig field {field_name!r} missing from [align] in deepcuts.example.toml"
            )


def test_all_frozen_model_bundles_verify_code_sha_and_integrity() -> None:
    models_dir = REPO_ROOT / "evals" / "models"
    verified_filenames: set[str] = set()
    with ReadOnlyBenchmarkGuard(REPO_ROOT):
        p42_doc = json.loads(
            (models_dir / "phase42_two_stage_selector_frozen.json").read_text(encoding="utf-8")
        )
        assert p42_doc.get("schema_version") == 1 and p42_doc.get("stage1_base_crf", {}).get(
            "weights"
        )
        verified_filenames.add("phase42_two_stage_selector_frozen.json")

        for fname in LOCKED_HISTORICAL_SELECTOR_BUNDLES:
            _hist_bundle, rec_sha = FrozenSelectorBundle.load(
                models_dir / fname, verify_code_sha=False
            )
            assert len(rec_sha) == 64
            verified_filenames.add(fname)

        live_sel_sha = compute_selector_pipeline_code_sha256()
        b591, _ = FrozenSelectorBundle.load(
            models_dir / "phase591_two_stage_selector_frozen.json", verify_code_sha=True
        )
        b60, _ = FrozenSelectorBundle.load(
            models_dir / "phase60_two_stage_selector_frozen.json", verify_code_sha=True
        )
        assert b591.selector_pipeline_code_sha256 == live_sel_sha
        assert b60.selector_pipeline_code_sha256 == live_sel_sha
        verified_filenames.update(
            {
                "phase591_two_stage_selector_frozen.json",
                "phase60_two_stage_selector_frozen.json",
            }
        )

        b91, sha91 = FrozenLearnedRefinerBundle.load(
            models_dir / "phase91_learned_refiner_frozen.json"
        )
        b92, sha92 = FrozenLearnedRefinerBundle.load(
            models_dir / "phase92_learned_refiner_frozen.json"
        )
        assert b91.model_id and len(sha91) == 64
        assert b92.model_id and len(sha92) == 64
        verified_filenames.update(
            {
                "phase91_learned_refiner_frozen.json",
                "phase92_learned_refiner_frozen.json",
            }
        )
        for fname, loader_cls in (
            ("phase93_sequence_selector_frozen.json", FrozenSequenceSelectorBundle),
            ("phase94_seam_sequence_selector_frozen.json", FrozenSeamSequenceSelectorBundle),
            ("phase94b_seam_pruned980_frozen.json", FrozenSeamSequenceSelectorBundle),
            ("phase95_endpoint_chooser_frozen.json", FrozenEndpointChooserBundle),
            ("phase96_acoustic_stem_chooser_frozen.json", FrozenAcousticStemChooserBundle),
            ("phase97_joint_span_seam_frozen.json", FrozenJointSpanSeamBundle),
            ("phase98_clean_evidence_viterbi_frozen.json", FrozenCleanEvidenceViterbiBundle),
            ("phase99_connected_phrase_frozen.json", FrozenConnectedPhraseBundle),
            ("phase101_mbr_lattice_frozen.json", FrozenPhase101MbrLatticeBundle),
            ("phase103_dedup_max_marginal_frozen.json", FrozenPhase103DedupMaxMarginalBundle),
            (
                "phase104_anchorfree_lineage_coherence_frozen.json",
                FrozenPhase104LineageCoherenceBundle,
            ),
            ("phase105_zero_encoder_damping_frozen.json", FrozenPhase105ZeroEncoderDampingBundle),
            ("phase113_symmetric_backbone_frozen.json", FrozenPhase113SymmetricBackboneBundle),
        ):
            _, rec_sha = loader_cls.load(models_dir / fname, verify_code_sha=True)
            assert len(rec_sha) == 64
            verified_filenames.add(fname)

    all_disk_json = {p.name for p in models_dir.glob("*.json")}
    assert verified_filenames == all_disk_json, (
        f"Unverified frozen model bundles in evals/models/: {sorted(all_disk_json - verified_filenames)}"
    )


def test_wav_reader_fuzz_truncated_headers_and_partial_frames(tmp_path: Path) -> None:
    rng = random.Random(20261224)

    # 1. Truncated WAVE_FORMAT_EXTENSIBLE (0xFFFE) fmt chunk claiming 40 bytes in a 44-byte file
    trunc_ext = (
        b"RIFF"
        + struct.pack("<I", 36)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", 40)
        + b"\xfe\xff"
        + b"\x00" * 22
    )
    p_ext = tmp_path / "trunc_ext.wav"
    p_ext.write_bytes(trunc_ext)
    with pytest.raises(DeepcutsError):
        read_wav_float32(p_ext)

    # 2. Partial trailing bytes & multi-channel partial frames across PCM16/24/32 and Float32/64
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for fmt_tag, bps in [(1, 16), (1, 24), (1, 32), (3, 32), (3, 64)]:
            for ch in (1, 2, 3):
                frame_sz = ch * (bps // 8)
                for extra in (1, 2, 3, 5):
                    payload = bytes(rng.getrandbits(8) for _ in range(frame_sz * 4 + extra))
                    hdr = struct.pack(
                        "<4sI4s4sIHHIIHH4sI",
                        b"RIFF",
                        36 + len(payload),
                        b"WAVE",
                        b"fmt ",
                        16,
                        fmt_tag,
                        ch,
                        44100,
                        44100 * frame_sz,
                        frame_sz,
                        bps,
                        b"data",
                        len(payload) + 17,
                    )
                    fp = tmp_path / f"f{fmt_tag}_{bps}_{ch}_{extra}.wav"
                    fp.write_bytes(hdr + payload)
                    arr, sr = read_wav_float32(fp)
                    assert sr == 44100
                    assert arr.shape == (len(payload) // frame_sz, ch)
                    assert arr.dtype == np.float32


def test_intraphrase_fusion_open_ended_and_nan_asr_chunks() -> None:
    prof = _make_profile(80)
    base = [
        Line(
            words=[
                Word(text="hello", start=0.10, end=0.45),
                Word(text="world", start=0.50, end=1.10),
            ]
        )
    ]
    nano = [
        Line(
            words=[
                Word(text="hello", start=0.12, end=0.42),
                Word(text="world", start=0.82, end=1.25),
            ]
        )
    ]
    asr_doc = {
        "chunks": [
            {"text": "hello", "timestamp": [0.12, None]},
            {"text": "world", "timestamp": [None, None]},
            {"text": "ghost", "timestamp": [float("nan"), float("inf")]},
            {"text": "bad", "start": "not-a-number", "end": None},
        ]
    }
    l62a, _ = apply_phase62a_cross_encoder_intraphrase_onsets(base, nano, asr_doc, [], prof)
    l62b, _ = apply_phase62b_unbroken_sustained_releases(l62a, asr_doc, prof)
    l62c, _ = attach_phase62c_intraphrase_review_alts(l62b, nano, asr_doc, [], prof)
    l622, _, _ = apply_phase622_early_onset_and_seam_fusion(base, nano, asr_doc, [], prof)
    assert len(l62c) == 1 and len(l622) == 1


@pytest.mark.parametrize(
    "bad_doc",
    [
        {},
        {"versions": {"transcribed": {"lines": [123]}}},
        {"versions": {"transcribed": {"lines": [{"words": 99}]}}},
        {
            "versions": {
                "transcribed": {
                    "lines": [
                        {"stanza": "verse-1", "words": [{"text": "a", "start": 0.1, "end": 0.5}]}
                    ]
                }
            }
        },
        {
            "versions": {
                "transcribed": {
                    "lines": [
                        {"stanza": float("nan"), "words": [{"text": "a", "start": 0.1, "end": 0.5}]}
                    ]
                }
            }
        },
        {
            "versions": {
                "transcribed": {"lines": [{"words": [{"text": "a", "start": "bad", "end": 0.5}]}]}
            }
        },
        {
            "meta": {"duration": "not-a-float"},
            "versions": {
                "transcribed": {"lines": [{"words": [{"text": "a", "start": 0.1, "end": 0.5}]}]}
            },
        },
        {
            "meta": {"duration": -3.0},
            "versions": {
                "transcribed": {"lines": [{"words": [{"text": "a", "start": 0.1, "end": 0.5}]}]}
            },
        },
        {
            "meta": {"duration": float("nan")},
            "versions": {
                "transcribed": {"lines": [{"words": [{"text": "a", "start": 0.1, "end": 0.5}]}]}
            },
        },
    ],
)
def test_room_json_preflight_malformed_payloads_fail_closed_with_deepcuts_error(
    tmp_path: Path, bad_doc: dict[str, object]
) -> None:
    rp = tmp_path / "bad_room.json"
    rp.write_text(json.dumps(bad_doc, allow_nan=True), encoding="utf-8")
    with pytest.raises(DeepcutsError):
        run_room_json_preflight(rp, evals_root=tmp_path / "empty_evals")


def test_empty_zero_sample_stem_routing_fails_closed_without_index_error(tmp_path: Path) -> None:
    empty_prof = _make_profile(0)
    ev = VocalRoutingEvent(
        event_id="P01_lead",
        line_index=0,
        event_kind="primary_lead",
        words=(Word(text="hi", start=0.0, end=0.4),),
        start_s=0.0,
        end_s=0.4,
    )
    ev_res = measure_event_stem_evidence(ev, empty_prof, empty_prof)
    assert ev_res.lead_rms_db == -100.0
    assert ev_res.back_peak_db == -100.0

    sroot = tmp_path / "empty_song"
    (sroot / "stems").mkdir(parents=True)
    z = np.zeros((0, 2), dtype=np.float32)
    for stem_name in ("lead.wav", "backing.wav", "instrumental.wav", "vocals.wav"):
        write_wav_float32(sroot / "stems" / stem_name, z, 16000)
    aln = Alignment(
        lines=[Line(words=[Word(text="hi", start=0.0, end=0.4)])],
        aligner="qwen3",
        stem="vocals.wav",
        strategy="islands",
    )
    with pytest.raises(DeepcutsError, match="0-sample"):
        route_song_karaoke_stems(
            sroot,
            alignment=aln,
            lead_profile=empty_prof,
            back_profile=empty_prof,
            write_outputs=False,
        )


def test_publish_official_version_does_not_mutate_alignment_json_on_disk(tmp_path: Path) -> None:
    sd = SongDir(tmp_path / "Test Artist - Official Parity")
    sd.root.mkdir(parents=True)
    sd.save_meta(SongMeta(artist="Test Artist", title="Official Parity", duration=12.0, source="x"))
    trans_aln = Alignment(
        lines=[
            Line(
                words=[
                    Word(text="Hello", start=1.0, end=1.6),
                    Word(text="(yeah)", start=1.7, end=2.2),
                ]
            )
        ],
        aligner="qwen3",
        stem="vocals.wav",
        strategy="islands",
    )
    off_aln = Alignment(
        lines=[Line(words=[Word(text="Hello", start=1.0, end=1.6)])],
        aligner="qwen3",
        stem="vocals.wav",
        strategy="islands",
    )
    sd.save_alignment(trans_aln)
    (sd.root / "alignment.official.json").write_text(
        off_aln.model_dump_json(indent=2), encoding="utf-8"
    )
    before_bytes = sd.alignment_path.read_bytes()
    before_stat = sd.alignment_path.stat()

    room = build_publishable_room_json(sd, Config())
    after_stat = sd.alignment_path.stat()
    assert sd.alignment_path.read_bytes() == before_bytes
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns
    assert len(room["versions"]["transcribed"]["lines"][0]["words"]) == 2
    assert len(room["versions"]["official"]["lines"][0]["words"]) == 1
    assert alignment_from_room_doc(room, version_key="official").lines[0].text == "Hello"
