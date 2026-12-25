"""Hermetic unit tests for SP-2: Stream-0 (Lead Vocal) Spine Lattice (`stream0_spine_lattice.py`).

All tests construct synthetic `TrackAcousticProfile` and `asr_chunks` fixtures in memory with zero
dependency on local library directories, acoustic caches, or cloud services.
"""

from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass, field

from deepcuts.models import Line, Word
from deepcuts.stream0_spine_lattice import (
    Stream0Config,
    resolve_stream0_lead_spine,
    split_official_streams,
)
from deepcuts.vocal_reconciler import _unicode_discrepancy_token_key

_ALPHABET = "abcdefghijklmnopqrstuvwxyz '"


@dataclass
class SyntheticAcousticProfile:
    """Hermetic in-memory stand-in for `TrackAcousticProfile`."""

    duration: float
    frame_s: float = 0.02
    loud_floor_db: float = -26.0
    breath_floor_db: float = -33.5
    levels_db: list[float] = field(default_factory=list)
    eff_db: list[float] = field(default_factory=list)
    f0_voiced: list[bool] = field(default_factory=list)
    f0_confidence: list[float] = field(default_factory=list)
    f0_midi: list[float] = field(default_factory=list)
    onset_strength: list[float] = field(default_factory=list)
    note_step_st: list[float] = field(default_factory=list)
    word_changepoint_score: list[float] = field(default_factory=list)
    offset_release_score: list[float] = field(default_factory=list)
    sbr_weights: list[float] = field(default_factory=list)
    ctc_char_log_posteriors: dict[str, list[float]] | None = None

    @property
    def num_frames(self) -> int:
        return len(self.eff_db)


def _make_blank_ctc(n_f: int, bg_prob: float = 1e-4) -> dict[str, list[float]]:
    bg_log = math.log(bg_prob)
    ctc = {ch: [bg_log] * n_f for ch in _ALPHABET}
    ctc["|"] = [math.log(0.96)] * n_f
    return ctc


def _paint_word_ctc(
    ctc: dict[str, list[float]],
    word: str,
    t0: float,
    t1: float,
    frame_s: float = 0.02,
    peak_prob: float = 0.92,
) -> None:
    """Paint sequential character posterior peaks across `[t0, t1)` for `word`."""
    chars = [c for c in word.lower() if c.isalpha()]
    if not chars:
        return
    n_f = len(next(iter(ctc.values())))
    fa = max(0, min(n_f - 1, int(round(t0 / frame_s))))
    fb = max(fa + 1, min(n_f, int(round(t1 / frame_s))))
    span = max(1, fb - fa)
    hi_log = math.log(peak_prob)
    blank_low = math.log(max(1e-4, 1.0 - peak_prob))
    for idx, ch in enumerate(chars):
        f_start = fa + int((idx * span) / len(chars))
        f_end = fa + max(int(((idx + 1) * span) / len(chars)), (idx * span) // len(chars) + 1)
        f_start = min(n_f - 1, f_start)
        f_end = min(n_f, max(f_start + 1, f_end))
        for f in range(f_start, f_end):
            ctc[ch][f] = hi_log
            ctc["|"][f] = blank_low


def _make_base_profile(duration: float = 12.0, frame_s: float = 0.02) -> SyntheticAcousticProfile:
    n_f = int(round(duration / frame_s))
    eff = [-18.0] * n_f
    # Ensure realistic 95th percentile (-14 dB -> loud_fl = -27.5, breath_fl = -35.0)
    for f in range(0, min(n_f, max(10, n_f // 10))):
        eff[f] = -14.0
    return SyntheticAcousticProfile(
        duration=duration,
        frame_s=frame_s,
        levels_db=list(eff),
        eff_db=eff,
        f0_voiced=[True] * n_f,
        f0_confidence=[0.90] * n_f,
        f0_midi=[62.0] * n_f,
        onset_strength=[0.04] * n_f,
        note_step_st=[0.0] * n_f,
        word_changepoint_score=[0.1] * n_f,
        offset_release_score=[0.05] * n_f,
        sbr_weights=[0.85] * n_f,
        ctc_char_log_posteriors=_make_blank_ctc(n_f),
    )


def _assert_valid_word_intervals(lines: list[Line], max_dur: float) -> None:
    prev_end = 0.0
    for ln in lines:
        for w in ln.words:
            assert w.start is not None and w.end is not None
            ws, we = float(w.start), float(w.end)
            assert math.isfinite(ws) and math.isfinite(we)
            assert we > ws
            assert ws >= prev_end - 1e-6
            assert we <= max_dur + 0.5
            prev_end = we


# =============================================================================
# 1. Stream De-Serialization (`split_official_streams`)
# =============================================================================


def test_split_official_streams_preserves_formatting_and_cross_line_parens() -> None:
    mixed_line = Line(
        words=[
            Word(text="Table", start=1.0, end=1.4, role="lead", audio_route="sing"),
            Word(text="by", start=1.4, end=1.6, role="lead", audio_route="sing"),
            Word(text="the", start=1.6, end=1.8, role="lead", audio_route="sing"),
            Word(text="door,", start=1.8, end=2.3, role="lead", audio_route="sing"),
            Word(text="(table", start=2.5, end=2.9),
            Word(text="by", start=2.9, end=3.1),
            Word(text="the", start=3.1, end=3.3),
            Word(text="door!)", start=3.3, end=3.8),
        ],
        anchor=1.0,
        role="mixed",
        singer="A",
    )
    # Cross-line parenthetical counter-vocal split across two cards
    card_a = Line(
        words=[
            Word(text="Hold", start=4.0, end=4.4),
            Word(text="(Hold-", start=4.5, end=4.9),
        ],
        anchor=4.0,
    )
    card_b = Line(
        words=[
            Word(text="-ing", start=4.9, end=5.3),
            Word(text="tight)", start=5.3, end=5.8),
            Word(text="now.", start=5.9, end=6.4),
        ],
        anchor=4.9,
    )
    lane_tagged = Line(
        words=[
            Word(text="Stay", start=7.0, end=7.5),
            Word(text="here", start=7.5, end=8.0, acoustic_lane=1),
            Word(text="tonight", start=8.0, end=8.6, role="backing", audio_route="keep"),
        ],
        anchor=7.0,
    )

    split_res = split_official_streams([mixed_line, card_a, card_b, lane_tagged])
    s0_lines, s1_lines = split_res
    assert len(split_res) == 2
    assert split_res[0] == s0_lines
    assert split_res[1] == s1_lines

    s0_texts = [w.text for ln in s0_lines for w in ln.words]
    s1_texts = [w.text for ln in s1_lines for w in ln.words]
    assert s0_texts == ["Table", "by", "the", "door,", "Hold", "now.", "Stay"]
    assert s1_texts == [
        "(table",
        "by",
        "the",
        "door!)",
        "(Hold-",
        "-ing",
        "tight)",
        "here",
        "tonight",
    ]
    assert s0_lines[0].words[3].audio_route == "sing"
    assert s0_lines[0].singer == "A"
    assert s1_lines[-1].words[-1].audio_route == "keep"

    # Card-split invariance: merging card_a + card_b yields identical flattened S0 & S1 token streams
    merged_ab = Line(words=list(card_a.words) + list(card_b.words), anchor=4.0)
    s0_m, s1_m = split_official_streams([mixed_line, merged_ab, lane_tagged])
    assert [w.text for ln in s0_m for w in ln.words] == s0_texts
    assert [w.text for ln in s1_m for w in ln.words] == s1_texts


# =============================================================================
# 2. 3-Clause Conjunctive Articulatory Falsification Referee
# =============================================================================


def test_three_clause_referee_blocks_mean_ctc_llr_traps() -> None:
    prof = _make_base_profile(duration=14.0)
    assert prof.ctc_char_log_posteriors is not None
    ctc = prof.ctc_char_log_posteriors

    # Line 0 Trap A: "leave your" -> "the" (<= 120ms weak clitic across fricative join)
    # Line 1 Trap B: "let go now" -> "let come now" (/g~k/ homorganic + missing nasal 'm' killed by min)
    # Line 2 Trap C: "Mr. Smith stays" -> "My Smith stays" (vowel-less abbreviation)
    # Line 3 Trap D: "going to stay" -> "gonna stay" & "all eyes here" -> "all lies here"
    lines = [
        Line(
            words=[
                Word(text="Please", start=1.00, end=1.40),
                Word(text="leave", start=1.40, end=1.80),
                Word(text="your", start=1.80, end=1.90),
                Word(text="keys", start=1.90, end=2.40),
            ],
            anchor=1.00,
        ),
        Line(
            words=[
                Word(text="Just", start=3.00, end=3.40),
                Word(text="go", start=3.42, end=3.82),
                Word(text="home", start=3.84, end=4.30),
            ],
            anchor=3.00,
        ),
        Line(
            words=[
                Word(text="Dear", start=5.00, end=5.40),
                Word(text="Mr.", start=5.58, end=5.92),
                Word(text="Jones", start=5.94, end=6.40),
            ],
            anchor=5.00,
        ),
        Line(
            words=[
                Word(text="We", start=7.00, end=7.30),
                Word(text="going", start=7.30, end=7.60),
                Word(text="to", start=7.60, end=7.80),
                Word(text="see", start=7.80, end=8.10),
                Word(text="all", start=8.10, end=8.50),
                Word(text="eyes", start=8.51, end=8.95),
                Word(text="shine", start=8.96, end=9.50),
            ],
            anchor=7.00,
        ),
    ]

    # Paint strong CTC for ASR trap tokens ("the" at 1.80..1.90; "c"+"o"+"e" WITHOUT 'm' at 3.42..3.82!)
    _paint_word_ctc(ctc, "please", 1.00, 1.40)
    _paint_word_ctc(ctc, "leave", 1.40, 1.80)
    _paint_word_ctc(ctc, "the", 1.80, 1.90, peak_prob=0.95)
    _paint_word_ctc(ctc, "keys", 1.90, 2.40)

    _paint_word_ctc(ctc, "just", 3.00, 3.40)
    _paint_word_ctc(
        ctc, "coe", 3.42, 3.82, peak_prob=0.97
    )  # High mean LLR for "come", but 'm' = 1e-4!
    _paint_word_ctc(ctc, "home", 3.84, 4.30)

    _paint_word_ctc(ctc, "dear", 5.00, 5.40)
    _paint_word_ctc(ctc, "my", 5.58, 5.92, peak_prob=0.96)
    _paint_word_ctc(ctc, "jones", 5.94, 6.40)

    _paint_word_ctc(ctc, "we", 7.00, 7.30)
    _paint_word_ctc(ctc, "gonna", 7.30, 7.80, peak_prob=0.96)
    _paint_word_ctc(ctc, "see", 7.80, 8.10)
    _paint_word_ctc(ctc, "all", 8.10, 8.51, peak_prob=0.96)  # liaison 'l' right at boundary
    _paint_word_ctc(ctc, "ies", 8.51, 8.95, peak_prob=0.95)
    _paint_word_ctc(ctc, "shine", 8.96, 9.50)

    asr_chunks = [
        {"text": "Please", "start": 1.00, "end": 1.40},
        {"text": "leave", "start": 1.40, "end": 1.80},
        {"text": "the", "start": 1.80, "end": 1.90},
        {"text": "keys", "start": 1.90, "end": 2.40},
        {"text": "Just", "start": 3.00, "end": 3.40},
        {"text": "come", "start": 3.42, "end": 3.82},
        {"text": "home", "start": 3.84, "end": 4.30},
        {"text": "Dear", "start": 5.00, "end": 5.40},
        {"text": "My", "start": 5.58, "end": 5.92},
        {"text": "Jones", "start": 5.94, "end": 6.40},
        {"text": "We", "start": 7.00, "end": 7.30},
        {"text": "gonna", "start": 7.30, "end": 7.80},
        {"text": "see", "start": 7.80, "end": 8.10},
        {"text": "all", "start": 8.10, "end": 8.50},
        {"text": "lies", "start": 8.51, "end": 8.95},
        {"text": "shine", "start": 8.96, "end": 9.50},
    ]

    res = resolve_stream0_lead_spine(lines, prof, asr_chunks)
    assert res.edits == ()
    assert [[w.text for w in ln.words] for ln in res.lines] == [
        ["Please", "leave", "your", "keys"],
        ["Just", "go", "home"],
        ["Dear", "Mr.", "Jones"],
        ["We", "going", "to", "see", "all", "eyes", "shine"],
    ]


def test_three_clause_referee_fires_on_falsified_mondegreens() -> None:
    prof = _make_base_profile(duration=14.0)
    assert prof.ctc_char_log_posteriors is not None
    ctc = prof.ctc_char_log_posteriors

    # 1. Zero-bleed interior substitution: "as [salad,] leaves" -> "as [the,] leaves"
    #    (Neighbors "as" and "leaves" contain 'a', 's', 'l', 'e', 'a', 'v', 's' right outside [1.40, 1.62]!)
    # 2. 2-word content -> clitic prefix substitution: "[I love] real life" -> "[In a] real life"
    # 3. Ungrammatical clitic before bare finite verb: "boy, [I'm] know" -> "boy, [I] know"
    # 4. Post-pause isolated clitic: "help, [240ms pause] [it's] all" -> "[you're] all"
    lines = [
        Line(
            words=[
                Word(text=" cold", start=1.00, end=1.20),
                Word(text="as", start=1.20, end=1.40),
                Word(text="salad,", start=1.40, end=1.62),
                Word(text="leaves", start=1.62, end=2.10),
            ],
            anchor=1.00,
        ),
        Line(
            words=[
                Word(text="I", start=3.00, end=3.20),
                Word(text="love", start=3.20, end=3.52),
                Word(text="real", start=3.54, end=3.95),
                Word(text="life", start=3.95, end=4.40),
            ],
            anchor=3.00,
        ),
        Line(
            words=[
                Word(text="Boy,", start=5.00, end=5.40),
                Word(text="I'm", start=5.42, end=5.68),
                Word(text="know", start=5.70, end=6.15),
            ],
            anchor=5.00,
        ),
        Line(
            words=[
                Word(text="Help,", start=7.00, end=7.40),
                Word(text="it's", start=7.66, end=8.02),
                Word(text="gone", start=8.04, end=8.50),
            ],
            anchor=7.00,
        ),
    ]

    _paint_word_ctc(ctc, "cold", 1.00, 1.20)
    _paint_word_ctc(ctc, "as", 1.20, 1.40)
    _paint_word_ctc(ctc, "the", 1.42, 1.60, peak_prob=0.95)
    _paint_word_ctc(ctc, "leaves", 1.62, 2.10)

    _paint_word_ctc(ctc, "in", 3.00, 3.26, peak_prob=0.95)
    _paint_word_ctc(ctc, "a", 3.26, 3.50, peak_prob=0.95)
    _paint_word_ctc(ctc, "real", 3.54, 3.95)
    _paint_word_ctc(ctc, "life", 3.95, 4.40)

    _paint_word_ctc(ctc, "boy", 5.00, 5.40)
    _paint_word_ctc(ctc, "i", 5.42, 5.68, peak_prob=0.95)
    _paint_word_ctc(ctc, "know", 5.70, 6.15)

    _paint_word_ctc(ctc, "help", 7.00, 7.40)
    _paint_word_ctc(ctc, "youre", 7.66, 8.02, peak_prob=0.95)
    _paint_word_ctc(ctc, "gone", 8.04, 8.50)

    asr_chunks = [
        {"text": "cold", "start": 1.00, "end": 1.20},
        {"text": "as", "start": 1.20, "end": 1.40},
        {"text": "the", "start": 1.40, "end": 1.62},
        {"text": "leaves", "start": 1.62, "end": 2.10},
        {"text": "in", "start": 3.00, "end": 3.26},
        {"text": "a", "start": 3.26, "end": 3.52},
        {"text": "real", "start": 3.54, "end": 3.95},
        {"text": "life", "start": 3.95, "end": 4.40},
        {"text": "Boy", "start": 5.00, "end": 5.40},
        {"text": "I", "start": 5.42, "end": 5.68},
        {"text": "know", "start": 5.70, "end": 6.15},
        {"text": "Help", "start": 7.00, "end": 7.40},
        {"text": "you're", "start": 7.66, "end": 8.02},
        {"text": "gone", "start": 8.04, "end": 8.50},
    ]

    res = resolve_stream0_lead_spine(lines, prof, asr_chunks)
    assert len(res.edits) == 4
    assert [w.text.strip() for w in res.lines[0].words] == ["cold", "as", "the,", "leaves"]
    assert [w.text for w in res.lines[1].words] == ["In", "a", "real", "life"]
    assert [w.text for w in res.lines[2].words] == ["Boy,", "I", "know"]
    assert [w.text for w in res.lines[3].words] == ["Help,", "you're", "gone"]
    _assert_valid_word_intervals(res.lines, prof.duration)


# =============================================================================
# 3. `w_off^k` (`k = 0` & `k >= 2`) Realization Multiplicity Loops
# =============================================================================


def test_realization_multiplicity_k0_interior_and_phantom_trailing_elision() -> None:
    prof = _make_base_profile(duration=16.0)
    assert prof.ctc_char_log_posteriors is not None
    ctc = prof.ctc_char_log_posteriors
    n_f = prof.num_frames

    # Silence out `[8.2s .. 16.0s]` completely so trailing phantom chorus line L2 has zero vocal support
    for f in range(int(8.2 / prof.frame_s), n_f):
        prof.eff_db[f] = -65.0
        prof.levels_db[f] = -65.0
        prof.f0_voiced[f] = False
        prof.f0_confidence[f] = 0.0

    lines = [
        Line(
            words=[
                Word(text="Here's", start=1.00, end=1.40),
                Word(text="to", start=1.40, end=1.78),
                Word(text="a", start=1.78, end=1.86),
                Word(text="long", start=1.86, end=2.35),
                Word(text="life.", start=2.35, end=2.85),
            ],
            anchor=1.00,
        ),
        Line(
            words=[
                Word(text="No", start=4.50, end=5.10),
                Word(text="dreamer", start=5.10, end=7.80),
            ],
            anchor=4.50,
        ),
        Line(
            words=[
                Word(text="No", start=10.00, end=10.60),
                Word(text="dreamer", start=10.60, end=12.80),
            ],
            anchor=10.00,
        ),
    ]

    _paint_word_ctc(ctc, "heres", 1.00, 1.40)
    _paint_word_ctc(ctc, "to", 1.40, 1.72)
    # Zero 'a' CTC and zero onset re-attack at [1.74..1.86]
    _paint_word_ctc(ctc, "long", 1.88, 2.35)
    _paint_word_ctc(ctc, "life", 2.35, 2.85)
    _paint_word_ctc(ctc, "no", 4.50, 5.10)
    _paint_word_ctc(ctc, "dreamer", 5.10, 7.80)

    asr_chunks = [
        {"text": "Here's", "start": 1.00, "end": 1.40},
        {"text": "to", "start": 1.40, "end": 1.78},
        {"text": "long", "start": 1.80, "end": 2.35},
        {"text": "life", "start": 2.35, "end": 2.85},
        {"text": "No", "start": 4.50, "end": 5.10},
        {"text": "dreamer", "start": 5.10, "end": 7.80},
    ]

    res = resolve_stream0_lead_spine(lines, prof, asr_chunks)
    assert len(res.lines) == 2
    assert [w.text for w in res.lines[0].words] == ["Here's", "to", "long", "life."]
    assert [w.text for w in res.lines[1].words] == ["No", "dreamer"]
    reasons = {p.reason for p in res.elided_provenance}
    assert reasons == {"interior_function_elision", "phantom_trailing_fadeout"}

    # Counter-test: if the trailing line has quiet above-breath singing (even without ASR!), it MUST be preserved
    prof_quiet_outro = dataclasses.replace(
        prof, eff_db=list(prof.eff_db), f0_voiced=list(prof.f0_voiced)
    )
    for f in range(int(10.1 / prof.frame_s), int(11.6 / prof.frame_s)):
        prof_quiet_outro.eff_db[f] = -31.0  # Above breath_fl (-35.0) + 1.5, below loud_fl (-27.5)!
        prof_quiet_outro.f0_voiced[f] = True
    res_preserved = resolve_stream0_lead_spine(lines, prof_quiet_outro, asr_chunks)
    assert len(res_preserved.lines) == 3


def test_realization_multiplicity_k_ge_2_refractory_pulses_and_trailing_vocable() -> None:
    prof = _make_base_profile(duration=14.0)
    assert prof.ctc_char_log_posteriors is not None
    ctc = prof.ctc_char_log_posteriors
    fs = prof.frame_s
    n_f = prof.num_frames

    # Background quiet floor on [0.8 .. 4.0s], then paint 7 discrete refractory (>= 0.32s) 'Ch-' bursts
    for f in range(int(0.8 / fs), int(4.0 / fs)):
        prof.eff_db[f] = -42.0
        prof.onset_strength[f] = 0.02
    burst_times = [1.00, 1.34, 1.68, 2.02, 2.36, 2.70, 3.04]
    for bt in burst_times:
        bf = int(round(bt / fs))
        for df in range(0, 7):
            if bf + df < n_f:
                prof.eff_db[bf + df] = -14.0
        prof.onset_strength[bf] = 0.85
        prof.word_changepoint_score[bf] = 4.0
        ctc["c"][bf] = math.log(0.92)
        ctc["h"][min(n_f - 1, bf + 1)] = math.log(0.90)
        ctc["|"][bf] = math.log(0.04)

    # Line 1: "Here's to you, ooh" at [5.0..7.2], breath canyon [7.24..7.56], re-articulated 1.4s voiced hold [7.60..9.00]
    for f in range(int(7.24 / fs), int(7.56 / fs)):
        prof.eff_db[f] = -48.0
        prof.f0_voiced[f] = False
        prof.f0_confidence[f] = 0.0
    re_f = int(round(7.60 / fs))
    prof.onset_strength[re_f] = 0.55
    for f in range(re_f, int(round(9.00 / fs))):
        prof.eff_db[f] = -14.5
        prof.f0_voiced[f] = True
        prof.f0_confidence[f] = 0.94
        prof.sbr_weights[f] = 0.88
    for f in range(int(round(9.02 / fs)), int(round(10.50 / fs))):
        prof.eff_db[f] = -45.0
        prof.f0_voiced[f] = False

    lines = [
        Line(
            words=[
                Word(text="Ch-", start=1.30, end=1.55),
                Word(text="ch-", start=1.65, end=1.90),
                Word(text="ch-", start=2.00, end=2.25),
                Word(text="ch-", start=2.35, end=2.60),
                Word(text="ch-", start=2.70, end=3.10),
            ],
            anchor=1.30,
        ),
        Line(
            words=[
                Word(text="Here's", start=5.00, end=5.40),
                Word(text="to", start=5.40, end=5.70),
                Word(text="you,", start=5.70, end=6.30),
                Word(text="ooh", start=6.30, end=7.20),
            ],
            anchor=5.00,
        ),
        Line(
            words=[Word(text="End", start=11.00, end=11.60)],
            anchor=11.00,
        ),
    ]
    # Even when ASR corrupts "Ch-" into "Chit,", Official orthography MUST be preserved!
    asr_chunks = [
        {"text": "Chit,", "start": 1.00, "end": 1.25},
        {"text": "chit,", "start": 1.34, "end": 1.60},
        {"text": "Here's", "start": 5.00, "end": 5.40},
        {"text": "to", "start": 5.40, "end": 5.70},
        {"text": "you", "start": 5.70, "end": 6.30},
        {"text": "End", "start": 11.00, "end": 11.60},
    ]

    res = resolve_stream0_lead_spine(lines, prof, asr_chunks)
    assert [w.text for w in res.lines[0].words] == ["Ch-", "ch-", "ch-", "ch-", "ch-", "ch-", "ch-"]
    assert [w.text for w in res.lines[1].words] == ["Here's", "to", "you,", "ooh,", "ooh"]
    _assert_valid_word_intervals(res.lines, prof.duration)


# =============================================================================
# 4. Upstream Lead Vocable Bridge Recovery & Invariance Suite
# =============================================================================


def test_upstream_vocable_bridge_recovery_and_backing_or_pad_rejection() -> None:
    prof = _make_base_profile(duration=18.0)
    back_prof = _make_base_profile(duration=18.0)
    fs = prof.frame_s
    n_f = prof.num_frames

    # Silence gap [2.2 .. 15.0s] initially on both stems
    for f in range(int(2.2 / fs), int(15.0 / fs)):
        prof.eff_db[f] = -52.0
        prof.levels_db[f] = -52.0
        prof.f0_voiced[f] = False
        prof.f0_confidence[f] = 0.0
        back_prof.eff_db[f] = -55.0
        back_prof.levels_db[f] = -55.0

    # Paint two foreground-lead voiced-vowel phrases [4.0..5.8s] and [6.6..8.4s] (lead = -14 dB, back = -38 dB)
    # Also ensure non-gap backing frames sit slightly quieter (-24 dB) than lead (-14..-18 dB) as on healthy 3-stem tracks
    for f in range(n_f):
        if back_prof.levels_db[f] > -30.0:
            back_prof.levels_db[f] = -24.0
            back_prof.eff_db[f] = -24.0
    assert prof.ctc_char_log_posteriors is not None
    for p0, p1 in [(4.0, 5.8), (6.6, 8.4)]:
        _paint_word_ctc(prof.ctc_char_log_posteriors, "ah", p0, p1, peak_prob=0.88)
        for f in range(int(p0 / fs), int(p1 / fs)):
            prof.eff_db[f] = -14.0
            prof.levels_db[f] = -14.0
            prof.f0_voiced[f] = True
            prof.f0_confidence[f] = 0.93
            back_prof.eff_db[f] = -38.0
            back_prof.levels_db[f] = -38.0
        # Mid-phrase pulse dip + re-onset so each phrase segments cleanly into "Ah, ah"
        mid_f = int((0.5 * (p0 + p1)) / fs)
        prof.onset_strength[mid_f] = 0.70
        prof.word_changepoint_score[mid_f] = 3.5

    lines = [
        Line(
            words=[
                Word(text="First", start=1.00, end=1.50),
                Word(text="verse", start=1.50, end=2.10),
            ],
            anchor=1.00,
        ),
        Line(
            words=[
                Word(text="Next", start=15.20, end=15.70),
                Word(text="verse", start=15.70, end=16.30),
            ],
            anchor=15.20,
        ),
    ]
    asr_chunks = [
        {"text": "First", "start": 1.00, "end": 1.50},
        {"text": "verse", "start": 1.50, "end": 2.10},
        {"text": "Next", "start": 15.20, "end": 15.70},
        {"text": "verse", "start": 15.70, "end": 16.30},
    ]

    res = resolve_stream0_lead_spine(lines, prof, asr_chunks, backing_prof=back_prof)
    assert len(res.lines) == 4
    assert any(ed.kind == "vocable_bridge_insertion" for ed in res.edits)
    _assert_valid_word_intervals(res.lines, prof.duration)

    # Counter-test 1: Backing-dominated harmony pad (lead - backing = +1.0 dB < 5.0 dB) MUST be rejected
    loud_back = dataclasses.replace(back_prof, levels_db=[-15.0] * n_f, eff_db=[-15.0] * n_f)
    res_back_pad = resolve_stream0_lead_spine(lines, prof, asr_chunks, backing_prof=loud_back)
    assert len(res_back_pad.lines) == 2

    # Counter-test 2: Single pre-onset vocal/synth pad swelling continuously into `Next` (< 0.42s post-breath) MUST be rejected
    pad_prof = dataclasses.replace(
        prof,
        eff_db=list(prof.eff_db),
        levels_db=list(prof.levels_db),
        f0_voiced=list(prof.f0_voiced),
        f0_confidence=list(prof.f0_confidence),
    )
    for f in range(int(2.2 / fs), int(15.2 / fs)):
        pad_prof.eff_db[f] = -52.0
        pad_prof.levels_db[f] = -52.0
        pad_prof.f0_voiced[f] = False
        pad_prof.f0_confidence[f] = 0.0
    for f in range(int(13.2 / fs), int(15.05 / fs)):  # Ends at 15.05s -> only 0.15s before 15.20s!
        pad_prof.eff_db[f] = -14.0
        pad_prof.levels_db[f] = -14.0
        pad_prof.f0_voiced[f] = True
        pad_prof.f0_confidence[f] = 0.92
    res_swell_pad = resolve_stream0_lead_spine(lines, pad_prof, asr_chunks, backing_prof=back_prof)
    assert len(res_swell_pad.lines) == 2


def test_gain_12db_stale_floor_editorial_and_untimed_lrc_invariances() -> None:
    prof = _make_base_profile(duration=16.0)
    back_prof = _make_base_profile(duration=16.0)
    assert prof.ctc_char_log_posteriors is not None
    ctc = prof.ctc_char_log_posteriors
    fs = prof.frame_s

    # Include both an in-line 3-clause substitution AND a 2-phrase vocable bridge
    _paint_word_ctc(ctc, "cold", 1.00, 1.30)
    _paint_word_ctc(ctc, "as", 1.30, 1.55)
    _paint_word_ctc(ctc, "the", 1.56, 1.82, peak_prob=0.95)
    _paint_word_ctc(ctc, "leaves", 1.84, 2.30)
    _paint_word_ctc(ctc, "end", 13.00, 13.50)
    _paint_word_ctc(ctc, "line", 13.50, 14.10)

    for f in range(prof.num_frames):
        if back_prof.levels_db[f] > -30.0:
            back_prof.levels_db[f] = -24.0
            back_prof.eff_db[f] = -24.0
    for f in range(int(2.4 / fs), int(12.8 / fs)):
        prof.eff_db[f] = -52.0
        prof.levels_db[f] = -52.0
        prof.f0_voiced[f] = False
        prof.f0_confidence[f] = 0.0
        back_prof.eff_db[f] = -55.0
        back_prof.levels_db[f] = -55.0
    for p0, p1 in [(4.2, 6.0), (7.0, 8.8)]:
        _paint_word_ctc(ctc, "ah", p0, p1, peak_prob=0.88)
        for f in range(int(p0 / fs), int(p1 / fs)):
            prof.eff_db[f] = -14.0
            prof.levels_db[f] = -14.0
            prof.f0_voiced[f] = True
            prof.f0_confidence[f] = 0.92
            back_prof.eff_db[f] = -36.0
            back_prof.levels_db[f] = -36.0

    # Untimed LRC input (start=None, end=None, only Line.anchor!)
    untimed_lines = [
        Line(
            words=[Word(text="Cold"), Word(text="as"), Word(text="salad"), Word(text="leaves")],
            anchor=1.00,
        ),
        Line(
            words=[Word(text="End"), Word(text="line")],
            anchor=13.00,
        ),
    ]
    asr_chunks = [
        {"text": "Cold", "start": 1.00, "end": 1.30},
        {"text": "as", "start": 1.30, "end": 1.55},
        {"text": "the", "start": 1.55, "end": 1.83},
        {"text": "leaves", "start": 1.84, "end": 2.30},
        {"text": "End", "start": 13.00, "end": 13.50},
        {"text": "line", "start": 13.50, "end": 14.10},
    ]

    res0 = resolve_stream0_lead_spine(untimed_lines, prof, asr_chunks, backing_prof=back_prof)
    _assert_valid_word_intervals(res0.lines, prof.duration)
    sig0 = [
        [(_unicode_discrepancy_token_key(w.text), w.start, w.end) for w in ln.words]
        for ln in res0.lines
    ]
    assert sig0[0][2][0] == "the"
    assert len(res0.lines) == 4

    # +/- 12 dB shift WITH STALE loud_floor_db / breath_floor_db left intentionally unshifted!
    for g_db in (+12.0, -12.0):
        p_g = dataclasses.replace(
            prof,
            levels_db=[x + g_db for x in prof.levels_db],
            eff_db=[x + g_db for x in prof.eff_db],
        )
        bp_g = dataclasses.replace(
            back_prof,
            levels_db=[x + g_db for x in back_prof.levels_db],
            eff_db=[x + g_db for x in back_prof.eff_db],
        )
        res_g = resolve_stream0_lead_spine(untimed_lines, p_g, asr_chunks, backing_prof=bp_g)
        sig_g = [
            [(_unicode_discrepancy_token_key(w.text), w.start, w.end) for w in ln.words]
            for ln in res_g.lines
        ]
        assert sig_g == sig0

    # Editorial wrapper, role, audio_route, and singer permutation invariance
    rng = random.Random(7)
    perm_lines = []
    for ln in untimed_lines:
        p_words = [
            w.model_copy(
                update={
                    "text": f"“({w.text},)”",
                    "role": rng.choice([None, "lead", "backing"]),
                    "audio_route": rng.choice([None, "auto", "sing", "keep"]),
                }
            )
            for w in ln.words
        ]
        perm_lines.append(
            ln.model_copy(
                update={
                    "words": p_words,
                    "role": rng.choice([None, "lead", "backing", "mixed"]),
                    "audio_route": rng.choice([None, "auto", "sing", "keep"]),
                    "singer": rng.choice([None, "A", "B"]),
                }
            )
        )
    res_perm = resolve_stream0_lead_spine(
        perm_lines,
        prof,
        asr_chunks,
        backing_prof=back_prof,
        cfg=Stream0Config(split_streams=False),
    )
    sig_perm = [
        [(_unicode_discrepancy_token_key(w.text), w.start, w.end) for w in ln.words]
        for ln in res_perm.lines
    ]
    assert sig_perm == sig0

    # NaN / Inf / ragged auxiliary array resilience
    ragged_prof = dataclasses.replace(
        prof,
        eff_db=[float("nan"), float("inf"), float("-inf")] + prof.eff_db[3:],
        onset_strength=prof.onset_strength[:10],
        f0_confidence=[],
    )
    res_ragged = resolve_stream0_lead_spine(
        untimed_lines, ragged_prof, asr_chunks, backing_prof=back_prof
    )
    _assert_valid_word_intervals(res_ragged.lines, prof.duration)


def test_vocable_bridge_vetoes_displaced_cold_line_fake_gap() -> None:
    """When `cold` alignment squashes an existing lyric line >3.5s early, creating a fake wide gap
    where the singer actually sings that displaced line (confirmed by global DP-LCS `asr_chunks`),
    `_recover_upstream_vocable_bridges` must strictly veto the fake gap (`0` false insertions).
    """
    prof = _make_base_profile(duration=18.0)
    back_prof = _make_base_profile(duration=18.0)
    assert prof.ctc_char_log_posteriors is not None
    ctc = prof.ctc_char_log_posteriors
    fs = prof.frame_s
    n_f = prof.num_frames

    for f in range(n_f):
        if back_prof.levels_db[f] > -30.0:
            back_prof.levels_db[f] = -24.0
            back_prof.eff_db[f] = -24.0
    for f in range(int(2.6 / fs), int(15.0 / fs)):
        prof.eff_db[f] = -52.0
        prof.levels_db[f] = -52.0
        prof.f0_voiced[f] = False
        prof.f0_confidence[f] = 0.0
        back_prof.eff_db[f] = -55.0
        back_prof.levels_db[f] = -55.0

    # Paint two foreground-lead voiced islands at [4.2..6.0s] and [11.2..13.0s] inside fake gap [2.50..15.20s]
    for p0, p1 in [(4.2, 6.0), (11.2, 13.0)]:
        _paint_word_ctc(ctc, "ah", p0, p1, peak_prob=0.88)
        for f in range(int(p0 / fs), int(p1 / fs)):
            prof.eff_db[f] = -14.0
            prof.levels_db[f] = -14.0
            prof.f0_voiced[f] = True
            prof.f0_confidence[f] = 0.93
            back_prof.eff_db[f] = -38.0
            back_prof.levels_db[f] = -38.0
        mid_f = int((0.5 * (p0 + p1)) / fs)
        prof.onset_strength[mid_f] = 0.70
        prof.word_changepoint_score[mid_f] = 3.5

    # Line 1 ("think you can do wrong") was squashed early to [1.80..2.50s] in `cold`,
    # whereas in actual audio (`asr_chunks`) it is sung at [7.40..9.60s] inside [2.50..15.20s]!
    cold_lines = [
        Line(
            words=[
                Word(text="First", start=1.00, end=1.40),
                Word(text="verse", start=1.40, end=1.78),
            ],
        ),
        Line(
            words=[
                Word(text="think", start=1.80, end=1.94),
                Word(text="you", start=1.94, end=2.06),
                Word(text="can", start=2.06, end=2.20),
                Word(text="do", start=2.20, end=2.34),
                Word(text="wrong", start=2.34, end=2.50),
            ],
        ),
        Line(
            words=[
                Word(text="Next", start=15.20, end=15.70),
                Word(text="verse", start=15.70, end=16.30),
            ],
        ),
    ]
    asr_chunks = [
        {"text": "First", "start": 1.00, "end": 1.40},
        {"text": "verse", "start": 1.40, "end": 1.78},
        {"text": "think", "start": 7.40, "end": 7.80},
        {"text": "you", "start": 7.80, "end": 8.15},
        {"text": "can", "start": 8.15, "end": 8.55},
        {"text": "do", "start": 8.55, "end": 8.95},
        {"text": "wrong", "start": 8.95, "end": 9.60},
        {"text": "Next", "start": 15.20, "end": 15.70},
        {"text": "verse", "start": 15.70, "end": 16.30},
    ]

    res = resolve_stream0_lead_spine(cold_lines, prof, asr_chunks, backing_prof=back_prof)
    assert res.edits == ()
    assert len(res.lines) == 3


def test_vocable_bridge_respects_occupied_s1_spans_and_rejects_single_pulse_sigh() -> None:
    """Timed `kept_s1` parenthetical spans stripped by `split_official_streams` must remain occupied
    boundaries when finding uncovered Stream-0 gaps, and isolated single-island 1-pulse (`k == 1`)
    sighs must never be admitted as vocable bridges.
    """
    prof = _make_base_profile(duration=18.0)
    back_prof = _make_base_profile(duration=18.0)
    assert prof.ctc_char_log_posteriors is not None
    ctc = prof.ctc_char_log_posteriors
    fs = prof.frame_s
    n_f = prof.num_frames

    for f in range(n_f):
        if back_prof.levels_db[f] > -30.0:
            back_prof.levels_db[f] = -24.0
            back_prof.eff_db[f] = -24.0
    for f in range(int(2.2 / fs), int(15.0 / fs)):
        prof.eff_db[f] = -52.0
        prof.levels_db[f] = -52.0
        prof.f0_voiced[f] = False
        prof.f0_confidence[f] = 0.0
        back_prof.eff_db[f] = -55.0
        back_prof.levels_db[f] = -55.0

    # 1. Paint an isolated 1-pulse (`multiplicity_k == 1`, flat hold with zero re-onset) vocal sigh at [2.80..4.35s]
    _paint_word_ctc(ctc, "ah", 2.80, 4.35, peak_prob=0.88)
    for f in range(int(2.80 / fs), int(4.35 / fs)):
        prof.eff_db[f] = -14.0
        prof.levels_db[f] = -14.0
        prof.f0_voiced[f] = True
        prof.f0_confidence[f] = 0.92
        prof.onset_strength[f] = 0.02
        prof.word_changepoint_score[f] = 0.05
        back_prof.eff_db[f] = -38.0
        back_prof.levels_db[f] = -38.0

    # 2. Paint multi-phrase vocal energy at [6.2..8.0s] & [9.0..10.8s] INSIDE the occupied `kept_s1` span [5.50..13.80s]
    for p0, p1 in [(6.2, 8.0), (9.0, 10.8)]:
        _paint_word_ctc(ctc, "ah", p0, p1, peak_prob=0.88)
        for f in range(int(p0 / fs), int(p1 / fs)):
            prof.eff_db[f] = -14.0
            prof.levels_db[f] = -14.0
            prof.f0_voiced[f] = True
            prof.f0_confidence[f] = 0.93
            back_prof.eff_db[f] = -38.0
            back_prof.levels_db[f] = -38.0
        mid_f = int((0.5 * (p0 + p1)) / fs)
        prof.onset_strength[mid_f] = 0.70
        prof.word_changepoint_score[mid_f] = 3.5

    lines = [
        Line(
            words=[
                Word(text="First", start=1.00, end=1.50),
                Word(text="verse", start=1.50, end=2.10),
            ],
            anchor=1.00,
        ),
        Line(
            words=[
                Word(text="(Yeah,", start=5.50, end=6.50),
                Word(text="baby", start=6.50, end=8.20),
            ],
            anchor=5.50,
        ),
        Line(
            words=[
                Word(text="oh", start=9.00, end=10.80),
                Word(text="baby)", start=10.80, end=13.80),
            ],
            anchor=9.00,
        ),
        Line(
            words=[
                Word(text="Next", start=15.20, end=15.70),
                Word(text="verse", start=15.70, end=16.30),
            ],
            anchor=15.20,
        ),
    ]
    asr_chunks = [
        {"text": "First", "start": 1.00, "end": 1.50},
        {"text": "verse", "start": 1.50, "end": 2.10},
        {"text": "Next", "start": 15.20, "end": 15.70},
        {"text": "verse", "start": 15.70, "end": 16.30},
    ]

    res = resolve_stream0_lead_spine(lines, prof, asr_chunks, backing_prof=back_prof)
    assert res.edits == ()
    assert len(res.lines) == 2
    assert len(res.stream1_lines) == 2
