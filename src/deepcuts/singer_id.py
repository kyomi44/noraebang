"""Who sings each line, from voice fingerprints (`voiceprint.py`). Pure numpy: no files, no audio.

Three situations:

* **Known singers.** A person confirmed at least one line per singer (`evals/singer_rosters.json`).
  Every other line goes to the nearest voice. Voices are then sharpened with their clearest lines.
* **One known singer.** Only one singer has confirmed lines. Lines are grouped as below; the group that
  sounds like that singer gets the name, the others stay unnamed.
* **Unknown singers.** Lines are grouped by voice. A group is split only when its two halves sound
  like different people, so a solo singer stays one singer across registers. Groups get letters, never names.

The main singer is whoever is on the *lead* stem. When lead and backing are different people, they
are "Both" if they sing together, otherwise the backing singer is only noted (`also`).

Known limits, measured on solo singers mixed together: two people on the *same* stem are not detected
(13% caught at 1% false alarms), and grouping without examples often hears a real duet as one voice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from deepcuts.voiceprint import unit


@dataclass(frozen=True)
class Tuning:
    """Per-model numbers, fitted on solo singers' songs (truth = the artist), never on AI labels."""

    slope: float  # log-odds per unit of cosine margin
    same_voice: float  # two groups whose mean voices are at least this alike are one person
    guest: float = (
        0.0  # a small group at most this alike to the rest is a guest singer (0 = never look)
    )
    clear: float = (
        0.12  # cosine margin at which a line may sharpen a voice, or count as a 2nd singer
    )
    sure: float = 0.95
    likely: float = 0.80


TUNING = {
    "voicepalette": Tuning(slope=20.0, same_voice=0.70, guest=0.50),
    "eres2net": Tuning(slope=11.0, same_voice=0.42),
    "campplus": Tuning(slope=11.0, same_voice=0.55),
}

LEAD_AT_MOST_QUIETER_DB = 10.0  # a lead stem quieter than this next to the backing is only residue
BACKING_AT_MOST_QUIETER_DB = 14.0  # a backing voice quieter than this next to the lead is ignored
TOGETHER = 0.20  # loudness correlation above which lead and backing sing the same words
PITCH_CAP = 1.5  # pitch can tip an unclear voice, never overrule a clear one (log-odds)


@dataclass
class SongPrints:
    """One song, one row per line. `line_prints` output, split into what the decision needs."""

    main: np.ndarray  # (N, D) the main singer: lead stem where audible, else the full vocal
    pitch: np.ndarray  # (N,) semitones above 110 Hz
    second: np.ndarray  # (N, D) backing stem where it is about as loud as the lead, else nan
    together: np.ndarray  # (N,)

    @classmethod
    def from_lines(cls, p: dict[str, np.ndarray]) -> SongPrints:
        vocals, pitch = p["vocals_print"].astype(np.float64), p["vocals_pitch"]
        n = len(vocals)
        blank = np.full_like(vocals, np.nan)
        if "lead_print" not in p or "backing_print" not in p:
            return cls(vocals, pitch, blank, np.zeros(n))
        lead, backing = p["lead_print"].astype(np.float64), p["backing_print"].astype(np.float64)
        gap = p["lead_db"] - p["backing_db"]
        lead_ok, back_ok = np.isfinite(lead).all(1), np.isfinite(backing).all(1)
        heard = (gap >= -LEAD_AT_MOST_QUIETER_DB) & (gap <= BACKING_AT_MOST_QUIETER_DB)
        two = lead_ok & back_ok & heard
        solo_lead = lead_ok & ~two & (gap > 0)
        main = vocals.copy()
        main[solo_lead] = unit((unit(lead) + unit(vocals))[solo_lead])
        main[two] = lead[two]
        pitch = np.where(two & np.isfinite(p["lead_pitch"]), p["lead_pitch"], pitch)
        return cls(main, pitch, np.where(two[:, None], backing, blank), p["together"])


@dataclass
class LineCall:
    singer: int | None  # index into the voices; None = unclear
    prob: float
    margin: float
    both: tuple[int, int] | None = None
    also: int | None = None  # a different singer heard behind the main one
    reason: str = ""


@dataclass
class SongCall:
    lines: list[LineCall]
    voices: int
    closeness: float  # cosine between the two most alike voices (1 = same person)
    notes: list[str] = field(default_factory=list)


def _centre(rows: np.ndarray) -> np.ndarray:
    return unit(unit(rows).mean(axis=0))


def _pitch_model(pitch: np.ndarray, who: np.ndarray, k: int) -> list[tuple[float, float]] | None:
    """Each singer's usual pitch, once every singer has three clear lines."""
    out = []
    for j in range(k):
        v = pitch[(who == j) & np.isfinite(pitch)]
        if len(v) < 3:
            return None
        out.append((float(np.median(v)), max(4.0, 1.5 * float(np.std(v)))))
    return out


def learn_voices(
    main: np.ndarray, examples: dict[int, list[int]], tuning: Tuning, rounds: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """`(voices, who)` from example rows. `who` = the clear lines used, -1 elsewhere."""
    ok = np.isfinite(main).all(1)
    ids = sorted(examples)
    if ids != list(range(len(ids))) or any(not any(ok[r] for r in examples[j]) for j in ids):
        raise ValueError("every singer needs at least one readable example line")
    seed = np.stack([_centre(main[[r for r in examples[j] if ok[r]]]) for j in ids])
    fixed = {r: j for j in ids for r in examples[j]}
    voices, who = seed, np.full(len(main), -1)
    x = np.where(ok[:, None], main, 0.0)
    for _ in range(rounds):
        s = unit(x) @ voices.T
        order = np.sort(s, axis=1)
        margin = order[:, -1] - order[:, -2] if len(ids) > 1 else order[:, -1]
        who = np.where(ok & (margin >= tuning.clear), s.argmax(1), -1)
        for r, j in fixed.items():
            who[r] = j if ok[r] else -1
        # Half the confirmed lines, half everything that clearly matches: the voice cannot drift away.
        voices = np.stack([unit(seed[j] + _centre(main[who == j])) for j in ids])
    return voices, who


def _two_groups(z: np.ndarray, seed: int) -> np.ndarray | None:
    """Best of 20 spherical k-means runs on song-centred prints."""
    rng = np.random.default_rng(seed)
    z = unit(z - z.mean(axis=0))
    best: tuple[float, np.ndarray | None] = (-np.inf, None)
    for _ in range(20):
        first = int(rng.integers(len(z)))
        d = np.clip(1.0 - z @ z[first], 1e-9, None)
        lab = (z @ z[[first, int(rng.choice(len(z), p=d / d.sum()))]].T).argmax(1)
        for _ in range(25):
            if len(np.unique(lab)) < 2:
                break
            new = (z @ np.stack([_centre(z[lab == j]) for j in (0, 1)]).T).argmax(1)
            if (new == lab).all():
                break
            lab = new
        if len(np.unique(lab)) < 2:
            continue
        q = np.bincount(lab) / len(lab)
        fit = sum(np.linalg.norm(z[lab == j].sum(0)) for j in (0, 1)) / len(z)
        fit -= 0.01 * float((q * np.log(q)).sum())
        if fit > best[0]:
            best = (fit, lab)
    return best[1]


def _guest(z: np.ndarray, limit: float) -> np.ndarray | None:
    """A singer with only a few lines: the small, tight branch of the similarity tree least like the rest."""
    n = len(z)
    if n < 6 or limit <= 0:
        return None
    z = unit(z)
    alike = z @ z.T
    link, size = alike.copy(), np.ones(n)
    np.fill_diagonal(link, -np.inf)
    member = {i: [i] for i in range(n)}
    best: tuple[float, np.ndarray | None] = (limit, None)
    for _ in range(n - 1):
        a, b = sorted(int(v) for v in np.unravel_index(int(link.argmax()), link.shape))
        row = (size[a] * link[a] + size[b] * link[b]) / (size[a] + size[b])
        link[a], link[:, a], size[a] = row, row, size[a] + size[b]
        link[a, a] = link[b] = link[:, b] = -np.inf
        member[a] += member.pop(b)
        if 2 <= len(member[a]) <= n // 2:
            g = np.array(sorted(member[a]))
            tight = float(alike[np.ix_(g, g)][np.triu_indices(len(g), 1)].mean())
            to_rest = float(_centre(z[g]) @ _centre(np.delete(z, g, axis=0)))
            if to_rest < best[0] and tight > 0.65:
                best = (to_rest, g)
    return best[1]


def find_voices(main: np.ndarray, tuning: Tuning, max_voices: int = 4) -> np.ndarray:
    """Group lines by voice without any names; one row per voice, in order of first appearance."""
    rows = np.where(np.isfinite(main).all(1))[0]
    groups = [rows]
    done: list[np.ndarray] = []
    while groups:
        g = groups.pop()
        lab = _two_groups(unit(main[g]), seed=len(g)) if len(g) >= 6 else None
        split = None
        if lab is not None and len(done) + len(groups) + 2 <= max_voices:
            a, b = g[lab == 0], g[lab == 1]
            if min(len(a), len(b)) >= 2:
                alike = float(_centre(main[a]) @ _centre(main[b]))
                split = (a, b) if alike < tuning.same_voice else None
            if split is None and (few := _guest(main[g], tuning.guest)) is not None:
                split = (g[few], np.delete(g, few))
        if split:
            groups += list(split)
        else:
            done.append(g)
    # Splitting twice can cut one person in two: rejoin groups that sound like the same person.
    while len(done) > 1:
        c = np.stack([_centre(main[g]) for g in done])
        s = c @ c.T - 2 * np.eye(len(c))
        i, j = np.unravel_index(int(s.argmax()), s.shape)
        if s[i, j] < tuning.same_voice:
            break
        done = [g for k, g in enumerate(done) if k not in (i, j)] + [np.r_[done[i], done[j]]]
    done.sort(key=lambda g: int(g.min()) if len(g) else 0)
    return np.stack([_centre(main[g]) for g in done]) if len(rows) else np.zeros((0, main.shape[1]))


def call_lines(
    song: SongPrints,
    voices: np.ndarray,
    tuning: Tuning,
    pitch_model: list[tuple[float, float]] | None = None,
    confirmed: dict[int, int] | None = None,
) -> list[LineCall]:
    confirmed = confirmed or {}
    k = len(voices)
    out: list[LineCall] = []
    for i in range(len(song.main)):
        if i in confirmed:
            out.append(LineCall(confirmed[i], 1.0, 1.0, reason="confirmed_by_ear"))
            continue
        if not np.isfinite(song.main[i]).all() or k == 0:
            out.append(LineCall(None, 0.0, 0.0, reason="too_quiet_to_tell"))
            continue
        s = voices @ unit(song.main[i])
        if k == 1:
            out.append(LineCall(0, 0.97, float(s[0]), reason="one_voice_in_song"))
            continue
        logit = tuning.slope * s
        if pitch_model and np.isfinite(song.pitch[i]):
            lp = np.array(
                [-0.5 * ((song.pitch[i] - m) / sd) ** 2 - np.log(sd) for m, sd in pitch_model]
            )
            logit = logit + np.clip(lp - lp.max(), -PITCH_CAP, 0.0)
        p = np.exp(logit - logit.max())
        p /= p.sum()
        j = int(p.argmax())
        margin = float(s[j] - np.delete(s, j).max())
        call = LineCall(j, float(p[j]), margin, reason="voice_match")
        if np.isfinite(song.second[i]).all():
            t = voices @ unit(song.second[i])
            j2 = int(t.argmax())
            clear2 = float(t[j2] - np.delete(t, j2).max()) >= tuning.clear
            if j2 != j and clear2 and margin >= tuning.clear:
                if song.together[i] >= TOGETHER:
                    call.both, call.reason = (min(j, j2), max(j, j2)), "two_voices_together"
                else:
                    call.also, call.reason = j2, "other_voice_behind"
        if call.both is None and call.prob < tuning.likely:
            call.singer, call.reason = None, "voice_unclear"
        out.append(call)
    return out


def identify(
    song: SongPrints,
    tuning: Tuning,
    examples: dict[int, list[int]] | None = None,
    siblings: list[tuple[SongPrints, dict[int, list[int]]]] | None = None,
) -> SongCall:
    """Label one song. `examples` / each sibling's examples: singer index -> confirmed line indexes."""
    songs = [(song, examples or {})] + list(siblings or [])
    merged: dict[int, list[int]] = {}
    start = 0
    for s, ex in songs:
        for j, rows in ex.items():
            merged.setdefault(j, []).extend(start + r for r in rows)
        start += len(s.main)
    confirmed = {r: j for j, rows in (examples or {}).items() for r in rows}
    main = np.vstack([s.main for s, _ in songs])
    if len(merged) >= 2:
        voices, who = learn_voices(main, merged, tuning)
        pitch = np.concatenate([s.pitch for s, _ in songs])
        pm = _pitch_model(pitch, who, len(voices))
        lines = call_lines(song, voices, tuning, pm, confirmed)
        notes = ["known_singers"]
    else:
        voices, notes = find_voices(song.main, tuning), ["unknown_singers"]
        taught = [r for rows in merged.values() for r in rows if np.isfinite(main[r]).all()]
        if taught and len(voices):
            alike = voices @ _centre(main[taught])
            home = int(alike.argmax())
            if confirmed or alike[home] >= tuning.same_voice:
                voices = np.vstack([voices[home], np.delete(voices, home, axis=0)])
                notes = ["one_known_singer"]  # voice 0 is that singer
        lines = call_lines(song, voices, tuning, confirmed=confirmed)
    close = 1.0
    if len(voices) > 1:
        close = float((voices @ voices.T - 2 * np.eye(len(voices))).max())
    return SongCall(lines, len(voices), close, notes)
