"""Build timing-clean canonical benchmark input lyrics (`evals/inputs/benchmark_inputs.json`).

Records ONLY:
- Normalized/display lyric words per line (`words: list[str]`), stanza index, optional singer tag
- Pre-audit uncorrected machine LRC line timestamps (`machine_anchor: float | None`)
- Cryptographic `lyrics_structure_sha256` and `entry_sha256`

Contains ZERO ground-truth word timestamps (`start`/`end`) and ZERO human-edited line starts.
Never touches sealed blind holdouts (`evals/holdouts.json`) unless explicitly frozen after human reference lock.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deepcuts.config import load_config
from deepcuts.evals import load_holdout_songs, lyrics_structure_sha256
from deepcuts.models import Line, Word
from deepcuts.workspace import resolve_song

REPO_ROOT = Path(__file__).resolve().parents[1]


def canonical_entry_sha256(entry_without_sha: dict[str, object]) -> str:
    payload = {k: v for k, v in entry_without_sha.items() if k != "entry_sha256"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_dev_benchmark_inputs() -> dict[str, object]:
    cfg = load_config()
    holdouts = load_holdout_songs(REPO_ROOT / "evals")
    wc_dir = REPO_ROOT / "evals" / "word_clips"

    tracks: dict[str, dict[str, object]] = {}
    total_lines = 0
    total_words = 0

    for wp in sorted(wc_dir.glob("*.json")):
        clip = json.loads(wp.read_text(encoding="utf-8"))
        if not clip.get("ear_verified"):
            continue
        song_name = str(clip["song"])
        if song_name in holdouts:
            raise RuntimeError(f"Refusing to touch sealed holdout {song_name!r}")

        sd = resolve_song(song_name, cfg.library_path)
        aln = sd.load_alignment()
        clip_lines = clip["lines"]
        if len(aln.lines) != len(clip_lines):
            raise RuntimeError(
                f"{song_name}: alignment line count {len(aln.lines)} != clip {len(clip_lines)}"
            )
        raw_ma = clip.get("machine_anchors")
        if raw_ma is not None and len(raw_ma) != len(clip_lines):
            raise RuntimeError(
                f"{song_name}: machine_anchors count {len(raw_ma)} != clip {len(clip_lines)}"
            )

        entry_lines: list[dict[str, object]] = []
        model_lines: list[Line] = []
        for idx, (aln_ln, c_ln) in enumerate(zip(aln.lines, clip_lines, strict=True)):
            words = [str(w[0]) for w in c_ln["words"]]
            anc = (
                round(float(raw_ma[idx]), 3)
                if (raw_ma is not None and raw_ma[idx] is not None)
                else None
            )
            stanza = int(aln_ln.stanza)
            singer = aln_ln.singer
            entry_lines.append(
                {
                    "stanza": stanza,
                    "singer": singer,
                    "machine_anchor": anc,
                    "words": words,
                }
            )
            model_lines.append(
                Line(
                    words=[Word(text=t) for t in words],
                    singer=singer,
                    anchor=None,
                    stanza=stanza,
                )
            )
            total_lines += 1
            total_words += len(words)

        struct_sha = lyrics_structure_sha256(model_lines)
        entry: dict[str, object] = {
            "song": song_name,
            "suite": "DEV-5",
            "line_count": len(entry_lines),
            "word_count": sum(len(x["words"]) for x in entry_lines),  # type: ignore[arg-type]
            "has_machine_anchors": any(x["machine_anchor"] is not None for x in entry_lines),
            "machine_anchors_source": clip.get("machine_anchors_source", "raw_lrc"),
            "lyrics_structure_sha256": struct_sha,
            "lines": entry_lines,
        }
        entry["entry_sha256"] = canonical_entry_sha256(entry)
        tracks[song_name] = entry

    doc: dict[str, object] = {
        "schema_version": 1,
        "description": (
            "Timing-clean canonical benchmark lyric inputs (untimed verified words + stanza structure "
            "+ uncorrected pre-audit machine LRC line anchors; zero ground-truth word timestamps)."
        ),
        "track_count": len(tracks),
        "total_lines": total_lines,
        "total_words": total_words,
        "tracks": tracks,
    }
    raw_tracks = json.dumps(tracks, sort_keys=True, separators=(",", ":")).encode("utf-8")
    doc["manifest_sha256"] = hashlib.sha256(raw_tracks).hexdigest()
    return doc


def main() -> None:
    out_p = REPO_ROOT / "evals" / "inputs" / "benchmark_inputs.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    doc = build_dev_benchmark_inputs()
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_p} ({doc['track_count']} tracks, {doc['total_lines']} lines, "
        f"{doc['total_words']} words, sha256={str(doc['manifest_sha256'])[:16]}...)"
    )


if __name__ == "__main__":
    main()
