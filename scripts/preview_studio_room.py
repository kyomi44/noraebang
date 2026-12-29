#!/usr/bin/env python3
"""Local Norae Studio UI preview server (`no-rae-web/site/studio/index.html`) for any deepcuts song.

Serves the full Norae Web Studio / Room interface (`http://127.0.0.1:<port>/studio/<slug>` and
`/room/<slug>`) directly from a deepcuts song directory without mutating `no-rae-web` or using
the legacy `deepcuts serve` player.html editor.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import mimetypes
import re
import subprocess
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEB_ROOT = REPO_ROOT.parent / "no-rae-web"


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return s or "track"


def _ensure_m4a_stems(song_dir: Path) -> dict[str, Path]:
    """Encode (and cache) AAC M4A stems + optional cover art under `<song_dir>/out/web_stems/`."""
    stems_dir = song_dir / "stems"
    out_dir = song_dir / "out" / "web_stems"
    out_dir.mkdir(parents=True, exist_ok=True)

    inst_src = stems_dir / "instrumental.wav"
    back_src = (
        stems_dir / "routed_backing.wav"
        if (stems_dir / "routed_backing.wav").is_file()
        else stems_dir / "backing.wav"
    )
    lead_src = (
        stems_dir / "routed_lead.wav"
        if (stems_dir / "routed_lead.wav").is_file()
        else stems_dir / "lead.wav"
    )
    for label, src in (("inst", inst_src), ("back", back_src), ("lead", lead_src)):
        if not src.is_file():
            raise FileNotFoundError(f"Missing {label} stem WAV: {src}")

    stem_paths: dict[str, Path] = {}
    for key, src in (("inst", inst_src), ("back", back_src), ("lead", lead_src)):
        dst = out_dir / f"{key}.m4a"
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(src),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    str(dst),
                ],
                check=True,
            )
        stem_paths[key] = dst

    cover_dst = out_dir / "cover.jpg"
    if not cover_dst.is_file():
        local_cover = song_dir / "cover.jpg"
        if local_cover.is_file() and local_cover.stat().st_size > 0:
            cover_dst.write_bytes(local_cover.read_bytes())
    if not cover_dst.is_file():
        for cand in sorted(song_dir.glob("source.*")):
            res = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(cand),
                    "-an",
                    "-vframes",
                    "1",
                    str(cover_dst),
                ],
                check=False,
            )
            if res.returncode == 0 and cover_dst.is_file() and cover_dst.stat().st_size > 0:
                break
    if cover_dst.is_file() and cover_dst.stat().st_size > 0:
        stem_paths["cover"] = cover_dst
    return stem_paths


def _build_overlay_track_entry(
    song_dir: Path,
    room_doc: dict[str, Any],
    slug: str,
    *,
    has_cover: bool,
    title_override: str | None = None,
) -> dict[str, Any]:
    meta = dict(room_doc.get("meta") or {})
    lines = list(room_doc.get("lines") or [])
    first_start = 0.0
    for ln in lines:
        ws = ln.get("words") if isinstance(ln, dict) else None
        if ws and isinstance(ws[0], dict) and ws[0].get("start") is not None:
            first_start = max(0.0, float(ws[0]["start"]))
            break
    duration_s = round(float(meta.get("duration") or 180.0), 2)
    title = title_override or str(meta.get("title") or song_dir.name)
    artist = str(meta.get("artist") or "Unknown Artist")
    album = str(meta.get("album") or title)

    vocal_mode = "solo"
    routing_summary: dict[str, Any] | None = None
    report_p = song_dir / "stems" / "stem_routing_report.json"
    if report_p.is_file():
        try:
            rdoc = json.loads(report_p.read_text(encoding="utf-8"))
            if isinstance(rdoc, dict):
                svm = str(rdoc.get("song_vocal_mode") or "solo")
                if svm in ("duet", "ensemble"):
                    vocal_mode = "duet"
                routing_summary = {
                    "song_vocal_mode": svm,
                    "co_lead_singers": list(rdoc.get("co_lead_singers") or []),
                    "singer_roster": dict(rdoc.get("singer_roster") or {}),
                    "transferred_back_to_lead_count": int(
                        rdoc.get("transferred_back_to_lead_count") or 0
                    ),
                    "recovered_lead_to_back_count": int(
                        rdoc.get("recovered_lead_to_back_count") or 0
                    ),
                    "preserved_count": int(rdoc.get("preserved_count") or 0),
                }
        except Exception:
            routing_summary = None

    entry: dict[str, Any] = {
        "slug": slug,
        "catalog_id": "LOCAL",
        "title": title,
        "artist": artist,
        "album": album,
        "year": int(meta.get("year") or 2022),
        "cover": f"/rooms/{slug}/cover.jpg" if has_cover else "/covers/c171.webp",
        "room_path": f"/room/{slug}",
        "studio_path": f"/studio/{slug}",
        "stems_prefix": f"/rooms/{slug}",
        "stems": {
            "inst": f"/rooms/{slug}/inst.m4a",
            "back": f"/rooms/{slug}/back.m4a",
            "lead": f"/rooms/{slug}/lead.m4a",
        },
        "duration_s": duration_s,
        "status": "live",
        "mode": vocal_mode,
        "vocal_entry_s": int(max(0, round(first_start - 2.0))),
        "room_data": f"/registry/rooms/{slug}.json",
        "ear_verified": bool(meta.get("ear_verified", False)),
    }
    if routing_summary is not None:
        entry["vocal_routing"] = routing_summary
    return entry


def make_studio_preview_server(
    song_dir: Path,
    *,
    slug: str | None = None,
    web_root: Path = DEFAULT_WEB_ROOT,
    host: str = "127.0.0.1",
    port: int = 48873,
    title_override: str | None = None,
) -> tuple[ThreadingHTTPServer, str]:
    site_root = web_root / "site"
    registry_root = web_root / "registry"
    studio_html_path = site_root / "studio" / "index.html"
    room_json_path = song_dir / "out" / "studio_room.json"
    if not studio_html_path.is_file():
        raise FileNotFoundError(f"Missing Norae Studio HTML: {studio_html_path}")
    if not room_json_path.is_file():
        raise FileNotFoundError(f"Missing song studio_room.json: {room_json_path}")

    room_init = json.loads(room_json_path.read_text(encoding="utf-8"))
    meta_title = title_override or str((room_init.get("meta") or {}).get("title") or song_dir.name)
    eff_slug = _slugify(slug or meta_title)
    stem_files = _ensure_m4a_stems(song_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            *,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Accept-Ranges", "bytes")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, path: Path, content_type: str | None = None) -> None:
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            data = path.read_bytes()
            total = len(data)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng.split("=", 1)[1].split(",", 1)[0].strip()
                s_str, _, e_str = spec.partition("-")
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else total - 1
                start = max(0, min(start, total - 1))
                end = max(start, min(end, total - 1))
                chunk = data[start : end + 1]
                self._send_bytes(
                    chunk,
                    ctype,
                    status=206,
                    extra_headers={"Content-Range": f"bytes {start}-{end}/{total}"},
                )
                return
            self._send_bytes(data, ctype)

        def do_GET(self) -> None:
            req_path = unquote(urlparse(self.path).path)
            if req_path in ("/", "/index.html"):
                self.send_response(302)
                self.send_header("Location", f"/studio/{eff_slug}")
                self.end_headers()
                return

            if req_path in (
                f"/studio/{eff_slug}",
                f"/studio/{eff_slug}/",
                f"/room/{eff_slug}",
                f"/room/{eff_slug}/",
            ) or req_path.startswith(("/studio/", "/room/")):
                if req_path.endswith((".js", ".css", ".png", ".jpg", ".webp", ".svg", ".json")):
                    pass
                else:
                    self._serve_file(studio_html_path, "text/html; charset=utf-8")
                    return

            if req_path == "/registry/tracks.json":
                tracks_file = registry_root / "tracks.json"
                base_reg = (
                    json.loads(tracks_file.read_text(encoding="utf-8"))
                    if tracks_file.is_file()
                    else {"tracks": []}
                )
                room_live = json.loads(room_json_path.read_text(encoding="utf-8"))
                entry = _build_overlay_track_entry(
                    song_dir,
                    room_live,
                    eff_slug,
                    has_cover="cover" in stem_files,
                    title_override=title_override,
                )
                others = [t for t in base_reg.get("tracks", []) if t.get("slug") != eff_slug]
                merged = dict(base_reg)
                merged["tracks"] = [entry, *others]
                self._send_bytes(
                    json.dumps(merged, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if req_path == f"/registry/rooms/{eff_slug}.json":
                room_live = json.loads(room_json_path.read_text(encoding="utf-8"))
                if title_override and isinstance(room_live.get("meta"), dict):
                    room_live["meta"]["title"] = title_override
                self._send_bytes(
                    json.dumps(room_live, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            room_prefix = f"/rooms/{eff_slug}/"
            if req_path.startswith(room_prefix):
                fname = req_path[len(room_prefix) :]
                key_map = {
                    "inst.m4a": ("inst", "audio/mp4"),
                    "back.m4a": ("back", "audio/mp4"),
                    "lead.m4a": ("lead", "audio/mp4"),
                    "cover.jpg": ("cover", "image/jpeg"),
                }
                if fname in key_map:
                    k, ctype = key_map[fname]
                    p = stem_files.get(k)
                    if p is not None:
                        self._serve_file(p, ctype)
                        return
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            if req_path.startswith("/registry/"):
                rel = req_path[len("/registry/") :].lstrip("/")
                target = (registry_root / rel).resolve()
                if str(target).startswith(str(registry_root.resolve())) and target.is_file():
                    self._serve_file(target)
                    return

            rel_site = req_path.lstrip("/")
            cand = (site_root / rel_site).resolve()
            if str(cand).startswith(str(site_root.resolve())):
                if cand.is_dir():
                    cand = cand / "index.html"
                if cand.is_file():
                    self._serve_file(cand)
                    return
            self.send_error(HTTPStatus.NOT_FOUND)

    httpd = ThreadingHTTPServer((host, port), Handler)
    return httpd, eff_slug


def make_collection_preview_server(
    collection_dir: Path,
    *,
    web_root: Path = DEFAULT_WEB_ROOT,
    host: str = "127.0.0.1",
    port: int = 48873,
    default_slug: str | None = None,
    only_collection: bool = False,
) -> tuple[ThreadingHTTPServer, str]:
    """Serve every completed song under `collection_dir` in one live Norae Studio UI server.

    Rescans `collection_dir/*/out/studio_room.json` dynamically so newly aligned tracks appear
    automatically in the catalog without restarting the server.
    """
    site_root = web_root / "site"
    registry_root = web_root / "registry"
    studio_html_path = site_root / "studio" / "index.html"
    if not studio_html_path.is_file():
        raise FileNotFoundError(f"Missing Norae Studio HTML: {studio_html_path}")

    stem_cache: dict[str, tuple[float, dict[str, Path]]] = {}

    def _discover() -> dict[str, tuple[Path, Path, dict[str, Any]]]:
        found: dict[str, tuple[Path, Path, dict[str, Any]]] = {}
        if not collection_dir.is_dir():
            return found
        for child in sorted(collection_dir.iterdir()):
            room_p = child / "out" / "studio_room.json"
            if not child.is_dir() or not room_p.is_file():
                continue
            try:
                room_doc = json.loads(room_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            title = str((room_doc.get("meta") or {}).get("title") or child.name)
            slug = _slugify(title)
            found[slug] = (child, room_p, room_doc)
        return found

    def _stems_for(slug: str, song_dir: Path) -> dict[str, Path]:
        stems_dir = song_dir / "stems"
        mtime = max(
            (p.stat().st_mtime for p in stems_dir.glob("*.wav") if p.is_file()),
            default=0.0,
        )
        cached = stem_cache.get(slug)
        if cached is not None and cached[0] >= mtime:
            return cached[1]
        files = _ensure_m4a_stems(song_dir)
        stem_cache[slug] = (mtime, files)
        return files

    initial = _discover()
    for s, (sdir, _, _) in initial.items():
        with contextlib.suppress(Exception):
            _stems_for(s, sdir)
    first_slug = (
        _slugify(default_slug) if default_slug else (next(iter(initial)) if initial else "track")
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            *,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Accept-Ranges", "bytes")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, path: Path, content_type: str | None = None) -> None:
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            data = path.read_bytes()
            total = len(data)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng.split("=", 1)[1].split(",", 1)[0].strip()
                s_str, _, e_str = spec.partition("-")
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else total - 1
                start = max(0, min(start, total - 1))
                end = max(start, min(end, total - 1))
                chunk = data[start : end + 1]
                self._send_bytes(
                    chunk,
                    ctype,
                    status=206,
                    extra_headers={"Content-Range": f"bytes {start}-{end}/{total}"},
                )
                return
            self._send_bytes(data, ctype)

        def do_GET(self) -> None:
            req_path = unquote(urlparse(self.path).path)
            songs = _discover()
            if req_path in ("/", "/index.html"):
                target = first_slug if first_slug in songs else (next(iter(songs), first_slug))
                self.send_response(302)
                self.send_header("Location", f"/room/{target}")
                self.end_headers()
                return

            if req_path.startswith(("/studio/", "/room/")) and not req_path.endswith(
                (".js", ".css", ".png", ".jpg", ".webp", ".svg", ".json")
            ):
                self._serve_file(studio_html_path, "text/html; charset=utf-8")
                return

            if req_path == "/registry/tracks.json":
                tracks_file = registry_root / "tracks.json"
                base_reg = (
                    json.loads(tracks_file.read_text(encoding="utf-8"))
                    if (not only_collection and tracks_file.is_file())
                    else {"tracks": []}
                )
                entries: list[dict[str, Any]] = []
                for s, (sdir, _, rdoc) in songs.items():
                    try:
                        sfiles = _stems_for(s, sdir)
                    except Exception:
                        continue
                    entries.append(
                        _build_overlay_track_entry(sdir, rdoc, s, has_cover="cover" in sfiles)
                    )
                local_slugs = {e["slug"] for e in entries}
                others = [t for t in base_reg.get("tracks", []) if t.get("slug") not in local_slugs]
                merged = dict(base_reg)
                merged["tracks"] = [*entries, *others]
                self._send_bytes(
                    json.dumps(merged, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if req_path.startswith("/registry/rooms/") and req_path.endswith(".json"):
                slug = req_path[len("/registry/rooms/") : -len(".json")]
                if slug in songs:
                    _, _, rdoc = songs[slug]
                    self._send_bytes(
                        json.dumps(rdoc, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                    return

            if req_path.startswith("/rooms/"):
                rest = req_path[len("/rooms/") :]
                slug, _, fname = rest.partition("/")
                if slug in songs:
                    sdir, _, _ = songs[slug]
                    sfiles = _stems_for(slug, sdir)
                    key_map = {
                        "inst.m4a": ("inst", "audio/mp4"),
                        "back.m4a": ("back", "audio/mp4"),
                        "lead.m4a": ("lead", "audio/mp4"),
                        "cover.jpg": ("cover", "image/jpeg"),
                    }
                    if fname in key_map:
                        k, ctype = key_map[fname]
                        p = sfiles.get(k)
                        if p is not None:
                            self._serve_file(p, ctype)
                            return
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

            if req_path.startswith("/registry/"):
                rel = req_path[len("/registry/") :].lstrip("/")
                target = (registry_root / rel).resolve()
                if str(target).startswith(str(registry_root.resolve())) and target.is_file():
                    self._serve_file(target)
                    return

            rel_site = req_path.lstrip("/")
            cand = (site_root / rel_site).resolve()
            if str(cand).startswith(str(site_root.resolve())):
                if cand.is_dir():
                    cand = cand / "index.html"
                if cand.is_file():
                    self._serve_file(cand)
                    return
            self.send_error(HTTPStatus.NOT_FOUND)

    httpd = ThreadingHTTPServer((host, port), Handler)
    return httpd, first_slug


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve a deepcuts song (or collection folder) in the Norae Web Studio UI."
    )
    parser.add_argument(
        "song_dir",
        type=Path,
        help="Path to a deepcuts song folder (or a parent folder with --collection).",
    )
    parser.add_argument(
        "--collection",
        action="store_true",
        help="Serve every completed song subfolder inside song_dir on one shared port.",
    )
    parser.add_argument(
        "--only-collection",
        action="store_true",
        help="With --collection, show only songs in song_dir (hide registry tracks).",
    )
    parser.add_argument(
        "--slug", type=str, default=None, help="Room slug (default: slugified title)."
    )
    parser.add_argument("--title", type=str, default=None, help="Optional display title override.")
    parser.add_argument("--web-root", type=Path, default=DEFAULT_WEB_ROOT)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=48873)
    args = parser.parse_args()

    if args.collection:
        httpd, eff_slug = make_collection_preview_server(
            args.song_dir.resolve(),
            web_root=args.web_root.resolve(),
            host=args.host,
            port=args.port,
            default_slug=args.slug,
            only_collection=args.only_collection,
        )
    else:
        httpd, eff_slug = make_studio_preview_server(
            args.song_dir.resolve(),
            slug=args.slug,
            web_root=args.web_root.resolve(),
            host=args.host,
            port=args.port,
            title_override=args.title,
        )
    url_studio = f"http://{args.host}:{args.port}/studio/{eff_slug}"
    url_room = f"http://{args.host}:{args.port}/room/{eff_slug}"
    print(f"Norae Studio UI ready:\n  Studio: {url_studio}\n  Room:   {url_room}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
