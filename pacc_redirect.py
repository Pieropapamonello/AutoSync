import asyncio
import logging
import re
import time
from collections import OrderedDict

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse, Response

from movy_extractor import get_warp_proxy

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/pacc", tags=["pacc"])

PACC_BASE = "https://www.partite.cc"
PACC_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_IMDB_RE = re.compile(r"^tt\d{4,12}$", re.IGNORECASE)
_GRANT_PREFIX_RE = re.compile(
    r"^(/hls/p/(\d+)/[^/]+)/(s\d+/(?:movie|serial)/.+)/playlist\.m3u8$",
    re.IGNORECASE,
)
_ABS_SIGNED_URL_RE = re.compile(
    r"(?:https?://www\.partite\.cc)?/hls/p/\d+/[^/]+/s\d+/(?:movie|serial)/[^\"'\s)]+",
    re.IGNORECASE,
)

# Refresh the signed token well before its ~120s TTL expires.
_REFRESH_MARGIN_SECONDS = 35
_DEFAULT_TTL_SECONDS = 90
_PLAYLIST_CACHE_TTL_SECONDS = 1800
_MAX_GRANT_CACHE = 300
_MAX_PLAYLIST_CACHE = 200

_grant_cache: OrderedDict[str, tuple[str, str, float]] = OrderedDict()
# key -> (prefix e.g. "/hls/p/123/sig", target_base e.g. "s1/movie/tt1853728", refresh_at_epoch)
_grant_locks: dict[str, asyncio.Lock] = {}
_playlist_cache: OrderedDict[str, tuple[str, float]] = OrderedDict()


def _validate_subpath(subpath: str) -> str:
    clean = (subpath or "").lstrip("/")
    if not clean or ".." in clean or "\\" in clean or "\x00" in clean or "?" in clean:
        raise HTTPException(status_code=400, detail="Invalid path")
    return clean


def _get_lock(key: str) -> asyncio.Lock:
    lock = _grant_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _grant_locks[key] = lock
    return lock


async def _fetch_grant(
    kind: str,
    imdb_id: str,
    season: int | None = None,
    episode: int | None = None,
) -> tuple[str, str, float]:
    """Fetch a fresh signed /hls/p/<exp>/<sig> grant from partite.cc via WARP."""
    imdb_clean = imdb_id.lower()
    if kind == "movie":
        query = {"type": "movie", "id": imdb_clean, "_": str(int(time.time() * 1000))}
        referer = f"{PACC_BASE}/film/{imdb_clean}"
    else:
        query = {
            "type": "episode",
            "id": imdb_clean,
            "season": str(season),
            "episode": str(episode),
            "_": str(int(time.time() * 1000)),
        }
        referer = f"{PACC_BASE}/serie-tv/{imdb_clean}"

    headers = {
        "User-Agent": PACC_UA,
        "Accept": "application/json",
        "Accept-Language": "it-IT,it;q=0.9,en-US;q=0.8",
        "Origin": PACC_BASE,
        "Referer": referer,
    }
    warp_proxy = get_warp_proxy()
    async with httpx.AsyncClient(proxy=warp_proxy or None, timeout=10.0, follow_redirects=True) as client:
        resp = await client.get(f"{PACC_BASE}/api/play/grant", params=query, headers=headers)
        if resp.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"PaCC grant failed (HTTP {resp.status_code})",
            )
        payload = resp.json() or {}

    raw_url = str(payload.get("url") or payload.get("playlist") or payload.get("stream") or "").strip()
    if raw_url.startswith(PACC_BASE):
        raw_url = raw_url[len(PACC_BASE) :]
    match = _GRANT_PREFIX_RE.match(raw_url)
    if not match:
        raise HTTPException(status_code=502, detail="Unexpected PaCC grant URL format")

    prefix = match.group(1)
    exp_raw = payload.get("expires_at") or match.group(2)
    try:
        expires_at = float(exp_raw)
    except (TypeError, ValueError):
        expires_at = time.time() + _DEFAULT_TTL_SECONDS

    target_base = match.group(3)
    now = time.time()
    refresh_at = max(now + 20.0, expires_at - _REFRESH_MARGIN_SECONDS)
    return prefix, target_base, refresh_at


async def _get_valid_grant(
    kind: str,
    imdb_id: str,
    season: int | None = None,
    episode: int | None = None,
    force_refresh: bool = False,
) -> tuple[str, str]:
    key = f"{kind}:{imdb_id.lower()}:{season or 0}:{episode or 0}"
    now = time.time()
    cached = _grant_cache.get(key)
    if not force_refresh and cached and now < cached[2]:
        _grant_cache.move_to_end(key)
        return cached[0], cached[1]

    async with _get_lock(key):
        now = time.time()
        cached = _grant_cache.get(key)
        if not force_refresh and cached and now < cached[2]:
            _grant_cache.move_to_end(key)
            return cached[0], cached[1]

        prefix, target_base, refresh_at = await _fetch_grant(kind, imdb_id, season, episode)
        _grant_cache[key] = (prefix, target_base, refresh_at)
        _grant_cache.move_to_end(key)
        while len(_grant_cache) > _MAX_GRANT_CACHE:
            _grant_cache.popitem(last=False)
        return prefix, target_base


def _rewrite_playlist(text: str, mount_base: str) -> str:
    """Rewrite any absolute or root-relative signed URLs so ExoPlayer stays on /pacc/..."""
    def _repl(match: re.Match) -> str:
        raw = match.group(0)
        m = re.search(r"/s\d+/(?:movie|serial)/[^/]+(?:/\d+/\d+)?/(.*)$", raw, re.IGNORECASE)
        if m:
            return f"{mount_base}/{m.group(1)}"
        return raw

    return _ABS_SIGNED_URL_RE.sub(_repl, text)


async def _handle_request(
    kind: str,
    server: int,
    imdb_id: str,
    subpath: str,
    season: int | None = None,
    episode: int | None = None,
) -> Response:
    if server < 1 or server > 99 or not _IMDB_RE.match(imdb_id):
        raise HTTPException(status_code=400, detail="Invalid server or IMDb ID")
    if kind == "serial" and (not season or not episode or season < 1 or episode < 1):
        raise HTTPException(status_code=400, detail="Invalid season or episode")

    clean_sub = _validate_subpath(subpath)
    imdb_lower = imdb_id.lower()
    if kind == "movie":
        mount_base = f"/pacc/s{server}/movie/{imdb_lower}"
        upstream_base = f"s{server}/movie/{imdb_lower}"
    else:
        mount_base = f"/pacc/s{server}/serial/{imdb_lower}/{season}/{episode}"
        upstream_base = f"s{server}/serial/{imdb_lower}/{season}/{episode}"

    # 1) Playlist (.m3u8): small text file, cache rewritten body in RAM.
    if clean_sub.lower().endswith(".m3u8"):
        cache_key = f"{upstream_base}/{clean_sub}"
        now = time.time()
        cached_pl = _playlist_cache.get(cache_key)
        if cached_pl and now < cached_pl[1]:
            _playlist_cache.move_to_end(cache_key)
            return Response(
                content=cached_pl[0],
                media_type="application/vnd.apple.mpegurl",
                headers={"Cache-Control": "no-store"},
            )

        prefix, _ = await _get_valid_grant(kind, imdb_lower, season, episode)
        target_url = f"{PACC_BASE}{prefix}/{upstream_base}/{clean_sub}"
        warp_proxy = get_warp_proxy()
        async with httpx.AsyncClient(proxy=warp_proxy or None, timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(
                target_url,
                headers={"User-Agent": PACC_UA, "Referer": f"{PACC_BASE}/"},
            )
            if resp.status_code == 410:
                prefix, _ = await _get_valid_grant(kind, imdb_lower, season, episode, force_refresh=True)
                target_url = f"{PACC_BASE}{prefix}/{upstream_base}/{clean_sub}"
                resp = await client.get(
                    target_url,
                    headers={"User-Agent": PACC_UA, "Referer": f"{PACC_BASE}/"},
                )
            if resp.status_code != 200:
                raise HTTPException(
                    status_code=502,
                    detail=f"PaCC playlist fetch failed (HTTP {resp.status_code})",
                )
            rewritten = _rewrite_playlist(resp.text, mount_base)

        _playlist_cache[cache_key] = (rewritten, time.time() + _PLAYLIST_CACHE_TTL_SECONDS)
        _playlist_cache.move_to_end(cache_key)
        while len(_playlist_cache) > _MAX_PLAYLIST_CACHE:
            _playlist_cache.popitem(last=False)

        return Response(
            content=rewritten,
            media_type="application/vnd.apple.mpegurl",
            headers={"Cache-Control": "no-store"},
        )

    # 2) Media segments / keys / subs: ZERO video bytes on server, 302 redirect only!
    prefix, _ = await _get_valid_grant(kind, imdb_lower, season, episode)
    redirect_url = f"{PACC_BASE}{prefix}/{upstream_base}/{clean_sub}"
    return RedirectResponse(
        url=redirect_url,
        status_code=302,
        headers={"Cache-Control": "no-store"},
    )


@router.api_route("/s{server}/movie/{imdb_id}/{subpath:path}", methods=["GET", "HEAD"])
async def pacc_movie(server: int, imdb_id: str, subpath: str):
    return await _handle_request("movie", server, imdb_id, subpath)


@router.api_route("/s{server}/serial/{imdb_id}/{season}/{episode}/{subpath:path}", methods=["GET", "HEAD"])
async def pacc_serial(server: int, imdb_id: str, season: int, episode: int, subpath: str):
    return await _handle_request("serial", server, imdb_id, subpath, season=season, episode=episode)
