"""Small, polite CoralNet client: find an image by name in a source and download the original.

CoralNet has no bulk image API, so this reads the same pages a browser does:

1. ``/source/<id>/browse/images/?image_name=<stem>`` lists matching images as
   ``<a href="/image/<image_id>/view/"><img alt="<name>">``.
2. ``/image/<image_id>/view/`` holds the full-size image in
   ``<div id="original_image_container"><img src="<signed S3 URL>">``.
3. The signed URL is fetched straight away (it expires).

Every CoralNet request waits at least ``min_interval_s`` after the previous one, and 429/5xx
answers are retried with a growing pause (``Retry-After`` is honoured). Public sources need no
login; when CORALNET_USERNAME and CORALNET_PASSWORD are set in ``.env`` the client signs in first.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}
# The page escapes the apostrophe in "don't" (&#x27;), so match the part after it.
NO_PERMISSION = "permission to view this page"


class SourcePrivate(Exception):
    """The source page says we may not view it."""


class FetchError(Exception):
    """A request failed after all retries."""


def load_env(path: str | Path = ".env") -> dict[str, str]:
    """Read KEY=VALUE lines from a .env file (missing file -> empty dict).

    Values already in ``os.environ`` win, so a shell variable can override the file.
    """
    out: dict[str, str] = {}
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip().strip('"').strip("'")
    for key in list(out):
        if key in os.environ:
            out[key] = os.environ[key]
    return out


def name_stem(name: str) -> str:
    """Lower-case file name without extension. ReefNet stores "P8280226.png" for CoralNet's
    "P8280226.JPG", so names are compared by stem."""
    return re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name.strip()).lower()


class _Collector(HTMLParser):
    """Collects image links, the original-image URL, pager links and the CSRF token."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[tuple[int, str]] = []
        self.original_url: str | None = None
        self.page_links: list[str] = []
        self.csrf: str | None = None
        self._open_image_id: int | None = None
        self._in_original = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if tag == "a":
            m = re.fullmatch(r"/image/(\d+)/view/", a.get("href", ""))
            self._open_image_id = int(m.group(1)) if m else None
            if "page=" in a.get("href", ""):
                self.page_links.append(a["href"])
        elif tag == "img":
            if self._open_image_id is not None and a.get("alt"):
                self.results.append((self._open_image_id, a["alt"]))
            if self._in_original and self.original_url is None:
                self.original_url = a.get("src")
        elif tag == "div" and a.get("id") == "original_image_container":
            self._in_original = True
        elif tag == "input" and a.get("name") == "csrfmiddlewaretoken":
            self.csrf = a.get("value")

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._open_image_id = None
        elif tag == "div":
            self._in_original = False


def parse_page(html: str) -> _Collector:
    p = _Collector()
    p.feed(html)
    return p


def match_image(stem: str, results: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Search results whose name has exactly this stem (the search itself is 'contains')."""
    return [(i, n) for i, n in results if name_stem(n) == stem]


@dataclass
class CoralNetClient:
    """Rate-limited CoralNet access. ``session`` and ``sleep`` can be swapped in tests."""

    base_url: str = "https://coralnet.ucsd.edu"
    min_interval_s: float = 1.5
    timeout_s: float = 60.0
    max_retries: int = 4
    max_search_pages: int = 5
    user_agent: str = "reefwatch-personal-project (python-requests)"
    session: requests.Session = field(default_factory=requests.Session)
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    _last: float = field(default=-1e9, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.session.headers["User-Agent"] = self.user_agent

    def _get(self, url: str, polite: bool = True, **kw) -> requests.Response:
        """GET with retries. ``polite`` requests (CoralNet pages) are spaced out."""
        short = url.split("?")[
            0
        ]  # signed URLs are long and carry temporary keys: keep them out of logs
        for attempt in range(self.max_retries + 1):
            if polite:
                # Several download threads share one client; the lock keeps CoralNet page
                # requests one at a time and spaced out, whatever the number of threads.
                with self._lock:
                    wait = self._last + self.min_interval_s - self.clock()
                    if wait > 0:
                        self.sleep(wait)
                    self._last = self.clock()
            try:
                r = self.session.get(url, timeout=self.timeout_s, **kw)
            except requests.RequestException as e:  # network hiccup: retry
                err: str = repr(e)
            else:
                if r.status_code not in RETRY_STATUS:
                    return r
                err = f"HTTP {r.status_code}"
                retry_after = r.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    self.sleep(float(retry_after))
            pause = self.min_interval_s * 2 ** (attempt + 1)
            log.warning("%s: %s, retry %d in %.0f s", short, err[:120], attempt + 1, pause)
            self.sleep(pause)
        raise FetchError(f"{short}: {err[:200]}")

    def login(self, username: str, password: str) -> bool:
        """Sign in; returns True when the page afterwards shows 'Sign out'."""
        url = urljoin(self.base_url, "/accounts/login/")
        page = parse_page(self._get(url).text)
        if not page.csrf:
            return False
        self._last = self.clock()
        r = self.session.post(
            url,
            data={
                "csrfmiddlewaretoken": page.csrf,
                "username": username,
                "password": password,
            },
            headers={"Referer": url},
            timeout=self.timeout_s,
        )
        return r.ok and "Sign out" in r.text

    def find_image(self, source_id: int, image_name: str) -> list[tuple[int, str]]:
        """CoralNet (image_id, name) pairs in the source whose stem equals ``image_name``'s."""
        stem = name_stem(image_name)
        url = urljoin(self.base_url, f"/source/{source_id}/browse/images/")
        params: dict[str, str | int] = {"image_name": stem}
        found: list[tuple[int, str]] = []
        for page_no in range(1, self.max_search_pages + 1):
            if page_no > 1:
                params["page"] = page_no
            r = self._get(url, params=params)
            if r.status_code == 403 or NO_PERMISSION in r.text:
                raise SourcePrivate(str(source_id))
            if r.status_code != 200:
                raise FetchError(f"{url}: HTTP {r.status_code}")
            page = parse_page(r.text)
            found += match_image(stem, page.results)
            if found or not any(f"page={page_no + 1}" in h for h in page.page_links):
                break
        return found

    def original_url(self, image_id: int) -> str:
        """Signed URL of the full-size image, read from the image's page."""
        url = urljoin(self.base_url, f"/image/{image_id}/view/")
        r = self._get(url)
        if r.status_code == 403 or NO_PERMISSION in r.text:
            raise SourcePrivate(f"image {image_id}")
        src = parse_page(r.text).original_url
        if r.status_code != 200 or not src:
            raise FetchError(f"{url}: no original image (HTTP {r.status_code})")
        return src

    def download(self, signed_url: str) -> bytes:
        """Image bytes from S3 (not CoralNet's web server, so no extra spacing)."""
        r = self._get(signed_url, polite=False)
        if r.status_code != 200:
            raise FetchError(f"image download: HTTP {r.status_code}")
        return r.content
