"""Outbound requests only on explicit CLI invocation. No redirects or credentials."""

import hashlib
import json
import re
from datetime import date
from http.client import HTTPSConnection
from urllib.parse import urlsplit

from . import __version__
from .updates import quality

PAGES = {
    "verified:sqlite": [("license", "https://sqlite.org/copyright.html", "public domain")],
    "verified:fts5": [
        ("license", "https://sqlite.org/copyright.html", "public domain"),
        ("documentation", "https://sqlite.org/fts5.html", "bm25"),
    ],
    "verified:postgres": [("license", "https://www.postgresql.org/about/licence/", "without fee")],
    "verified:neon-free": [("pricing", "https://neon.com/pricing", "100 CU")],
    "verified:neon-launch": [("pricing", "https://neon.com/pricing", "0.106")],
}


def fetch(url):
    parts = urlsplit(url)
    connection = HTTPSConnection(parts.hostname, timeout=12)
    try:
        connection.request(
            "GET", parts.path, headers={"User-Agent": f"AI-StackFinder/{__version__}"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"{parts.hostname} returned HTTP {response.status}")
        body = response.read(5_000_001)
        if len(body) > 5_000_000:
            raise ValueError("Source response too large")
        return body
    finally:
        connection.close()


def lookup(package):
    from .dependencies import normalize

    key = normalize(package)
    url = f"https://pypi.org/pypi/{key}/json"
    info = json.loads(fetch(url))["info"]
    if normalize(info["name"]) != key:
        raise ValueError("Unexpected package identity")
    return {
        "source": url,
        "checked": date.today().isoformat(),
        "version": info["version"],
        "links": info.get("project_urls") or {},
        "proposal": {
            "id": "private:pypi-" + key,
            "name": info["name"],
            "summary": info.get("summary") or key,
            "areas": ["developer"],
            "kind": "library",
            "url": url,
            "cost": "unknown",
            "license_hint": info.get("license_expression") or "unknown",
        },
    }


def verify(card):
    key = card["id"]
    if key not in PAGES:
        raise ValueError("No reviewed official source configured")
    pages = []
    for kind, url, marker in PAGES[key]:
        data = fetch(url)
        text = " ".join(re.sub("<[^>]+>", " ", data.decode("utf-8", "replace")).split())
        index = text.casefold().find(marker.casefold())
        pages.append(
            {
                "source": url,
                "kind": kind,
                "sha256": hashlib.sha256(data).hexdigest(),
                "marker_found": index >= 0,
                "excerpt": text[max(0, index - 60) : index + 100] if index >= 0 else "",
            }
        )
    return {
        "checked": date.today().isoformat(),
        "issues": quality(card),
        "pages": pages,
        "stored": card.get("evidence"),
        "requires_human_review": True,
    }
