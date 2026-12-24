"""Reproduce the redistributable snapshots offline from a verified directory.

No source package is installed, evaluated, or imported. Only data is read.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import yaml
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_stackfinder.validation import validated

DEST = ROOT / "ai_stackfinder/resources/catalog"
DATA = ROOT / "data"
LOCK = json.loads((DATA / "sources.lock.json").read_text(encoding="utf-8"))["files"]


def text(s, limit=500):
    value = "".join(" " if unicodedata.category(c) in {"Cf", "Cc"} else c for c in str(s or ""))
    return " ".join(value.split())[:limit]


def link(value):
    """Keep only https links. No credentials, referral query strings or fragments."""
    if not isinstance(value, str) or not value.startswith("https://"):
        return ""
    try:
        parts = urlsplit(value)
        if (
            not parts.hostname
            or parts.username is not None
            or not parts.hostname.isascii()
            or not re.fullmatch(r"[a-zA-Z0-9._-]+", parts.netloc)
            or re.search(r'[\s\\<>"\x00-\x1f]', parts.path)
        ):
            return ""
        return urlunsplit(("https", parts.netloc, parts.path, "", ""))
    except ValueError:
        return ""


def shortkey(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:20]


def dump(r):
    return json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    records = validated(records)
    path.write_text("".join(dump(x) + "\n" for x in records), encoding="utf-8")
    print(path.name, len(records))


def make(
    source,
    key,
    name,
    summary,
    url,
    kind,
    areas,
    *,
    tags=(),
    mode="unknown",
    cost="unknown",
    archived=False,
    license_hint=None,
    **extra,
):
    result = {
        "id": source + ":" + key,
        "name": text(name, 180),
        "kind": kind,
        "summary": text(summary),
        "areas": sorted(set(areas)),
        "mode": mode,
        "cost": cost,
        "url": link(url),
        "tags": sorted({text(t, 96) for t in tags if t}),
    }
    if archived:
        result["archived"] = True
    if license_hint:
        result["license_hint"] = text(license_hint, 120)
    result.update({k: v for k, v in extra.items() if v not in (None, "", [], {})})
    return result


RULES = {
    "languages": r"compiler|runtime|interpreter|programming language",
    "algorithms": r"algorithm|data structures?",
    "architecture": r"architecture|design pattern|microservice",
    "frontend": r"ui|frontend|web development|front.end|react|css",
    "backend": r"server|backend|baas|microservices?",
    "data": r"database|storage|sql|postgres|nosql|backup|redis|cache",
    "network": r"dns|network|p2p|messaging|communication|http|proxy|vpn",
    "integration": r"api|apis|sdk|integration|gateway|webhook|grpc",
    "ai": r"llm|llms|ai|machine learning|inference|embedding|gpt|agent|rag",
    "security": r"auth|authentication|identity|security|privacy|password|access control",
    "analytics": r"analytics|analysis|visualization|etl|data science",
    "media": r"modeling|video|graphics|audio|multimedia|image|3d|design tools",
    "games": r"gaming|game|games",
    "automation": r"automation|workflows?|orchestration",
    "testing": r"testing|tests?|test runner|qa|lint|linter",
    "infra": r"cluster|docker|devops|container|ci|cd|kubernetes|hosting|cloud|deployment",
    "monitoring": r"monitoring|observability|logging|tracing|metrics|debugging",
    "management": r"collaboration|productivity|project management|wiki|documentation",
    "embedded": r"embedded|iot|microcontroller|firmware",
}
PATTERNS = {k: re.compile(r"\b(?:" + v + r")\b", re.IGNORECASE) for k, v in RULES.items()}


def classify(s, *defaults):
    matched = [k for k, p in PATTERNS.items() if p.search(s)]
    return sorted(set(matched).union(defaults)) or ["developer"]


def oss(folder):
    for x in read(folder, "oss--data__tools.json"):
        fallback = "https://github.com/i-ayushsingh/oss-tools-dataset"
        yield make(
            "oss",
            x["id"],
            x["name"],
            x["description"],
            link(x["website_url"]) or link(x["github_url"]) or fallback,
            "project",
            classify(x["description"]),
            tags=x["language"] or (),
            archived=x["is_archived"],
            license_hint=", ".join(x["license"] or []),
            repo=link(x["github_url"]),
            pricing_hint=x["pricing_type"],
            self_hosting_hint=x["is_self_hosted"],
        )


def alt(folder):
    items = read(folder, "alt--data__tools.json")
    keys = {x["slug"] for x in items}
    for x in items:
        tags = [x["category"], *(x.get("tags") or [])]
        yield make(
            "alt",
            x["slug"],
            x["name"],
            x["description"],
            link(x["website"]) or "https://github.com/altstackHQ/altstack-data",
            "product",
            classify(x["category"] + " " + x["description"]),
            tags=tags,
            license_hint=x.get("license"),
            pricing_hint=x.get("pricing_model"),
            repo=link("https://github.com/" + x["github_repo"]) if x.get("github_repo") else "",
            alternatives=["alt:" + k for k in x.get("alternatives", []) if k in keys],
            unverified_names=[text(k) for k in x.get("alternatives", []) if k not in keys],
        )


def dev(folder):
    kinds = {
        "cli": "cli",
        "api": "api",
        "ai": "tool",
        "testing": "tool",
        "cloud": "service",
        "boilerplate": "template",
        "perks": "offer",
        "contributors": "community",
    }
    for x in read(folder, "dev--site__data.json")["resources"]:
        t = x["type"]
        page = link(x.get("url")) or link(x.get("repo"))
        defaults = {"api": "integration", "ai": "ai", "testing": "testing", "cloud": "infra"}
        yield make(
            "dev",
            shortkey(t, x["name"], page),
            x["name"],
            x["description"],
            page or "https://github.com/RitualDev-Lab/DevShelf",
            kinds[t],
            classify(x["category"] + " " + x["description"], defaults.get(t, "developer")),
            tags=[x["category"], x.get("section")],
            license_hint=x.get("license"),
            repo=link(x.get("repo")),
            mode="cloud" if t == "cloud" else "unknown",
            listing_only=t in {"perks", "contributors"},
        )


def cncf(folder):
    tree = yaml.safe_load((folder / "cncf--landscape.yml").read_text(encoding="utf-8"))
    seen = set()
    for group in tree["landscape"]:
        area = group["name"]
        if area in {"Special", "CNCF Members"}:
            continue
        for sub in group["subcategories"]:
            cat = sub["name"]
            for x in sub.get("items") or []:
                label = x["name"]
                url = link(x["homepage_url"]) or link(x.get("repo_url"))
                key = shortkey(area, cat, label, url)
                if key in seen:
                    continue
                seen.add(key)
                yield make(
                    "cncf",
                    key,
                    label,
                    area + " / " + cat,
                    url or "https://landscape.cncf.io/",
                    "product",
                    classify(area + " " + cat, "infra"),
                    tags=(area, cat),
                    repo=link(x.get("repo_url")),
                )


def models(folder):
    for code, p in read(folder, "models--api.json").items():
        for mid, x in p["models"].items():
            mod = x.get("modalities") or {}
            hints = [x.get("family"), x.get("type"), mid, p["name"]]
            hints += ["input " + str(f) for f in mod.get("input", [])]
            hints += ["output " + str(f) for f in mod.get("output", [])]
            if x.get("reasoning"):
                hints.append("reasoning")
            if x.get("tool_call"):
                hints.append("tool calling")
            yield make(
                "models",
                shortkey(code, mid),
                x["name"] + " · " + p["name"],
                mid,
                link(p.get("doc")) or "https://models.dev/",
                "model",
                ["ai"],
                tags=hints,
                archived=x.get("status") == "deprecated",
                provider=code,
                model_id=mid,
                open_weights_hint=x.get("open_weights"),
            )


def langs(folder):
    languages = yaml.safe_load(
        (folder / "lang--lib__linguist__languages.yml").read_text(encoding="utf-8")
    )
    for name, row in languages.items():
        yield make(
            "lang",
            str(row["language_id"]),
            name,
            row["type"] + " language",
            "https://github.com/github-linguist/linguist/blob/main/lib/linguist/languages.yml",
            "language" if row["type"] == "programming" else "format",
            ["languages"],
            tags=[row["type"], *row.get("aliases", []), *row.get("extensions", [])],
        )


def markdown_links(raw):
    for token in MarkdownIt().parse(raw):
        if token.type != "inline":
            continue
        label = []
        target = None
        for child in token.children or ():
            if child.type == "link_open":
                target = child.attrGet("href")
                label = []
            elif child.type == "link_close" and target:
                yield "".join(label), target
                target = None
            elif target and child.type in ("text", "code_inline"):
                label.append(child.content)


def algorithms(folder):
    for name, path in markdown_links((folder / "alg--DIRECTORY.md").read_text(encoding="utf-8")):
        if not path.endswith(".py") or ":" in path or ".." in path.split("/"):
            continue
        group = path.split("/")[0].replace("_", " ")
        yield make(
            "alg",
            shortkey(path),
            name,
            group,
            "https://github.com/TheAlgorithms/Python/blob/master/" + path,
            "algorithm",
            ["algorithms"],
            tags=[group, "Python"],
            mode="method",
        )


def designs(folder):
    # Extract the module index only. Do not execute builds or resolve XML entities.
    pom = (folder / "design--pom.xml").read_text(encoding="utf-8")
    for path in re.findall(r"<module>([a-zA-Z0-9-]+)</module>", pom):
        yield make(
            "design",
            path,
            path.replace("-", " "),
            "Design pattern example in Java",
            "https://github.com/iluwatar/java-design-patterns/tree/master/" + path,
            "pattern",
            ["architecture"],
            tags=["Java"],
            mode="method",
        )


def compose(folder):
    raw = (folder / "compose--README.md").read_text(encoding="utf-8")
    for name, path in markdown_links(raw):
        if not re.fullmatch(
            r"(?:https://github.com/docker/awesome-compose/tree/master/)?[\w-]+", path
        ):
            continue
        key = path.rsplit("/", 1)[-1].lower()
        url = (
            path
            if path.startswith("https://")
            else "https://github.com/docker/awesome-compose/tree/master/" + path
        )
        yield make(
            "compose",
            key,
            name,
            "Docker Compose example. Verify versions before use.",
            url,
            "example",
            classify(name, "infra"),
            tags=["Docker Compose"],
            mode="server",
            components=[x.strip() for x in name.split("/")],
            cost="conditional",
        )


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def write_training(folder):
    # Preserve the project-year join, omit owner names, normalize package names (PEP 503).
    files = ("jet--processed__requirements_history.txt", "jet--benchmark__benchmark.txt")
    ids = {}
    stats = collections.Counter()
    for index, file in enumerate(files):
        rows = []
        for line in (folder / file).read_text(encoding="utf-8").splitlines():
            ref, raw = line.split(";", 1)
            project, date = ref.rsplit("/", 1)
            if index and project not in ids:
                raise ValueError("benchmark contains unknown project")
            ident = ids.setdefault(project, len(ids))
            names = set()
            for item in raw.split(","):
                value = item.removesuffix(":1").lower()
                if not re.fullmatch(r"[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?", value):
                    stats["invalid_package_tokens"] += 1
                    continue
                names.add(re.sub(r"[-_.]+", "-", value))
            rows.append([int(date[:4]), ident, sorted(names)])
        dest = DATA / "training" / ("next.jsonl.gz" if index else "history.jsonl.gz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (
            dest.open("wb") as buffer,
            gzip.GzipFile(filename="", fileobj=buffer, mode="wb", mtime=0) as f,
        ):
            for r in sorted(rows):
                f.write((dump(r) + "\n").encode())
        stats[dest.name] = len(rows)
    print("training", dict(stats))


def main(folder):
    for name, spec in LOCK.items():
        b = (folder / name).read_bytes()
        if len(b) != spec["bytes"] or hashlib.sha256(b).hexdigest() != spec["sha256"]:
            raise ValueError(f"{name}: input does not match data/sources.lock.json")
    for name in ("oss", "dev", "jet", "lang", "alg", "design", "models", "compose"):
        original = folder / (name + "--LICENSE" + (".md" if name in {"alg", "design"} else ""))
        path = DATA / "licenses" / (name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(original.read_text(encoding="utf-8-sig").strip() + "\n", encoding="utf-8")
    for source in (oss, alt, dev, cncf, models, langs, algorithms, designs, compose):
        save(DEST / (source.__name__ + ".jsonl"), source(folder))
    write_training(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
