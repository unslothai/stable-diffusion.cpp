#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright 2026-present the Unsloth AI Inc. team.

"""Refuse a prebuilt release that lacks a platform the previous release had.

The CUDA and Windows arm64 legs may fail without failing the run, so a broken runner image could
publish a release without, say, every Windows CUDA bundle, and Studio users on those hosts would
lose their build with the next pin. This compares the bundle names, with the tag taken out, against
the newest published release.

  gh api "repos/OWNER/REPO/releases?per_page=30" > releases.json
  release_coverage.py --tag TAG --dist dist --releases releases.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def platforms(names, tag: str) -> set[str]:
    """Bundle names without the tag: 'bin-win-cuda12-x64.zip', 'linux-x64-cuda13-newer.tar.gz', ..."""
    prefix = f"sd-{tag}-"
    return {n[len(prefix):] for n in names if n.startswith(prefix) and n.endswith((".zip", ".tar.gz"))}


def previous_release(releases: list[dict], tag: str) -> dict | None:
    """The newest published prebuilt release other than `tag`, or None when there is none."""
    done = [
        r for r in releases
        if not r["draft"] and not r["prerelease"] and r["tag_name"] != tag
        and platforms([a["name"] for a in r["assets"]], r["tag_name"])
    ]
    return max(done, key=lambda r: r["published_at"], default=None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dist", required=True, type=Path)
    ap.add_argument("--releases", required=True, type=Path)
    a = ap.parse_args()

    releases = json.loads(a.releases.read_text(encoding="utf-8"))
    if not isinstance(releases, list):
        print(f"ERROR: {a.releases} is not a list of releases", file=sys.stderr)
        return 1
    built = platforms([p.name for p in a.dist.iterdir() if p.stat().st_size], a.tag)
    prev = previous_release(releases, a.tag)
    if prev is None:
        print(f"no earlier prebuilt release to compare with; {len(built)} bundles built")
        return 0
    before = platforms([x["name"] for x in prev["assets"]], prev["tag_name"])
    for n in sorted(built - before):
        print(f"new: {n}")
    missing = sorted(before - built)
    for n in missing:
        print(f"::error::missing {n}: {prev['tag_name']} has it")
    print(f"{len(before) - len(missing)} of the {len(before)} bundles of {prev['tag_name']} are present")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
