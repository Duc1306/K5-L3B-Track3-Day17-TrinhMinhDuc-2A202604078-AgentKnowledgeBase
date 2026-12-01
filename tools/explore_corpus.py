"""Part 1 — corpus exploration (not graded code; numbers feed Checkpoint 1).

    python -m tools.explore_corpus
"""
from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations

from kb.crawl import load_pages

COS_THRESHOLD = 0.90
SPREAD_TERMS = ["webgl", "map mode", "combo", "pdf", "3d", "aggregate", "self link",
                "deprecat", "timeline", "layout"]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine(a: Counter, b: Counter) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def main() -> None:
    pages = load_pages()
    print(f"# Corpus: {len(pages)} pages, {sum(len(p['markdown']) for p in pages):,} chars\n")

    print("## Pages per section")
    by_sec = Counter(p["section"] for p in pages)
    print("| section | pages | median chars |\n|---|---:|---:|")
    for sec, n in by_sec.most_common():
        lens = sorted(len(p["markdown"]) for p in pages if p["section"] == sec)
        print(f"| {sec} | {n} | {lens[len(lens) // 2]:,} |")

    print("\n## Longest / shortest pages (chars of markdown body)")
    ranked = sorted(pages, key=lambda p: len(p["markdown"]))
    print("| | slug | section | chars | words |\n|---|---|---|---:|---:|")
    for tag, group in (("longest", ranked[::-1][:5]), ("shortest", ranked[:5])):
        for p in group:
            print(f"| {tag} | {p['slug']} | {p['section']} | {len(p['markdown']):,} | {len(words(p['markdown'])):,} |")

    print(f"\n## Near-duplicate pairs (word-count cosine >= {COS_THRESHOLD})")
    vecs = {p["slug"]: Counter(words(p["markdown"])) for p in pages}
    pairs = []
    for a, b in combinations(pages, 2):
        c = cosine(vecs[a["slug"]], vecs[b["slug"]])
        if c >= COS_THRESHOLD:
            ratio = SequenceMatcher(None, a["markdown"], b["markdown"], autojunk=False).ratio()
            pairs.append((c, ratio, a, b))
    pairs.sort(key=lambda t: -t[0])
    cross = sum(a["section"] != b["section"] for _, _, a, b in pairs)
    print(f"{len(pairs)} pairs ({cross} across different sections)\n")
    print("| page A | page B | same section | cosine | difflib ratio |\n|---|---|---|---:|---:|")
    for c, r, a, b in pairs:
        print(f"| {a['slug']} | {b['slug']} | {a['section'] == b['section']} | {c:.3f} | {r:.3f} |")

    print("\n## API symbols linked from the most pages")
    sym = Counter(s for p in pages for s in p["symbols"])
    print(f"{len(sym)} distinct symbols; {sum(bool(p['symbols']) for p in pages)} pages link at least one\n")
    print("| symbol | pages |\n|---|---:|")
    for s, n in sym.most_common(15):
        print(f"| {s} | {n} |")

    print("\n## How many pages mention a topic (info spread)")
    print("| term | pages | sections |\n|---|---:|---|")
    for term in SPREAD_TERMS:
        hits = [p for p in pages if term in p["markdown"].lower()]
        secs = Counter(p["section"] for p in hits)
        print(f"| {term} | {len(hits)} | {', '.join(f'{s}:{n}' for s, n in secs.most_common())} |")

    print("\n## Link structure")
    n_links = [len(p["links"]) for p in pages]
    inbound = Counter(s for p in pages for s in p["links"])
    print(f"out-links per page: mean {sum(n_links) / len(n_links):.1f}, max {max(n_links)}; "
          f"pages with no out-links: {sum(n == 0 for n in n_links)}")
    print("most linked-to:", ", ".join(f"{s} ({n})" for s, n in inbound.most_common(5)))


if __name__ == "__main__":
    main()
