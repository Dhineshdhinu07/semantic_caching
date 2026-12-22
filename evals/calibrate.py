"""Threshold calibration.

Answers the question every semantic cache deployment has to answer and most answer by
guessing: *what similarity threshold should we run at?*

Runs offline against the real embedder and the real verifier — no HTTP, no provider,
no Redis — so the sweep is fast and reproducible. It reports precision and recall at
each candidate threshold, and separately reports what the verification gate is worth,
by running the same sweep with the gate disabled.

    uv run python evals/calibrate.py
    uv run python evals/calibrate.py --backend hash
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from semcache.cache.base import CacheEntry
from semcache.cache.verify import SemanticVerifier
from semcache.config import CacheSettings, EmbeddingSettings, Settings
from semcache.embeddings import build_embedder
from semcache.types import ModelTier, TenantId, Usage, Vector

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "evals" / "datasets" / "golden.yaml"


@dataclass(slots=True)
class Probe:
    text: str
    group: str
    kind: str  # "paraphrase" | "near_miss"


def cosine(a: Vector, b: Vector) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


def _entry(query: str) -> CacheEntry:
    return CacheEntry(
        key="k",
        tenant_id=TenantId("t"),
        query=query,
        normalized_query=query.lower(),
        answer="cached answer",
        model="m",
        tier=ModelTier.SMALL,
        usage=Usage(1, 1),
        cost_usd=0.0,
    )


def load_dataset() -> tuple[list[tuple[str, str]], list[Probe]]:
    """Returns (canonicals, probes).

    Near-misses that are themselves another group's canonical or paraphrase are
    dropped: such a query SHOULD hit its own group's entry, so counting it as a false
    hit measures a flaw in the dataset rather than one in the cache.
    """
    data = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    groups = data["groups"]

    canonicals = [(g["id"], g["canonical"]) for g in groups]
    legitimate = {g["canonical"].strip().lower() for g in groups}
    legitimate |= {p.strip().lower() for g in groups for p in g["paraphrases"]}

    probes: list[Probe] = []
    for g in groups:
        probes += [Probe(p, g["id"], "paraphrase") for p in g["paraphrases"]]
        for m in g["must_not_match"]:
            if m.strip().lower() in legitimate:
                continue  # legitimately answerable from another group
            probes.append(Probe(m, g["id"], "near_miss"))
    return canonicals, probes


async def run(args: argparse.Namespace) -> dict[str, Any]:
    canonicals, probes = load_dataset()

    settings = Settings(
        embedding=EmbeddingSettings(backend=args.backend, warmup_on_startup=False),
        cache=CacheSettings(),
    ).calibrated()
    embedder = build_embedder(settings)
    verifier = SemanticVerifier(settings.cache)

    canon_vecs = await embedder.embed([q for _, q in canonicals])
    probe_vecs = await embedder.embed([p.text for p in probes])

    # Nearest canonical for each probe, computed once; the sweep only moves the cut.
    nearest: list[tuple[Probe, str, str, float]] = []
    for probe, pv in zip(probes, probe_vecs, strict=True):
        best_i, best_sim = 0, -1.0
        for i, cv in enumerate(canon_vecs):
            sim = cosine(pv, cv)
            if sim > best_sim:
                best_i, best_sim = i, sim
        gid, ctext = canonicals[best_i]
        nearest.append((probe, gid, ctext, best_sim))

    rows: list[dict[str, Any]] = []
    for threshold in args.thresholds:
        for gate in (True, False):
            tp = fp = fn = 0
            for probe, matched_group, ctext, sim in nearest:
                hit = sim >= threshold
                if hit and gate:
                    hit = (await verifier.verify(probe.text, _entry(ctext), sim)).passed
                if probe.kind == "paraphrase":
                    # A paraphrase only counts as recalled if it matched ITS OWN group.
                    if hit and matched_group == probe.group:
                        tp += 1
                    else:
                        fn += 1
                elif hit:
                    fp += 1
            precision = tp / (tp + fp) if (tp + fp) else 1.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            rows.append(
                {
                    "threshold": round(threshold, 3),
                    "gate": gate,
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                    "false_hits": fp,
                    "recalled": tp,
                }
            )

    await embedder.aclose()

    gated = [r for r in rows if r["gate"]]
    safe = [r for r in gated if r["false_hits"] == 0]
    best = max(safe, key=lambda r: r["recall"]) if safe else None

    return {
        "backend": embedder.name,
        "dimensions": embedder.dimensions,
        "dataset": {
            "canonicals": len(canonicals),
            "paraphrases": sum(1 for p in probes if p.kind == "paraphrase"),
            "near_misses": sum(1 for p in probes if p.kind == "near_miss"),
        },
        "sweep": rows,
        "recommended": best,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate the semantic similarity threshold.")
    ap.add_argument(
        "--backend", default="sentence_transformers", choices=["sentence_transformers", "hash"]
    )
    ap.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.70, 0.75, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94],
    )
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    result = asyncio.run(run(args))

    d = result["dataset"]
    sys.stdout.write(
        f"\n{result['backend']} ({result['dimensions']}d) — "
        f"{d['canonicals']} canonicals, {d['paraphrases']} paraphrases, "
        f"{d['near_misses']} near-misses\n\n"
    )
    sys.stdout.write(
        f"{'thresh':>7}  {'gate':>5}  {'prec':>6}  {'recall':>6}  {'f1':>6}  {'false':>5}\n"
    )
    sys.stdout.write("-" * 46 + "\n")
    for row in result["sweep"]:
        sys.stdout.write(
            f"{row['threshold']:>7.2f}  {'on' if row['gate'] else 'off':>5}  "
            f"{row['precision']:>6.3f}  {row['recall']:>6.3f}  {row['f1']:>6.3f}  "
            f"{row['false_hits']:>5}\n"
        )
    rec = result["recommended"]
    if rec:
        sys.stdout.write(
            f"\nrecommended: threshold {rec['threshold']} "
            f"(recall {rec['recall']:.1%}, zero false hits)\n"
        )
    else:
        sys.stdout.write("\nNo threshold achieved zero false hits. Do not enable enforcement.\n")

    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
