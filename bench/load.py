"""Load generator for the gateway.

Produces the p50/p95/p99 and cost table that backs the project's claims. Deliberately
simple and dependency-light: it drives the real HTTP surface, so what it measures is
what a client would actually experience, including middleware and serialization.

Usage:
    uv run python bench/load.py --requests 500 --concurrency 20
    uv run python bench/load.py --no-cache-baseline   # measure the uncached control
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "evals" / "datasets" / "golden.yaml"


@dataclass(slots=True)
class Sample:
    latency_ms: float
    status: int
    cache_tier: str = "unknown"
    model: str = ""
    cost_usd: float = 0.0
    baseline_usd: float = 0.0
    coalesced: bool = False
    error: str | None = None


@dataclass(slots=True)
class Report:
    samples: list[Sample] = field(default_factory=list)
    wall_s: float = 0.0

    @property
    def ok(self) -> list[Sample]:
        return [s for s in self.samples if s.status == 200]

    def percentile(self, p: float) -> float:
        lat = sorted(s.latency_ms for s in self.ok)
        if not lat:
            return 0.0
        # Nearest-rank; with a few hundred samples the interpolation nicety is noise.
        idx = min(len(lat) - 1, max(0, round(p / 100 * len(lat)) - 1))
        return lat[idx]

    def to_dict(self) -> dict[str, Any]:
        ok = self.ok
        n = len(ok)
        tiers: dict[str, int] = {}
        models: dict[str, int] = {}
        for s in ok:
            tiers[s.cache_tier] = tiers.get(s.cache_tier, 0) + 1
            if s.model:
                models[s.model] = models.get(s.model, 0) + 1
        hits = sum(v for k, v in tiers.items() if k != "miss")
        actual = sum(s.cost_usd for s in ok)
        baseline = sum(s.baseline_usd for s in ok)
        return {
            "requests": len(self.samples),
            "succeeded": n,
            "failed": len(self.samples) - n,
            "wall_s": round(self.wall_s, 2),
            "throughput_rps": round(n / self.wall_s, 1) if self.wall_s else 0.0,
            "latency_ms": {
                "p50": round(self.percentile(50), 1),
                "p95": round(self.percentile(95), 1),
                "p99": round(self.percentile(99), 1),
                "avg": round(statistics.fmean(s.latency_ms for s in ok), 1) if n else 0.0,
                "max": round(max((s.latency_ms for s in ok), default=0.0), 1),
            },
            "cache": {
                "hit_ratio": round(hits / n, 4) if n else 0.0,
                "by_tier": tiers,
                "coalesced": sum(1 for s in ok if s.coalesced),
            },
            "cost": {
                "actual_usd": round(actual, 6),
                "baseline_usd": round(baseline, 6),
                "saved_usd": round(baseline - actual, 6),
                "saved_pct": round((baseline - actual) / baseline * 100, 2) if baseline else 0.0,
            },
            "models": models,
        }


def build_workload(total: int, repeat_ratio: float, seed: int) -> list[str]:
    """A realistic mix: a Zipf-ish head of repeated questions plus a long tail.

    Uniformly random unique queries would report a ~0% hit rate and prove nothing;
    real traffic repeats, which is the entire premise of the cache.
    """
    rng = random.Random(seed)
    data = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    canonical = [g["canonical"] for g in data["groups"]]
    paraphrases = [p for g in data["groups"] for p in g["paraphrases"]]

    head = canonical + paraphrases
    workload: list[str] = []
    for _ in range(total):
        if rng.random() < repeat_ratio:
            workload.append(rng.choice(head))
        else:
            # Tail: a unique question that cannot hit, so the numbers stay honest.
            workload.append(f"Explain configuration option {rng.randrange(10**6)} in detail.")
    rng.shuffle(workload)
    return workload


async def _one(
    client: httpx.AsyncClient, url: str, query: str, api_key: str, no_cache: bool
) -> Sample:
    started = time.perf_counter()
    try:
        resp = await client.post(
            url,
            json={"query": query, "no_cache": no_cache},
            headers={"X-API-Key": api_key},
        )
    except httpx.HTTPError as exc:
        return Sample(
            latency_ms=(time.perf_counter() - started) * 1000, status=0, error=type(exc).__name__
        )

    elapsed = (time.perf_counter() - started) * 1000
    if resp.status_code != 200:
        return Sample(latency_ms=elapsed, status=resp.status_code, error=resp.text[:200])

    body = resp.json()
    return Sample(
        latency_ms=elapsed,
        status=200,
        cache_tier=body.get("cache", {}).get("tier", "unknown"),
        model=body.get("routing", {}).get("model", ""),
        cost_usd=float(body.get("cost", {}).get("actual_usd", 0.0)),
        baseline_usd=float(body.get("cost", {}).get("baseline_usd", 0.0)),
        coalesced=bool(body.get("coalesced", False)),
    )


async def run(args: argparse.Namespace) -> Report:
    workload = build_workload(args.requests, args.repeat_ratio, args.seed)
    url = f"{args.base_url.rstrip('/')}/api/v1/query"
    sem = asyncio.Semaphore(args.concurrency)
    report = Report()

    limits = httpx.Limits(max_connections=args.concurrency * 2)
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        if args.warmup:
            with contextlib.suppress(httpx.HTTPError):
                await _one(client, url, "warmup query", args.api_key, True)

        async def bounded(q: str) -> Sample:
            async with sem:
                return await _one(client, url, q, args.api_key, args.no_cache_baseline)

        started = time.perf_counter()
        report.samples = list(await asyncio.gather(*(bounded(q) for q in workload)))
        report.wall_s = time.perf_counter() - started

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Load test the semcache gateway.")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--api-key", default="local-dev-key")
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--repeat-ratio", type=float, default=0.75, help="share drawn from the head")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--warmup", action="store_true", default=True)
    ap.add_argument(
        "--no-cache-baseline",
        action="store_true",
        help="send no_cache=true on every request, to measure the uncached control",
    )
    ap.add_argument("--json", type=Path, help="write the report here")
    args = ap.parse_args()

    report = asyncio.run(run(args))
    result = report.to_dict()
    result["config"] = {
        "requests": args.requests,
        "concurrency": args.concurrency,
        "repeat_ratio": args.repeat_ratio,
        "no_cache_baseline": args.no_cache_baseline,
    }

    rendered = json.dumps(result, indent=2)
    sys.stdout.write(rendered + "\n")
    if args.json:
        args.json.write_text(rendered + "\n", encoding="utf-8")

    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
