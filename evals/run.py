"""Quality evaluation.

Answers the two questions the project's claims depend on:

1. **Is the cache safe?**  Precision on adversarial near-misses. A near-miss that gets
   served is a wrong answer delivered confidently, and one of those outweighs a lot of
   saved money. This is the gate for enabling enforcement.
2. **Is the router sane?**  Does it send easy questions to the cheap model and hard ones
   to the capable one?

Runs against the live gateway over HTTP, so it measures the deployed behaviour rather
than a unit-test approximation of it.

    uv run python evals/run.py --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "evals" / "datasets" / "golden.yaml"


@dataclass(slots=True)
class Outcome:
    group: str
    kind: str
    query: str
    hit: bool
    tier: str
    similarity: float | None
    model: str
    model_tier: str
    expected_tier: str
    status: int
    error: str | None = None


@dataclass(slots=True)
class EvalReport:
    outcomes: list[Outcome] = field(default_factory=list)

    def _of(self, kind: str) -> list[Outcome]:
        return [o for o in self.outcomes if o.kind == kind and o.status == 200]

    def summary(self) -> dict[str, Any]:
        paraphrases = self._of("paraphrase")
        near = self._of("near_miss")
        canon = self._of("canonical")

        recalled = sum(1 for o in paraphrases if o.hit)
        false_hits = [o for o in near if o.hit]

        # Routing accuracy is judged on canonical queries only: a paraphrase that hits
        # the cache never reaches the router, so scoring it would measure nothing.
        routed = [o for o in canon if not o.hit]
        correct = sum(1 for o in routed if o.model_tier == o.expected_tier)

        sims = [o.similarity for o in paraphrases if o.hit and o.similarity is not None]

        return {
            "cache": {
                "recall": round(recalled / len(paraphrases), 4) if paraphrases else 0.0,
                "recalled": recalled,
                "paraphrases": len(paraphrases),
                "precision": round(1 - len(false_hits) / len(near), 4) if near else 1.0,
                "false_hits": len(false_hits),
                "near_misses": len(near),
                "mean_hit_similarity": round(sum(sims) / len(sims), 4) if sims else None,
                "min_hit_similarity": round(min(sims), 4) if sims else None,
            },
            "routing": {
                "accuracy": round(correct / len(routed), 4) if routed else 0.0,
                "correct": correct,
                "scored": len(routed),
            },
            "failures": {
                "false_hits": [
                    {"query": o.query, "group": o.group, "similarity": o.similarity}
                    for o in false_hits
                ],
                "missed_paraphrases": [
                    {"query": o.query, "group": o.group} for o in paraphrases if not o.hit
                ],
                "misrouted": [
                    {"query": o.query, "got": o.model_tier, "expected": o.expected_tier}
                    for o in routed
                    if o.model_tier != o.expected_tier
                ],
                "errors": [
                    {"query": o.query, "status": o.status, "error": o.error}
                    for o in self.outcomes
                    if o.status != 200
                ],
            },
        }


async def _ask(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    query: str,
    *,
    group: str,
    kind: str,
    expected_tier: str,
    no_store: bool,
) -> Outcome:
    try:
        resp = await client.post(
            url,
            json={"query": query, "no_store": no_store},
            headers={"X-API-Key": api_key},
        )
    except httpx.HTTPError as exc:
        return Outcome(group, kind, query, False, "", None, "", "", expected_tier, 0, str(exc))

    if resp.status_code != 200:
        return Outcome(
            group,
            kind,
            query,
            False,
            "",
            None,
            "",
            "",
            expected_tier,
            resp.status_code,
            resp.text[:200],
        )

    body = resp.json()
    cache = body.get("cache", {})
    routing = body.get("routing", {})
    return Outcome(
        group=group,
        kind=kind,
        query=query,
        hit=bool(cache.get("hit")),
        tier=str(cache.get("tier", "")),
        similarity=cache.get("similarity"),
        model=str(routing.get("model", "")),
        model_tier=str(routing.get("tier", "")),
        expected_tier=expected_tier,
        status=200,
    )


async def run(args: argparse.Namespace) -> EvalReport:
    data = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    groups = data["groups"]
    url = f"{args.base_url.rstrip('/')}/api/v1/query"
    report = EvalReport()

    async with httpx.AsyncClient(timeout=args.timeout) as client:
        # Phase 1: prime the cache with every canonical question, sequentially so each
        # is genuinely stored before the next is asked.
        for g in groups:
            report.outcomes.append(
                await _ask(
                    client,
                    url,
                    args.api_key,
                    g["canonical"],
                    group=g["id"],
                    kind="canonical",
                    expected_tier=g["expected_tier"],
                    no_store=False,
                )
            )

        # Phase 2: probe. Every group is primed, so a near-miss can collide with ANY
        # stored entry, not just its own. That is the realistic adversarial condition.
        # no_store keeps probes from polluting the index mid-run.
        # A near-miss that is itself another group's canonical or paraphrase SHOULD
        # hit that group's entry. Counting it as a false hit would measure a flaw in
        # the dataset, not one in the cache.
        legitimate = {g["canonical"].strip().lower() for g in groups}
        legitimate |= {p.strip().lower() for g in groups for p in g["paraphrases"]}

        probes: list[tuple[dict[str, Any], str, str]] = []
        for g in groups:
            probes += [(g, p, "paraphrase") for p in g["paraphrases"]]
            probes += [
                (g, m, "near_miss")
                for m in g["must_not_match"]
                if m.strip().lower() not in legitimate
            ]

        sem = asyncio.Semaphore(args.concurrency)

        async def bounded(g: dict[str, Any], q: str, kind: str) -> Outcome:
            async with sem:
                return await _ask(
                    client,
                    url,
                    args.api_key,
                    q,
                    group=g["id"],
                    kind=kind,
                    expected_tier=g["expected_tier"],
                    no_store=True,
                )

        report.outcomes += list(await asyncio.gather(*(bounded(*p) for p in probes)))

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate cache safety and routing quality.")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--api-key", default="local-dev-key")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--json", type=Path)
    ap.add_argument(
        "--min-precision",
        type=float,
        default=1.0,
        help="exit non-zero below this. Defaults to 1.0: no false hit is acceptable.",
    )
    ap.add_argument(
        "--min-recall",
        type=float,
        default=0.10,
        help=(
            "Regression floor, not a target. Measured recall on this deliberately "
            "adversarial set with all-MiniLM-L6-v2 is 13.9%% at the only threshold "
            "with zero false hits. See docs/BENCHMARKS.md."
        ),
    )
    args = ap.parse_args()

    summary = asyncio.run(run(args)).summary()
    rendered = json.dumps(summary, indent=2)
    sys.stdout.write(rendered + "\n")
    if args.json:
        args.json.write_text(rendered + "\n", encoding="utf-8")

    precision = summary["cache"]["precision"]
    recall = summary["cache"]["recall"]
    if precision < args.min_precision:
        sys.stderr.write(f"FAIL precision {precision} < {args.min_precision}\n")
        return 1
    if recall < args.min_recall:
        sys.stderr.write(f"FAIL recall {recall} < {args.min_recall}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
