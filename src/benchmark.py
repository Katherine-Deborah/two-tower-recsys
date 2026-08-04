"""
Latency benchmark for the /recommend endpoint.

Fires N requests at C concurrent workers against a running API instance,
sampling real user IDs from the mappings artifact, and reports end-to-end
client-side latency percentiles + throughput.

Usage:
    make serve                      # in one terminal
    python -m src.benchmark         # in another
    python -m src.benchmark --requests 2000 --concurrency 32
"""

import argparse
import asyncio
import json
import random
import statistics
import time

import httpx


async def worker(
    client: httpx.AsyncClient, base_url: str, user_ids: list[str],
    n: int, latencies: list[float], errors: list[int],
) -> None:
    for _ in range(n):
        user_id = random.choice(user_ids)
        t0 = time.perf_counter()
        resp = await client.post(f"{base_url}/recommend", json={"user_id": user_id, "top_k": 10})
        elapsed = (time.perf_counter() - t0) * 1000
        if resp.status_code == 200:
            latencies.append(elapsed)
        else:
            errors.append(resp.status_code)


async def run_benchmark(
    base_url: str, mappings_path: str, n_requests: int, concurrency: int, warmup: int,
) -> dict:
    with open(mappings_path) as f:
        user_ids = list(json.load(f)["user2id"].keys())
    print(f"[bench] {len(user_ids):,} known users | {n_requests} requests @ {concurrency} concurrent")

    async with httpx.AsyncClient(timeout=30.0) as client:
        health = await client.get(f"{base_url}/health")
        health.raise_for_status()

        # Warm-up (first requests pay device/cache warm-up costs)
        for _ in range(warmup):
            await client.post(f"{base_url}/recommend",
                              json={"user_id": random.choice(user_ids), "top_k": 10})

        latencies: list[float] = []
        errors: list[int] = []
        per_worker = n_requests // concurrency
        t0 = time.perf_counter()
        await asyncio.gather(*[
            worker(client, base_url, user_ids, per_worker, latencies, errors)
            for _ in range(concurrency)
        ])
        wall = time.perf_counter() - t0

    latencies.sort()
    q = statistics.quantiles(latencies, n=100)
    results = {
        "requests": len(latencies),
        "errors": len(errors),
        "concurrency": concurrency,
        "throughput_rps": round(len(latencies) / wall, 1),
        "p50_ms": round(q[49], 1),
        "p95_ms": round(q[94], 1),
        "p99_ms": round(q[98], 1),
        "max_ms": round(latencies[-1], 1),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--mappings", default="artifacts/mappings/two-tower-v1_mappings.json")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    results = asyncio.run(run_benchmark(
        args.base_url, args.mappings, args.requests, args.concurrency, args.warmup
    ))
    print(json.dumps(results, indent=2))
    print(
        f"\n| Requests | Concurrency | Throughput | p50 | p95 | p99 |\n"
        f"|---|---|---|---|---|---|\n"
        f"| {results['requests']} | {results['concurrency']} | "
        f"{results['throughput_rps']} req/s | {results['p50_ms']} ms | "
        f"{results['p95_ms']} ms | {results['p99_ms']} ms |"
    )


if __name__ == "__main__":
    main()
