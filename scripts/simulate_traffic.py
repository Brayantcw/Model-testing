"""
Traffic simulator for A/B test demo.

Sends realistic prediction traffic to the serving API to populate
Prometheus metrics and the dashboard with live data.

Usage:
    # Basic — 100 requests with default split
    python scripts/simulate_traffic.py --requests 100

    # Continuous load for 60 seconds
    python scripts/simulate_traffic.py --duration 60 --rps 5

    # Target a deployed endpoint
    python scripts/simulate_traffic.py --url https://your-service.run.app --requests 200
"""

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx
from sklearn.datasets import load_iris
import numpy as np

BASE_URL = "http://localhost:8000"
CLASSES = ["setosa", "versicolor", "virginica"]


@dataclass
class SimStats:
    sent: int = 0
    success: int = 0
    errors: int = 0
    v1_count: int = 0
    v2_count: int = 0
    latencies: list = field(default_factory=list)
    start_time: float = field(default_factory=time.time)

    def record(self, version: str, latency_ms: float, ok: bool):
        self.sent += 1
        if ok:
            self.success += 1
            if version == "v1":
                self.v1_count += 1
            else:
                self.v2_count += 1
            self.latencies.append(latency_ms)
        else:
            self.errors += 1

    def summary(self):
        elapsed = time.time() - self.start_time
        avg_lat = sum(self.latencies) / len(self.latencies) if self.latencies else 0
        p99 = np.percentile(self.latencies, 99) if self.latencies else 0
        total_routed = self.v1_count + self.v2_count or 1
        return {
            "sent": self.sent,
            "success": self.success,
            "errors": self.errors,
            "error_rate": f"{self.errors/max(self.sent,1):.1%}",
            "elapsed_s": round(elapsed, 1),
            "rps": round(self.sent / elapsed, 1),
            "v1_share": f"{self.v1_count/total_routed:.1%}",
            "v2_share": f"{self.v2_count/total_routed:.1%}",
            "avg_latency_ms": round(avg_lat, 2),
            "p99_latency_ms": round(p99, 2),
        }


def load_samples():
    """Load Iris dataset as realistic test samples with ground truth labels."""
    iris = load_iris()
    samples = []
    for features, label_idx in zip(iris.data, iris.target):
        # Add slight noise to make it feel realistic
        noisy = features + np.random.normal(0, 0.05, size=4)
        noisy = np.clip(noisy, 0, 30)
        samples.append({
            "features": noisy.tolist(),
            "true_label": CLASSES[label_idx],
        })
    return samples


async def send_prediction(
    client: httpx.AsyncClient,
    base_url: str,
    sample: dict,
    force_version: Optional[str],
    stats: SimStats,
):
    headers = {}
    if force_version:
        headers["X-Model-Version"] = force_version

    try:
        t0 = time.perf_counter()
        resp = await client.post(
            f"{base_url}/predict",
            json=sample,
            headers=headers,
            timeout=10.0,
        )
        latency = (time.perf_counter() - t0) * 1000

        if resp.status_code == 200:
            data = resp.json()
            stats.record(data["version"], latency, ok=True)
            return data
        else:
            stats.record("unknown", latency, ok=False)
            return None
    except Exception as e:
        stats.record("unknown", 0, ok=False)
        print(f"  ✗ Error: {e}")
        return None


async def run_fixed_requests(
    base_url: str,
    n_requests: int,
    concurrency: int,
    force_version: Optional[str],
    stats: SimStats,
):
    samples = load_samples()
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_send(client, sample):
        async with semaphore:
            return await send_prediction(client, base_url, sample, force_version, stats)

    async with httpx.AsyncClient() as client:
        tasks = [
            bounded_send(client, random.choice(samples))
            for _ in range(n_requests)
        ]
        results = await asyncio.gather(*tasks)

    return results


async def run_continuous(
    base_url: str,
    duration_s: float,
    rps: float,
    force_version: Optional[str],
    stats: SimStats,
):
    samples = load_samples()
    interval = 1.0 / rps
    end_time = time.time() + duration_s

    async with httpx.AsyncClient() as client:
        while time.time() < end_time:
            sample = random.choice(samples)
            asyncio.create_task(
                send_prediction(client, base_url, sample, force_version, stats)
            )
            await asyncio.sleep(interval)

        # Wait for in-flight requests
        await asyncio.sleep(1.0)


def print_progress(stats: SimStats, interval_s: float = 5.0):
    """Print periodic progress bar."""
    s = stats.summary()
    bar = "█" * min(int(stats.success / max(stats.sent, 1) * 30), 30)
    print(
        f"\r  [{bar:<30}] {stats.sent} sent | "
        f"v1={stats.v1_count} v2={stats.v2_count} | "
        f"err={stats.errors} | "
        f"avg={s['avg_latency_ms']:.0f}ms",
        end="",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="A/B Test Traffic Simulator")
    parser.add_argument("--url", default=BASE_URL, help="Serving API base URL")
    parser.add_argument("--requests", type=int, default=100, help="Number of requests (fixed mode)")
    parser.add_argument("--duration", type=float, help="Duration in seconds (continuous mode)")
    parser.add_argument("--rps", type=float, default=5.0, help="Requests per second (continuous mode)")
    parser.add_argument("--concurrency", type=int, default=10, help="Max concurrent requests")
    parser.add_argument("--force-version", choices=["v1", "v2"], help="Force a specific model version")
    parser.add_argument("--json", action="store_true", help="Output summary as JSON")
    args = parser.parse_args()

    stats = SimStats()

    print(f"\n{'━'*60}")
    print(f"  Iris A/B Test Traffic Simulator")
    print(f"{'━'*60}")
    print(f"  Target:   {args.url}")
    if args.duration:
        print(f"  Mode:     continuous ({args.duration}s @ {args.rps} req/s)")
    else:
        print(f"  Mode:     fixed ({args.requests} requests, concurrency={args.concurrency})")
    if args.force_version:
        print(f"  Forcing:  model {args.force_version}")
    print()

    try:
        if args.duration:
            asyncio.run(run_continuous(args.url, args.duration, args.rps, args.force_version, stats))
        else:
            asyncio.run(run_fixed_requests(args.url, args.requests, args.concurrency, args.force_version, stats))
    except KeyboardInterrupt:
        print("\n  Interrupted")

    summary = stats.summary()
    print(f"\n\n{'━'*60}")
    print(f"  Simulation Complete")
    print(f"{'━'*60}")
    for k, v in summary.items():
        print(f"  {k:<22} {v}")
    print()

    if args.json:
        print(json.dumps(summary, indent=2))

    return 0 if stats.errors == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
