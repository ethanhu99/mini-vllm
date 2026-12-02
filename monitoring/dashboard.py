"""Fetch and display the API's current metrics snapshot."""

import argparse
import json
import sys
from datetime import datetime
from math import isfinite
from time import sleep
from urllib.request import urlopen


def fetch_metrics(url: str) -> dict:
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def format_snapshot(values: dict) -> str:
    total = values.get("kv_cache_total_blocks", 0)
    pool = "Paged KV pool unavailable"
    if total:
        reserved = values["kv_cache_reserved_blocks"]
        pool = (
            f"Paged KV pool  {reserved}/{total} reserved  |  {values['kv_cache_free_blocks']} free"
            f"  |  {values['kv_cache_live_tokens']} live tokens"
            f"  |  {values['kv_cache_capacity_stalls']} capacity stalls"
        )
    status = "loaded" if values.get("model_loaded") else "waiting for a generation request"
    return "\n".join(
        (
            f"MiniVLLM  {datetime.now().astimezone():%H:%M:%S %Z}  |  Model {status}",
            f"Waiting  {values.get('queue_depth', 0)}  |  Active  {values.get('active_requests', 0)}",
            (
                f"Requests  {values['requests']}  |  Failures  {values['failures']}"
                f"  |  Cancellations  {values.get('cancellations', 0)}"
            ),
            pool,
            (
                f"CUDA memory  {values['gpu_memory_allocated_mb']:.1f} MiB allocated"
                f"  |  {values['gpu_memory_peak_mb']:.1f} MiB peak"
            ),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--watch", action="store_true", help="refresh a terminal view")
    parser.add_argument("--interval", type=float, default=1.0, help="watch interval in seconds")
    args = parser.parse_args()
    if not isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be finite and positive")
    if not args.watch:
        print(json.dumps(fetch_metrics(args.url), indent=2))
        return

    try:
        while True:
            try:
                view = format_snapshot(fetch_metrics(args.url))
            except (OSError, ValueError, KeyError) as exc:
                view = f"Metrics unavailable at {args.url}\n{exc}"
            prefix = "\033[2J\033[H" if sys.stdout.isatty() else ""
            print(prefix + view + "\n", flush=True)
            sleep(args.interval)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
