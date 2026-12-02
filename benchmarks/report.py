"""Export CSV tables and figures from shared benchmark captures."""

import argparse
import csv
import hashlib
import json
from itertools import chain
from pathlib import Path

MODE_LABELS = {
    "serialized": "Serialized",
    "microbatch": "Fixed microbatch",
    "continuous": "Continuous dense",
    "continuous-paged": "Paged FP16",
    "paged-bf16": "Paged BF16",
    "paged-int8": "Paged INT8",
    "paged-int4": "Paged INT4",
}
SUMMARY_FIELDS = (
    "source",
    "mode",
    "protocol",
    "case",
    "client_concurrency",
    "offered_requests_per_second",
    "status",
    "error",
    "warmup_failures",
    "requests",
    "completed",
    "failures",
    "median_output_tokens_per_second",
    "median_completed_requests_per_second",
    "p50_latency_seconds",
    "p95_latency_seconds",
    "p95_engine_queue_seconds",
    "p95_client_queue_seconds",
    "p95_engine_ttft_seconds",
    "p95_time_to_first_text_seconds",
    "p95_inter_token_seconds",
    "max_allocated_bytes",
    "max_reserved_bytes",
    "mean_gpu_utilization_percent",
    "peak_reserved_blocks",
    "capacity_stalls",
)
REQUEST_FIELDS = (
    "source",
    "mode",
    "protocol",
    "case",
    "phase",
    "trial",
    "request_id",
    "server_request_id",
    "max_tokens",
    "input_tokens",
    "output_tokens",
    "http_status",
    "finish_reason",
    "error",
    "scheduled_offset_seconds",
    "client_enqueued_offset_seconds",
    "started_offset_seconds",
    "engine_submitted_offset_seconds",
    "prefill_started_offset_seconds",
    "sampled_token_offsets_seconds",
    "time_to_first_text_seconds",
    "latency_seconds",
)


def read_capture(path: Path) -> tuple[dict, dict]:
    content = path.read_bytes()
    report = json.loads(content)
    return report, {
        "path": str(path),
        "sha256": hashlib.sha256(content).hexdigest(),
        "format_version": report["format_version"],
        "metadata": report["metadata"],
        "run_config": report.get("run_config", {}),
    }


def cases(report: dict):
    scenarios = report["workload"].get("scenarios") or [
        {"name": "burst", "requests": report["workload"]["requests"]}
    ]
    for mode, bundle in report["serving"].items():
        for scenario in scenarios:
            name = scenario["name"]
            recorded = bundle.get("scenarios", {"burst": bundle})
            result = recorded.get(
                name,
                {"status": bundle["status"], "error": bundle.get("error") or bundle.get("reason")},
            )
            yield mode, scenario, result


def tables(sources: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    summaries, requests = [], []
    for source, report in sources.items():
        for mode, scenario, result in cases(report):
            common = {
                "source": source,
                "case": scenario["name"],
                "mode": mode,
                "protocol": report.get("run_config", {}).get("http_protocol", "json"),
            }
            summary = result.get("summary", {})
            warmups = result.get("warmup_failures", [])
            summaries.append(
                {
                    **common,
                    **summary,
                    **summary.get("gpu_memory", {}),
                    **summary.get("kv_cache", {}),
                    "client_concurrency": scenario.get("client_concurrency"),
                    "offered_requests_per_second": scenario.get("offered_requests_per_second"),
                    "status": result["status"],
                    "error": result.get("error"),
                    "warmup_failures": len(warmups),
                    "mean_gpu_utilization_percent": summary.get("gpu_utilization", {}).get(
                        "mean_percent"
                    ),
                }
            )
            caps = {row["request_id"]: row["max_tokens"] for row in scenario["requests"]}
            measured = (
                ("measured", index, row)
                for index, trial in enumerate(result.get("trials", []), 1)
                for row in trial["requests"]
            )
            for phase, trial, row in chain(measured, (("warmup", r["warmup"], r) for r in warmups)):
                requests.append(
                    {
                        **common,
                        **row,
                        "phase": phase,
                        "trial": trial,
                        "max_tokens": caps.get(row["request_id"]),
                        "sampled_token_offsets_seconds": json.dumps(
                            row.get("sampled_token_offsets_seconds", [])
                        ),
                    }
                )
    return summaries, requests


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def find_overlap(report: dict) -> tuple[dict, dict, dict]:
    eligible = list(cases(report))
    eligible.sort(
        key=lambda item: (item[0] != "continuous-paged", item[1]["name"] != "arrivals-12")
    )
    for mode, scenario, result in eligible:
        if not mode.startswith("continuous") and not mode.startswith("paged-"):
            continue
        for trial, data in enumerate(result.get("trials", []), 1):
            rows = [
                r
                for r in data["requests"]
                if not r["error"] and r.get("sampled_token_offsets_seconds")
            ]
            for earlier in rows:
                first, last = (
                    earlier["sampled_token_offsets_seconds"][0],
                    earlier["sampled_token_offsets_seconds"][-1],
                )
                for later in rows:
                    if (
                        first
                        < later["engine_submitted_offset_seconds"]
                        <= later["prefill_started_offset_seconds"]
                        <= later["sampled_token_offsets_seconds"][0]
                        < last
                    ):
                        return (
                            {
                                "mode": mode,
                                "case": scenario["name"],
                                "trial": trial,
                                "earlier_request": earlier["request_id"],
                                "later_request": later["request_id"],
                            },
                            earlier,
                            later,
                        )
    raise ValueError(
        "the timeline capture contains no request admitted during another request's decode"
    )


def plot_concurrency(plt, rows: list[dict], output: Path) -> None:
    plotted = [r for r in rows if r["source"] == "sweep" and r["client_concurrency"] is not None]
    levels = sorted({r["client_concurrency"] for r in plotted})
    modes = list(dict.fromkeys(r["mode"] for r in plotted))
    lookup = {(r["mode"], r["client_concurrency"]): r for r in plotted if r["status"] == "complete"}
    if not levels or not lookup:
        raise ValueError("the sweep capture contains no completed concurrency cases")
    for filename, title, panels in (
        (
            "throughput.png",
            "Output throughput by client concurrency",
            (("median_output_tokens_per_second", 1, "Output tokens/s"),),
        ),
        (
            "ttft.png",
            "Time to first sampled token by client concurrency",
            (("p95_engine_ttft_seconds", 1000, "P95 engine TTFT (ms)"),),
        ),
        (
            "peak-memory.png",
            "Peak CUDA allocator memory by client concurrency",
            (
                ("max_allocated_bytes", 1024**-3, "Peak allocated (GiB)"),
                ("max_reserved_bytes", 1024**-3, "Peak reserved (GiB)"),
            ),
        ),
    ):
        fig, axes = plt.subplots(1, len(panels), squeeze=False, sharey=True, figsize=(10, 5.4))
        handles, labels = [], []
        for ax, (key, scale, label) in zip(axes[0], panels, strict=True):
            for index, mode in enumerate(modes):
                values = [lookup.get((mode, level), {}).get(key) for level in levels]
                if all(value is None for value in values):
                    continue
                (line,) = ax.plot(
                    levels,
                    [None if v is None else v * scale for v in values],
                    color=f"C{index % 10}",
                    marker="o",
                    linewidth=2,
                    linestyle="--" if mode in ("paged-bf16", "paged-int4") else "-",
                )
                if mode not in labels:
                    handles.append(line)
                    labels.append(mode)
            ax.set(xlabel="Concurrent clients", ylabel=label, xticks=levels)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(title, fontsize=16)
        fig.legend(
            handles,
            [MODE_LABELS.get(label, label) for label in labels],
            loc="lower center",
            ncol=4,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0.12, 1, 0.94))
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def plot_timeline(plt, output: Path, earlier: dict, later: dict) -> None:
    origin = earlier["engine_submitted_offset_seconds"]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for y, row in enumerate((earlier, later)):
        submitted, prefill = (
            (row[key] - origin) * 1000
            for key in (
                "engine_submitted_offset_seconds",
                "prefill_started_offset_seconds",
            )
        )
        tokens = [(when - origin) * 1000 for when in row["sampled_token_offsets_seconds"]]
        for left, right, color, label in (
            (submitted, prefill, "#94a3b8", "Engine queue"),
            (prefill, tokens[0], "#e69f00", "Prefill to first token"),
            (tokens[0], tokens[-1], "#0072b2", "Decode"),
        ):
            ax.barh(
                y,
                right - left,
                left=left,
                height=0.28,
                color=color,
                label=label if y == 0 else None,
            )
        ax.scatter(
            tokens,
            [y] * len(tokens),
            marker="|",
            color="#17324d",
            s=58,
            zorder=3,
            label="Sampled token" if y == 0 else None,
        )
    admission = (later["prefill_started_offset_seconds"] - origin) * 1000
    ax.axvline(admission, color="#475569", linestyle=":", label="Late admission")
    ax.set(
        xlabel="Milliseconds since earlier request entered the engine",
        yticks=(0, 1),
        yticklabels=(earlier["request_id"], later["request_id"]),
    )
    ax.invert_yaxis()
    ax.set_title("A later request begins while an earlier request is decoding", fontsize=15)
    ax.grid(axis="x", alpha=0.2)
    fig.legend(loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(output / "request-timeline.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path, help="shared concurrency benchmark JSON")
    parser.add_argument("output", type=Path, help="destination directory for tables and figures")
    parser.add_argument(
        "--timeline", type=Path, help="separate shared JSON or SSE capture for the timeline"
    )
    args = parser.parse_args()
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError:
        parser.error("install Matplotlib in the Python environment used to render reports")

    sweep, sweep_source = read_capture(args.sweep)
    sources = {"sweep": sweep}
    manifest = {"sweep": sweep_source}
    if args.timeline is not None:
        sources["timeline"], manifest["timeline"] = read_capture(args.timeline)
    timeline_source = "timeline" if args.timeline is not None else "sweep"
    selection, earlier, later = find_overlap(sources[timeline_source])
    manifest["timeline_selection"] = {"source": timeline_source, **selection}
    summary, requests = tables(sources)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "summary.csv", SUMMARY_FIELDS, summary)
    write_csv(args.output / "requests.csv", REQUEST_FIELDS, requests)
    plot_concurrency(plt, summary, args.output)
    plot_timeline(plt, args.output, earlier, later)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "report.md").write_text(
        "# MiniVLLM benchmark report\n\n"
        "The concurrency charts use completed cases from the sweep capture. "
        "The tables include failures and identify each source, mode, scenario, and trial. "
        "The manifest records the capture checksums and effective configuration.\n\n"
        "[Summary table](summary.csv) · [Per-request records](requests.csv) · [Source manifest](manifest.json)\n\n"
        "![Median output throughput by client concurrency](throughput.png)\n\n"
        "![P95 engine TTFT by client concurrency](ttft.png)\n\n"
        "![Peak allocated and reserved CUDA memory by client concurrency](peak-memory.png)\n\n"
        f"The timeline uses {selection['mode']} in {selection['case']}, trial {selection['trial']}. "
        f"{selection['later_request']} reached its first token while {selection['earlier_request']} was decoding.\n\n"
        "![Timeline of a request admitted during another request's decode](request-timeline.png)\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
