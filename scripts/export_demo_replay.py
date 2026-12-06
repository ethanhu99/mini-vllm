"""Export a public two-request trace from an instrumented SSE capture."""

import argparse
import json
from math import ceil
from pathlib import Path

from benchmarks.report import find_overlap, read_capture


def export(capture: Path) -> dict:
    report, source = read_capture(capture)
    selection, earlier, later = find_overlap(report)
    origin = earlier["engine_submitted_offset_seconds"]

    def ms(seconds: float) -> float:
        return round((seconds - origin) * 1000, 3)

    if source["run_config"].get("http_protocol") != "sse":
        raise ValueError("The demo replay requires an SSE capture.")

    rows = [
        {
            "id": row["request_id"],
            "submitted_ms": ms(row["engine_submitted_offset_seconds"]),
            "prefill_ms": ms(row["prefill_started_offset_seconds"]),
            "sampled_ms": [ms(when) for when in row["sampled_token_offsets_seconds"]],
        }
        for row in (earlier, later)
    ]
    duration = max(row["sampled_ms"][-1] for row in rows)
    return {
        **selection,
        "source": {
            "capture": capture.name,
            "sha256": source["sha256"],
            "protocol": "sse",
            "hardware": source["metadata"]["hardware"],
            "model": source["metadata"]["model"],
            "model_revision": source["metadata"]["model_and_tokenizer_revision"],
        },
        "duration_ms": ceil(duration / 100) * 100,
        "requests": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(export(args.capture), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
