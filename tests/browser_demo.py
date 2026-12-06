"""Run the browser smoke test with `python tests/browser_demo.py` and Playwright Chromium."""

import json
import subprocess
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import sleep

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "api" / "demo"
PASSCODE = "browser-smoke-test"
METRICS = {
    "model_loaded": 1,
    "queue_depth": 0,
    "active_requests": 0,
    "kv_cache_total_blocks": 1024,
    "kv_cache_reserved_blocks": 0,
    "kv_cache_free_blocks": 1024,
    "kv_cache_live_tokens": 0,
    "gpu_memory_allocated_mb": 3000,
    "gpu_memory_peak_mb": 3100,
}


class FixtureHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def respond_json(self, status, values, **headers):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(json.dumps(values).encode())

    def authenticated(self):
        if self.headers.get("Authorization") == f"Bearer {PASSCODE}":
            return True
        self.respond_json(401, {"detail": "Enter the demo passcode."})
        return False

    def do_GET(self):
        if self.path == "/metrics":
            if self.authenticated():
                self.respond_json(200, METRICS)
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/generate/stream":
            self.send_error(404)
            return
        if not self.authenticated():
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = request["prompt"]
        if request.get("chat") is not (prompt != "Raw mode"):
            self.respond_json(400, {"detail": "Unexpected prompt format."})
            return
        if prompt == "HTTP failure":
            self.respond_json(429, {"detail": "Engine busy."}, **{"Retry-After": "2"})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            self.serve_stream(prompt)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def event(self, kind, value):
        data = value if kind == "done" else json.dumps(value, ensure_ascii=False)
        return f"event: {kind}\r\ndata: {data}\r\n\r\n".encode()

    def serve_stream(self, prompt):
        self.wfile.write(self.event("request", {"request_id": "browser-fixture"}))
        if prompt.startswith("List the integers"):
            self.wfile.write(self.event("token", {"text": "1\n"}))
            self.server.release_second.wait(timeout=8)
            self.wfile.write(self.event("token", {"text": "2\n"}))
        elif prompt.startswith("In one sentence"):
            self.wfile.write(self.event("token", {"text": "KV blocks."}))
            self.server.release_second.wait(timeout=8)
        elif prompt != "EOS only":
            token = self.event("token", {"text": "café <em>as text</em>"})
            offset = token.index("é".encode()) + 1
            self.wfile.write(token[:offset])
            self.wfile.flush()
            sleep(0.08)
            self.wfile.write(token[offset:-1])
            self.wfile.flush()
            sleep(0.08)
            self.wfile.write(token[-1:])
            if prompt == "Interrupted":
                return
            if prompt == "SSE failure":
                self.wfile.write(self.event("error", {"detail": "Generation timed out."}))
                return
        self.wfile.write(
            self.event(
                "usage",
                {
                    "input_tokens": 8,
                    "output_tokens": 1 if prompt == "EOS only" else 3,
                    "finish_reason": "stop",
                },
            )
        )
        self.wfile.write(self.event("done", "[DONE]"))


def test_live(page, url, server):
    page.goto(url)
    expect(page.get_by_role("button", name="Generate")).to_be_disabled()
    expect(page.locator("#connection")).to_have_text("Locked")
    page.get_by_label("Demo passcode").fill("incorrect")
    page.get_by_role("button", name="Unlock").click()
    expect(page.locator("#unlock-message")).to_have_text("Passcode rejected. Try again.")
    page.get_by_label("Demo passcode").fill(PASSCODE)
    page.get_by_role("button", name="Unlock").click()
    expect(page.locator("#connection")).to_have_text("Model ready")
    expect(page.locator("#pool-count")).to_have_text("0 / 1,024 reserved")

    prompt = page.get_by_label("Prompt", exact=True)
    page.get_by_role("button", name="Python example").click()
    expect(prompt).to_have_value(
        "Write a short Python function that yields chunks of a list. Explain its time complexity."
    )

    def generate(text):
        prompt.fill(text)
        page.get_by_role("button", name="Generate").click()
        return page.locator(".output-card")

    result = generate("Normal")
    expect(result.locator("[data-output]")).to_have_text("café <em>as text</em>")
    assert result.locator("em").count() == 0
    expect(result.locator("[data-status]")).to_have_text("Complete")
    expect(result.locator("[data-generated]")).to_have_text("3")
    expect(result.locator("[data-id]")).to_have_text("Request ID browser-fixture")

    page.get_by_label("Prompt format").select_option("raw")
    result = generate("Raw mode")
    expect(result.locator("[data-status]")).to_have_text("Complete")
    page.get_by_label("Prompt format").select_option("chat")

    result = generate("EOS only")
    expect(result.locator("[data-status]")).to_have_text("Complete · no visible text")
    expect(result.locator("[data-first]")).to_have_text("—")

    result = generate("Interrupted")
    expect(result.locator("[data-status]")).to_have_text(
        "The stream was interrupted before completion."
    )
    expect(result.locator("[data-output]")).to_have_text("café <em>as text</em>")

    result = generate("HTTP failure")
    expect(result.locator("[data-status]")).to_have_text("Engine busy. Retry in 2s.")

    result = generate("SSE failure")
    expect(result.locator("[data-status]")).to_have_text("Generation timed out.")

    page.get_by_role("button", name="Run two requests").click()
    expect(page.locator("#pair-observation")).to_have_text(
        "Request B began streaming before Request A ended."
    )
    pair = page.locator(".output-card")
    pair.first.get_by_role("button", name="Stop").click()
    expect(pair.first.locator("[data-status]")).to_have_text("Stopped.")
    expect(pair.last.locator("[data-status]")).to_have_text("Streaming…")
    server.release_second.set()
    expect(pair.last.locator("[data-status]")).to_have_text("Complete")
    expect(page.get_by_role("button", name="Generate")).to_be_enabled()


def test_portfolio(page, url):
    api_calls = []

    def record(request):
        if request.url.endswith(("/metrics", "/generate", "/generate/stream")):
            api_calls.append(request.url)

    page.on("request", record)
    page.goto(url)
    expect(page.get_by_role("heading", name="Inside an inference request")).to_be_visible()
    expect(page.get_by_role("link", name="Playground")).to_have_count(0)
    page.keyboard.press("Tab")
    expect(page.get_by_role("link", name="Skip to content")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("#main")).to_be_focused()
    scrubber = page.locator("#replay-time")
    expect(scrubber).to_be_visible()
    scrubber.evaluate("el => { el.value = 150; el.dispatchEvent(new Event('input')); }")
    expect(page.locator("#replay-state")).to_have_text(
        "Both requests are decoding at this point in the capture."
    )
    scrubber.focus()
    page.keyboard.press("ArrowLeft")
    expect(page.locator("#replay-value")).to_have_text("149 ms")
    page.get_by_role("button", name="Play", exact=True).click()
    expect(page.get_by_role("button", name="Pause", exact=True)).to_be_visible()
    page.get_by_role("button", name="Pause", exact=True).click()
    page.get_by_role("link", name="Benchmarks", exact=True).click()
    expect(page.get_by_role("heading", name="Serving benchmarks")).to_be_visible()
    expect(page.get_by_role("cell", name="189.1")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert api_calls == []


def main():
    with TemporaryDirectory(prefix="minivllm-browser-") as temp:
        public = Path(temp) / "mini-vllm"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_portfolio.py"), str(public)], check=True
        )
        handler = partial(FixtureHandler, directory=SITE)
        portfolio_handler = partial(SimpleHTTPRequestHandler, directory=temp)
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), handler) as live,
            ThreadingHTTPServer(("127.0.0.1", 0), portfolio_handler) as static,
        ):
            live.release_second = Event()
            for server in (live, static):
                Thread(target=server.serve_forever, daemon=True).start()
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch()
                    desktop = browser.new_page(viewport={"width": 1366, "height": 900})
                    test_live(desktop, f"http://127.0.0.1:{live.server_port}/", live)
                    mobile = browser.new_page(viewport={"width": 375, "height": 820})
                    test_portfolio(mobile, f"http://127.0.0.1:{static.server_port}/mini-vllm/")
                    browser.close()
            finally:
                for server in (live, static):
                    server.shutdown()
    print("Live playground and portfolio browser checks passed.")


if __name__ == "__main__":
    main()
