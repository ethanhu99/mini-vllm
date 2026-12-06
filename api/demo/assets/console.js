import {streamGeneration} from "./stream.js";
import {startReplay} from "./replay.js";

const get = id => document.getElementById(id);
const portfolio = document.body.dataset.mode === "portfolio";
const links = [...document.querySelectorAll("[data-view-link]")];
const views = portfolio ? ["engine", "benchmarks"] : ["playground", "engine", "benchmarks"];

function showView() {
  const hash = location.hash.slice(1);
  if (hash === "main") return;
  const view = views.includes(hash) ? hash : views[0];
  document.body.dataset.view = view;
  for (const link of links) {
    if (link.dataset.viewLink === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = `MiniVLLM · ${get(`${view}-heading`).textContent}`;
}

window.addEventListener("hashchange", showView);
showView();
startReplay();
if (!portfolio) startPlayground();

function startPlayground() {
  const presets = {
    cache: "Explain how a KV cache speeds up language model inference in three sentences.",
    scheduler: "Explain continuous batching to a software engineer. Give one example of two requests arriving at different times.",
    python: "Write a short Python function that yields chunks of a list. Explain its time complexity.",
  };
  const form = get("request-form");
  const controls = get("request-controls");
  const unlock = get("unlock-form");
  const passcode = get("passcode");
  const message = get("unlock-message");
  const observation = get("pair-observation");
  const responseGrid = get("responses");
  const pairButton = get("run-pair");
  const connection = get("connection");
  const number = new Intl.NumberFormat();
  const memory = new Intl.NumberFormat(undefined, {maximumFractionDigits: 1});
  const bytes = new TextEncoder();

  let credential = "";
  let access = "checking";
  let active = 0;
  let updating = false;
  let pendingRefresh = false;
  let pollTimer;
  let lastSnapshot;

  function controlsState() {
    controls.disabled = access !== "granted" || active > 0;
    pairButton.disabled = controls.disabled;
  }

  function headers() {
    return credential ? {Authorization: `Bearer ${credential}`} : {};
  }

  function setConnection(state, label) {
    connection.dataset.state = state;
    connection.textContent = label;
  }

  function requirePasscode() {
    const attempted = Boolean(credential);
    credential = "";
    access = "locked";
    unlock.hidden = false;
    message.textContent = attempted ? "Passcode rejected. Try again." : "Enter the passcode shared for this session.";
    setConnection("waiting", "Locked");
    get("snapshot-time").textContent = "Unlock to read engine metrics.";
    controlsState();
  }

  function showMetrics(values) {
    const snapshotText = `Last sampled at ${lastSnapshot.toLocaleTimeString()}`;
    const pool = values.kv_cache_total_blocks;
    const metric = (id, value) => { get(id).textContent = Number.isFinite(value) ? number.format(value) : "—"; };
    const mib = (id, value) => {
      get(id).textContent = Number.isFinite(value) ? `${memory.format(value)} MiB` : "—";
    };
    setConnection(values.model_loaded ? "ready" : "waiting", values.model_loaded ? "Model ready" : "Model idle");
    metric("queue-depth", values.queue_depth);
    metric("active-requests", values.active_requests);
    get("pool-count").textContent = pool > 0
      ? `${number.format(values.kv_cache_reserved_blocks)} / ${number.format(pool)} reserved`
      : "Unavailable";
    const meter = get("pool-meter");
    meter.hidden = !(pool > 0);
    if (pool > 0) {
      meter.max = pool;
      meter.value = values.kv_cache_reserved_blocks;
    }
    metric("free-blocks", pool > 0 ? values.kv_cache_free_blocks : null);
    metric("live-tokens", pool > 0 ? values.kv_cache_live_tokens : null);
    mib("gpu-current", values.gpu_memory_allocated_mb);
    mib("gpu-peak", values.gpu_memory_peak_mb);
    get("snapshot-time").textContent = snapshotText;
  }

  function canPoll() {
    return !document.hidden && document.body.dataset.view === "playground" && access !== "locked";
  }

  async function refreshMetrics() {
    clearTimeout(pollTimer);
    if (!canPoll()) return;
    if (updating) {
      pendingRefresh = true;
      return;
    }
    updating = true;
    const deadline = new AbortController();
    const deadlineTimer = setTimeout(() => deadline.abort(), 3500);
    try {
      const response = await fetch("/metrics", {
        headers: headers(), signal: deadline.signal, cache: "no-store",
      });
      if (response.status === 401) {
        requirePasscode();
        return;
      }
      if (!response.ok) throw new Error("Metrics unavailable");
      const values = await response.json();
      access = "granted";
      unlock.hidden = true;
      lastSnapshot = new Date();
      showMetrics(values);
      controlsState();
    } catch {
      setConnection("offline", lastSnapshot ? "Metrics stale" : "Metrics unavailable");
      get("snapshot-time").textContent = lastSnapshot
        ? `Last successful sample at ${lastSnapshot.toLocaleTimeString()}.`
        : "Retrying the connection.";
      if (!unlock.hidden) message.textContent = "Unable to reach the server. Retrying…";
    } finally {
      clearTimeout(deadlineTimer);
      updating = false;
      const delay = pendingRefresh ? 0 : 1000;
      pendingRefresh = false;
      if (canPoll()) pollTimer = setTimeout(refreshMetrics, delay);
    }
  }

  unlock.addEventListener("submit", event => {
    event.preventDefault();
    if (!/^[!-~]+$/.test(passcode.value.trim())) {
      message.textContent = "Enter the demo passcode without spaces.";
      return;
    }
    credential = passcode.value.trim();
    passcode.value = "";
    access = "checking";
    message.textContent = "Checking passcode…";
    refreshMetrics();
  });

  for (const button of form.querySelectorAll("[data-preset]")) {
    button.addEventListener("click", () => {
      get("prompt").value = presets[button.dataset.preset];
      get("prompt").focus();
    });
  }
  form.addEventListener("submit", event => {
    event.preventDefault();
    if (controls.disabled) return;
    const prompt = get("prompt").value;
    const error = get("request-error");
    const invalid = !prompt.trim() ? "Enter a prompt." : bytes.encode(prompt).length > 8192
      ? "Keep your prompt within 8 KiB." : "";
    error.hidden = !invalid;
    error.textContent = invalid;
    if (invalid) {
      get("prompt").focus();
      return;
    }
    resetResults();
    run(createCard("Response"), {
      prompt, max_tokens: get("max-tokens").valueAsNumber,
      temperature: get("temperature").valueAsNumber,
      chat: get("prompt-format").value === "chat",
    });
  });

  pairButton.addEventListener("click", () => {
    if (pairButton.disabled) return;
    get("request-error").hidden = true;
    resetResults(true);
    const first = createCard("Request A", "Long counting prompt");
    const second = createCard("Request B", "Short KV-cache question");
    second.status("Waiting for visible text from Request A…");
    second.stop.disabled = true;
    let secondStarted = false;

    const reportOverlap = () => {
      if (second.firstAt !== null) {
        const overlaps = first.finishedAt === null || second.firstAt < first.finishedAt;
        observe(overlaps
          ? "Request B began streaming before Request A ended."
          : "Request B began streaming after Request A ended.");
      } else if (second.finishedAt !== null) {
        observe("Request B ended without visible text.");
      }
    };

    run(first, {
      prompt: "List the integers from 1 through 200, one number per line. Begin with 1 and keep counting without commentary.",
      max_tokens: 256, temperature: 0, chat: true,
    }, {
      firstText: () => {
        secondStarted = true;
        observe("Request A is streaming. Request B has been sent.");
        run(second, {
          prompt: "In one sentence, what information does a transformer KV cache store?",
          max_tokens: 48, temperature: 0, chat: true,
        }, {firstText: reportOverlap, finish: reportOverlap});
      },
      finish: () => {
        if (!secondStarted) {
          second.status("Skipped because Request A ended before it produced visible text.");
          observe("The second request was not sent.");
        }
      },
    });
  });

  function resetResults(paired = false) {
    observation.hidden = true;
    responseGrid.replaceChildren();
    responseGrid.classList.toggle("paired", paired);
  }

  function observe(text) {
    observation.hidden = false;
    observation.textContent = text;
  }

  function createCard(title, description) {
    const element = get("response-template").content.firstElementChild.cloneNode(true);
    const field = name => element.querySelector(`[data-${name}]`);
    const status = (text, state = "waiting") => {
      field("status").dataset.state = state;
      field("status").textContent = text;
    };
    field("title").textContent = title;
    if (description) {
      field("description").hidden = false;
      field("description").textContent = description;
    }
    const output = document.createTextNode("");
    field("output").append(output);
    responseGrid.append(element);
    return {field, status, output, stop: field("stop"), firstAt: null, finishedAt: null};
  }

  function duration(ms) {
    return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
  }

  async function run(card, payload, hooks = {}) {
    const controller = new AbortController();
    let stopReason;
    const abort = reason => { stopReason = reason; controller.abort(); };
    const alarm = setTimeout(() => abort("Request timed out."), 45000);
    card.stop.disabled = false;
    card.stop.addEventListener("click", () => abort("Stopped."), {once: true});
    card.status("Sending request…");
    active++;
    controlsState();
    const start = performance.now();
    const stream = streamGeneration({...payload, timeout_seconds: 30}, {
      signal: controller.signal,
      headers: headers(),
      onEvent(event, value) {
        if (event === "request") {
          card.field("id").hidden = false;
          card.field("id").textContent = `Request ID ${value.request_id}`;
          card.status("Waiting for visible text…");
        } else if (event === "token") {
          card.output.appendData(value.text);
          if (card.firstAt === null && value.text.trim()) {
            card.firstAt = performance.now();
            card.field("first").textContent = duration(card.firstAt - start);
            card.status("Streaming…", "streaming");
            hooks.firstText?.();
          }
        } else if (event === "usage") {
          card.field("input").textContent = number.format(value.input_tokens);
          card.field("generated").textContent = number.format(value.output_tokens);
          card.field("finish").textContent = value.finish_reason;
        } else if (event === "done") {
          card.finishedAt = performance.now();
        }
      },
    });
    refreshMetrics();
    try {
      await stream;
      card.status(card.firstAt === null ? "Complete · no visible text" : "Complete", "complete");
    } catch (error) {
      if (error.status === 401) requirePasscode();
      if (stopReason === "Stopped.") card.status(stopReason);
      else card.status(stopReason || error.message || "Request failed.", "error");
    } finally {
      clearTimeout(alarm);
      card.finishedAt ??= performance.now();
      card.field("elapsed").textContent = duration(card.finishedAt - start);
      card.stop.disabled = true;
      active--;
      controlsState();
      hooks.finish?.();
      refreshMetrics();
    }
  }

  window.addEventListener("hashchange", refreshMetrics);
  document.addEventListener("visibilitychange", refreshMetrics);
  refreshMetrics();
}
