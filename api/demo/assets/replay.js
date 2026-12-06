export async function startReplay() {
  const byId = id => document.getElementById(id);
  const loading = byId("replay-loading");
  let data;
  try {
    const response = await fetch(new URL("./replay.json", import.meta.url));
    if (!response.ok) throw new Error("Replay unavailable");
    data = await response.json();
  } catch {
    loading.textContent = "The interactive replay is unavailable. See the capture below.";
    return;
  }

  const tracks = byId("timeline-tracks");
  const slider = byId("replay-time");
  const toggle = byId("replay-toggle");
  const max = data.duration_ms;
  const percent = ms => `${ms / max * 100}%`;
  slider.max = max;
  const rows = data.requests.map((request, index) => {
    const row = document.createElement("div");
    row.className = "timeline-row";
    const label = document.createElement("div");
    label.className = "timeline-label";
    const name = document.createElement("span");
    name.textContent = `Request ${index + 1}`;
    const status = document.createElement("span");
    label.append(name, status);
    const track = document.createElement("div");
    track.className = "timeline-track";
    track.setAttribute("aria-hidden", "true");
    const ticks = request.sampled_ms;
    const first = ticks[0];
    const final = ticks[ticks.length - 1];
    for (const [type, from, to] of [
      ["queue", request.submitted_ms, request.prefill_ms],
      ["prefill", request.prefill_ms, first],
      ["decode", first, final],
    ]) {
      const bar = document.createElement("div");
      bar.className = `timeline-segment ${type}`;
      bar.style.left = percent(from);
      bar.style.width = percent(to - from);
      track.append(bar);
    }
    for (const tick of ticks) {
      const mark = document.createElement("div");
      mark.className = "timeline-marker";
      mark.style.left = percent(tick);
      track.append(mark);
    }
    const cursor = document.createElement("div");
    cursor.className = "timeline-cursor";
    track.append(cursor);
    row.append(label, track);
    tracks.append(row);
    return {name: name.textContent, status, cursor, first, final, request};
  });

  const axis = byId("timeline-axis");
  for (const tick of [0, max / 4, max / 2, 3 * max / 4, max]) {
    const label = document.createElement("span");
    label.textContent = `${tick} ms`;
    axis.append(label);
  }
  let playback;
  let time = 0;

  function show(ms) {
    time = Math.round(ms);
    slider.value = time;
    byId("replay-value").textContent = `${time} ms`;
    let decoding = 0;
    for (const row of rows) {
      row.cursor.style.left = percent(time);
      let phase = "Awaiting submission";
      if (time >= row.final) phase = "Last token sampled";
      else if (time >= row.first) {
        phase = "Decoding";
        decoding++;
      } else if (time >= row.request.prefill_ms) phase = "Prefill";
      else if (time >= row.request.submitted_ms) phase = "Queued";
      row.status.textContent = phase;
    }
    slider.setAttribute("aria-valuetext", [`${time} milliseconds`, ...rows.map(
      row => `${row.name} ${row.status.textContent}`,
    )].join(", "));
    byId("replay-state").textContent = decoding > 1
      ? "Both requests are decoding at this point in the capture."
      : `Measured engine events · ${data.case} · trial ${data.trial}`;
  }

  function pause() {
    if (playback === undefined) return;
    cancelAnimationFrame(playback);
    playback = undefined;
    toggle.textContent = "Play";
  }

  function play() {
    if (time >= max) show(0);
    const from = time;
    const start = performance.now();
    toggle.textContent = "Pause";
    // Replay the captured intervals at a quarter speed so each phase is visible.
    const frame = now => {
      show(Math.max(from, Math.min(max, from + (now - start) / 4)));
      if (time < max) playback = requestAnimationFrame(frame);
      else pause();
    };
    playback = requestAnimationFrame(frame);
  }

  toggle.addEventListener("click", () => playback === undefined ? play() : pause());
  slider.addEventListener("input", () => { pause(); show(slider.valueAsNumber); });
  byId("replay-callout").textContent =
    `The second request produced its first token at ${Math.round(rows[1].first)} ms. The first kept decoding until ${Math.round(rows[0].final)} ms.`;
  show(0);
  loading.hidden = true;
  byId("replay-plot").hidden = false;
}
