// Incremental SSE framing for a POST response. A CRLF pair or UTF-8 code point
// can straddle network chunks, and chunks can contain several complete events.
export function eventParser(emit) {
  let pending = "";
  let event = "message";
  let data = [];

  function line(value) {
    if (!value) {
      const frame = data.length ? {event, data: data.join("\n")} : null;
      event = "message";
      data = [];
      if (frame) emit(frame);
      return;
    }
    const colon = value.indexOf(":");
    const field = colon === -1 ? value : value.slice(0, colon);
    const rest = colon === -1 ? "" : value.slice(colon + 1).replace(/^ /, "");
    if (field === "event") event = rest;
    if (field === "data") data.push(rest);
  }

  return function push(chunk, end = false) {
    pending += chunk;
    let start = 0;
    while (start < pending.length) {
      const offset = pending.slice(start).search(/[\r\n]/);
      if (offset === -1) break;
      const newline = start + offset;
      const isCR = pending[newline] === "\r";
      if (isCR && newline === pending.length - 1 && !end) break;
      line(pending.slice(start, newline));
      start = newline + (isCR && pending[newline + 1] === "\n" ? 2 : 1);
    }
    pending = pending.slice(start);
  };
}

export class RequestError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function responseError(response) {
  const json = await response.json().catch(() => ({}));
  const detail = typeof json.detail === "string"
    ? json.detail
    : Array.isArray(json.detail) ? json.detail.map(item => item.msg).join(" ") : "";
  const explanation = {
    401: "Enter the demo passcode.",
    429: "The engine is busy. Try again shortly.",
    503: "The model is unavailable.",
    504: "Generation timed out.",
  };
  const retry = response.headers.get("Retry-After");
  const message = detail || explanation[response.status] || `Request failed (HTTP ${response.status}).`;
  return new RequestError(retry ? `${message} Retry in ${retry}s.` : message, response.status);
}

export async function streamGeneration(payload, {signal, headers, onEvent}) {
  const response = await fetch("/generate/stream", {
    method: "POST",
    headers: {"Content-Type": "application/json", ...headers},
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) throw await responseError(response);
  if (!response.body || !response.headers.get("Content-Type")?.includes("text/event-stream")) {
    throw new Error("The server returned an unexpected response.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let completed = false;
  let usageReceived = false;
  const push = eventParser(({event, data}) => {
    if (completed) return;
    if (event === "done") {
      if (data !== "[DONE]" || !usageReceived) {
        throw new Error("The stream ended without usage information.");
      }
      completed = true;
      onEvent("done");
    } else if (["request", "token", "usage", "error"].includes(event)) {
      const value = JSON.parse(data);
      if (event === "error") throw new Error(value.detail || "Inference failed.");
      if (event === "usage") usageReceived = true;
      onEvent(event, value);
    }
  });

  try {
    while (!completed) {
      const {done, value} = await reader.read();
      if (done) {
        push(decoder.decode(), true);
        break;
      }
      push(decoder.decode(value, {stream: true}));
    }
    if (!completed) throw new Error("The stream was interrupted before completion.");
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
