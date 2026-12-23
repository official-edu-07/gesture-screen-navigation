/* Local Gesture Navigation Dashboard Controller */

const POLL_MS = 250;

const STATE_COPY = {
  idle: {
    pill: "Idle",
    title: "Camera is paused",
    desc: "Select Start Camera to begin local hand tracking. Frames stay on this device.",
    showOverlay: true,
    showStartBtn: true,
  },
  loading: {
    pill: "Loading",
    title: "Starting camera…",
    desc: "Opening webcam index 0 locally.",
    showOverlay: true,
    showStartBtn: false,
  },
  running: {
    pill: "Running",
    title: "",
    desc: "",
    showOverlay: false,
    showStartBtn: false,
  },
  no_hand: {
    pill: "No hand",
    title: "No hand detected",
    desc: "Hold one hand inside the frame under steady lighting.",
    showOverlay: false,
    showStartBtn: false,
  },
  camera_blocked: {
    pill: "Camera blocked",
    title: "Camera unavailable",
    desc: "Grant camera permission, close other apps using it, or connect a webcam.",
    showOverlay: true,
    showStartBtn: true,
  },
  model_missing: {
    pill: "Model missing",
    title: "Model file missing",
    desc: "Place gesture_model.pkl in the project root or train it with src/train_model.py.",
    showOverlay: true,
    showStartBtn: false,
  },
  disconnected: {
    pill: "Disconnected",
    title: "Server disconnected",
    desc: "Cannot reach http://127.0.0.1. Restart src/web_app.py to reconnect.",
    showOverlay: true,
    showStartBtn: false,
  },
};

let engineActive = false;
let lastState = "";
let lastActionId = 0;
let activeLabel = "SELECT";
let lastRecentSignature = "";

const el = (id) => document.getElementById(id);

function announce(message) {
  const region = el("sr-announcer");
  if (region && message) {
    region.textContent = message;
  }
}

function applyStateUI(state) {
  const info = STATE_COPY[state] || STATE_COPY.idle;
  const pill = el("state-pill");
  const stateLabel = el("state-label");
  const mobileState = el("mobile-state-label");
  const overlay = el("camera-overlay");
  const overlayTitle = el("overlay-title");
  const overlayDesc = el("overlay-desc");
  const overlayStart = el("btn-overlay-start");

  if (pill) {
    pill.className = `state-pill state-${state}`;
  }
  if (stateLabel) stateLabel.textContent = info.pill;
  if (mobileState) mobileState.textContent = info.pill;

  if (overlay) {
    overlay.classList.toggle("is-hidden", !info.showOverlay);
  }
  if (overlayTitle) overlayTitle.textContent = info.title;
  if (overlayDesc) overlayDesc.textContent = info.desc;
  if (overlayStart) {
    overlayStart.style.display = info.showStartBtn ? "inline-flex" : "none";
  }

  if (state !== lastState) {
    lastState = state;
    announce(`Status: ${info.pill}`);
  }
}

function syncToggleButtons(active) {
  engineActive = Boolean(active);
  const text = engineActive ? "Stop Camera" : "Start Camera";

  [
    ["btn-toggle-engine", "btn-toggle-label"],
    ["btn-mobile-toggle", "btn-mobile-label"],
  ].forEach(([btnId, lblId]) => {
    const btn = el(btnId);
    const lbl = el(lblId);
    if (btn) {
      btn.classList.toggle("is-running", engineActive);
      btn.setAttribute("aria-pressed", String(engineActive));
    }
    if (lbl) lbl.textContent = text;
  });
}

async function postControl(payload) {
  const res = await fetch("/api/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}

async function toggleEngine(forceStart = null) {
  const targetStart = forceStart === null ? !engineActive : forceStart;
  const action = targetStart ? "engine_start" : "engine_stop";
  const btns = [el("btn-toggle-engine"), el("btn-mobile-toggle"), el("btn-overlay-start")];
  btns.forEach((b) => { if (b) b.disabled = true; });

  try {
    await postControl({ action });
    syncToggleButtons(targetStart);
    applyStateUI(targetStart ? "loading" : "idle");
  } catch (err) {
    applyStateUI("disconnected");
  } finally {
    btns.forEach((b) => { if (b) b.disabled = false; });
  }
}

function renderRecentActions(items) {
  const list = el("recent-list");
  if (!list) return;

  const safeItems = Array.isArray(items) ? items : [];
  const sig = safeItems.map((i) => `${i.id}:${i.action}:${i.time}`).join("|");
  if (sig === lastRecentSignature) return;
  lastRecentSignature = sig;

  list.textContent = "";
  if (safeItems.length === 0) {
    const li = document.createElement("li");
    li.className = "recent-empty";
    li.textContent = "No actions recorded in this session yet.";
    list.appendChild(li);
    return;
  }

  safeItems.forEach((item) => {
    const li = document.createElement("li");
    li.className = "recent-item";

    const name = document.createElement("span");
    name.className = "recent-name";
    name.textContent = String(item.action || "");

    const ts = document.createElement("span");
    ts.className = "recent-time";
    ts.textContent = String(item.time || "");

    li.appendChild(name);
    li.appendChild(ts);
    list.appendChild(li);
  });
}

async function pollStats() {
  try {
    const res = await fetch("/api/stats", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();

    syncToggleButtons(d.engine_active);
    applyStateUI(d.state || "idle");

    const fpsEl = el("chip-fps");
    if (fpsEl) {
      fpsEl.textContent = d.engine_active && d.fps > 0 ? `FPS: ${d.fps}` : "FPS: —";
    }

    const cdEl = el("chip-cooldown");
    if (cdEl) {
      cdEl.textContent = d.cooldown
        ? `Cooldown: ${Number(d.cooldown_remaining || 0).toFixed(1)}s`
        : "Cooldown: Ready";
    }

    const gestureEl = el("detected-gesture");
    const confValEl = el("confidence-value");
    const confFill = el("confidence-fill");
    const confTrack = el("confidence-track");

    if (d.state === "running" || d.state === "no_hand") {
      const gestureText = d.hand_detected ? String(d.gesture || "NONE") : "No hand";
      const conf = d.hand_detected ? Number(d.confidence || 0) : 0;
      if (gestureEl) gestureEl.textContent = gestureText;
      if (confValEl) confValEl.textContent = d.hand_detected ? `${conf.toFixed(0)}%` : "—";
      if (confFill) confFill.style.width = `${Math.max(0, Math.min(100, conf))}%`;
      if (confTrack) confTrack.setAttribute("aria-valuenow", String(Math.round(conf)));
    } else {
      if (gestureEl) gestureEl.textContent = "—";
      if (confValEl) confValEl.textContent = "—";
      if (confFill) confFill.style.width = "0%";
      if (confTrack) confTrack.setAttribute("aria-valuenow", "0");
    }

    const lastActionEl = el("last-action");
    if (lastActionEl) {
      lastActionEl.textContent = d.action && d.action !== "None" ? String(d.action) : "None yet";
    }

    if (d.action_id && d.action_id !== lastActionId && d.action && d.action !== "None") {
      lastActionId = d.action_id;
      announce(`Action: ${d.action}`);
    }

    renderRecentActions(d.recent_actions);

    if (d.class_counts) {
      ["SELECT", "BACK", "OPEN", "NONE"].forEach((cls) => {
        const node = el(`count-${cls}`);
        if (node) node.textContent = String(d.class_counts[cls] || 0);
      });
    }

    const collectorStatus = el("collector-status");
    if (collectorStatus) {
      const recText = d.is_recording ? "Recording" : "Idle";
      collectorStatus.textContent = `${recText} · ${d.unsaved_frames || 0} unsaved frames · ${d.status_msg || ""}`;
    }
  } catch (err) {
    applyStateUI("disconnected");
    const fpsEl = el("chip-fps");
    if (fpsEl) fpsEl.textContent = "FPS: —";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const topToggle = el("btn-toggle-engine");
  const mobileToggle = el("btn-mobile-toggle");
  const overlayStart = el("btn-overlay-start");

  if (topToggle) topToggle.addEventListener("click", () => toggleEngine());
  if (mobileToggle) mobileToggle.addEventListener("click", () => toggleEngine());
  if (overlayStart) overlayStart.addEventListener("click", () => toggleEngine(true));

  document.querySelectorAll(".chip-btn[data-label]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      activeLabel = btn.dataset.label;
      document.querySelectorAll(".chip-btn[data-label]").forEach((b) => {
        b.classList.toggle("active", b.dataset.label === activeLabel);
      });
      try {
        await postControl({ action: "label", label: activeLabel });
      } catch (err) {
        applyStateUI("disconnected");
      }
    });
  });

  document.querySelectorAll("[data-control]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await postControl({ action: btn.dataset.control, label: activeLabel });
      } catch (err) {
        applyStateUI("disconnected");
      }
    });
  });

  const trainBtn = el("btn-train-model");
  if (trainBtn) {
    trainBtn.addEventListener("click", async () => {
      trainBtn.disabled = true;
      const orig = trainBtn.textContent;
      trainBtn.textContent = "Training…";
      try {
        const res = await fetch("/api/train", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
        });
        const data = await res.json();
        const statusEl = el("collector-status");
        if (statusEl) {
          statusEl.textContent = data.success
            ? `Trained (${(Number(data.accuracy || 0) * 100).toFixed(1)}%)`
            : `Train failed: ${data.error || "error"}`;
        }
        announce(data.success ? "Model retraining finished" : "Model retraining failed");
      } catch (err) {
        applyStateUI("disconnected");
      } finally {
        trainBtn.disabled = false;
        trainBtn.textContent = orig;
      }
    });
  }

  pollStats();
  setInterval(pollStats, POLL_MS);
});
