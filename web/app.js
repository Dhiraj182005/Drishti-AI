// Drishti AI — live mode client.
// Streams camera frames to the server over a WebSocket, speaks/vibrates the alerts it sends back,
// and listens for hands-free voice questions ("Drishti, what's in front of me?").
//
// Built to be used without seeing the screen: one tap anywhere starts it, everything after that is
// voice, sound and vibration. Settings (speech rate, alert level) are remembered on the phone.

const CONFIG = {
  maxFps: 4,            // frames per second while the phone is moving
  idleFps: 1,           // frames per second while the phone is still (saves battery and data)
  stillAfterMs: 4000,   // the phone counts as "still" after this long without movement
  frameWidth: 640,      // frames are resized to this width before sending
  jpegQuality: 0.7,
  encodeTimeoutMs: 1500, // give up on a frame whose JPEG encoding never finishes
  staleFrameMs: 2000,   // if no reply for this long, stop waiting and send a new frame
  reconnectMs: 2000,
  armedMs: 7000,        // after "Drishti" or a tap, the next sentence is a question for this long
  waitingMs: 1500,      // say "Let me look" if an answer takes longer than this
  lang: "en-IN",
  defaultSpeechRate: 1.1,
  minSpeechRate: 0.6,
  maxSpeechRate: 2.0,
};

// Distinct patterns so the user can tell events apart without listening.
const VIBRATE = {
  tap: [60],
  questionSent: [40],
  answer: [30, 60, 30],
  error: [500],
  // Obstacle alerts use the pattern the server sends (urgent: three strong pulses, warning: one).
};

// Speech recognizers often mishear "Drishti". Accept the common variants.
const WAKE_WORDS = [
  "drishti", "dristi", "drishty", "drishtee", "drushti", "dhristi", "dristy", "drishte",
  "dishti", "disti", "christy", "kristi", "kristy", "trishti", "rishti",
];
const WAKE_RE = new RegExp(`^(?:hey |hi |ok |okay )?(?:${WAKE_WORDS.join("|")})\\b[\\s,.!?]*(.*)$`, "i");

// Demo mode (open /?demo): plays web/demo/demo.webm instead of using the camera, for demos and
// testing on a computer. Make the video with `python -m scripts.make_demo_video`.
const DEMO = new URLSearchParams(location.search).has("demo");

const $ = (id) => document.getElementById(id);
const els = {
  start: $("start"), live: $("live"), video: $("camera"),
  status: $("status"), lastAlert: $("last-alert"),
  conn: $("d-conn"), sent: $("d-sent"), rtt: $("d-rtt"), server: $("d-server"), objects: $("d-objects"),
  mic: $("d-mic"), heard: $("d-heard"), fps: $("d-fps"), rate: $("d-rate"),
};

let ws = null;
let frameId = 0;
let framesSent = 0;
let inFlight = null;          // { id, sentAt } — at most one frame waiting for a reply (client-side backpressure)
let capturing = false;
let rttAvg = null;
let wakeLock = null;
let hasConnectedBefore = false;
let questionId = 0;
let waitingTimer = null;
let cameraReady = false;
let started = false;          // the user has tapped: audio, mic and alerts are on

// ---------------------------------------------------------------- remembered settings
// localStorage can be unavailable (private mode, blocked storage): every access is guarded,
// and the app works with defaults if it fails.

const store = {
  get(key, fallback) {
    try {
      const value = localStorage.getItem(`drishti.${key}`);
      return value === null ? fallback : JSON.parse(value);
    } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(`drishti.${key}`, JSON.stringify(value)); } catch { /* ignore */ }
  },
};

let speechRate = store.get("speechRate", CONFIG.defaultSpeechRate);
let serverSettings = store.get("settings", {});   // { alerts_paused, urgent_alerts_only }

function setSpeechRate(rate) {
  speechRate = Math.min(CONFIG.maxSpeechRate, Math.max(CONFIG.minSpeechRate, Math.round(rate * 10) / 10));
  store.set("speechRate", speechRate);
  els.rate.textContent = speechRate.toFixed(1);
}

// ---------------------------------------------------------------- speech output + vibration

function speak(text, { interrupt = false } = {}) {
  if (!("speechSynthesis" in window)) return;
  if (interrupt) {
    speechSynthesis.cancel();
  } else if (speechSynthesis.speaking) {
    return; // don't build a backlog of stale messages; the next frame will say what's current
  }
  const u = new SpeechSynthesisUtterance(text);
  u.lang = CONFIG.lang;
  u.rate = speechRate;
  speechSynthesis.speak(u);
  stopListening(); // don't let the microphone hear our own voice
}

function vibrate(pattern) {
  try { if (navigator.vibrate) navigator.vibrate(pattern); } catch { /* not allowed yet */ }
}

function setStatus(text) {
  els.status.textContent = text;
}

// ---------------------------------------------------------------- start
// Browsers only allow speech and vibration after the user has touched the page once, so the
// first screen is one big "tap anywhere" button. To make that tap instant, the camera and the
// connection are started as soon as the page opens if camera permission was already granted.

els.start.addEventListener("click", start);
setSpeechRate(speechRate);
if (DEMO) document.title = "Drishti AI (demo)";

// Typed questions (in the debug panel): for testing without a microphone, and for demos.
$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = $("ask-text");
  const text = input.value.trim();
  if (text) sendQuestion(text.replace(WAKE_RE, "$1").trim() || text);
  input.value = "";
});
prepareInBackground();

async function prepareInBackground() {
  try {
    const permission = DEMO ? { state: "granted" } : await navigator.permissions?.query({ name: "camera" });
    if (permission?.state === "granted") {
      await startCamera();
      ensureConnected();
      if (!started) setStatus("Ready. Tap anywhere to start.");
    }
  } catch { /* permissions API not available: everything starts on the first tap instead */ }
}

async function start() {
  if (started) return;
  started = true;
  els.start.hidden = true;
  els.live.hidden = false;
  const preparedEarly = cameraReady && ws && ws.readyState === WebSocket.OPEN;
  // Speaking and vibrating inside the tap handler "unlocks" both on mobile browsers.
  speak(preparedEarly ? "Drishti is ready." : "Starting Drishti", { interrupt: true });
  if (preparedEarly) setStatus("Drishti is ready.");
  vibrate(VIBRATE.tap);
  requestMotionPermission();

  if (!cameraReady) {
    try {
      await startCamera();   // waits for the background start if it's still running
    } catch (err) {
      const msg = window.isSecureContext
        ? "I can't open the camera. Please allow camera access."
        : "The camera needs a secure connection. Open this page over HTTPS.";
      setStatus(msg);
      speak(msg, { interrupt: true });
      vibrate(VIBRATE.error);
      console.error(err);
      return;
    }
  }

  // If playback was deferred while the page was in the background, the tap can resume it.
  if (els.video.paused) els.video.play().catch(() => {});
  await keepScreenOn();
  ensureConnected();
  setupVoice();
}

// Started once and shared: if the user taps while the background start is still opening the
// camera, both wait for the same attempt instead of a second one interrupting the first.
let cameraStarting = null;

function startCamera() {
  cameraStarting = cameraStarting || openCamera().catch((err) => {
    cameraStarting = null;  // allow a retry on the next tap
    throw err;
  });
  return cameraStarting;
}

async function openCamera() {
  if (DEMO) {
    // Demo mode: a looping video stands in for the camera; everything else is the real pipeline.
    els.video.src = "demo/demo.webm";
    els.video.loop = true;
  } else {
    // Only this can really fail (permission denied, no camera, not HTTPS).
    els.video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  }
  cameraReady = true;
  // play() can be refused while the page is in the background ("paused to save power"). The
  // camera is still open: playback resumes when the page is visible again (visibilitychange).
  await els.video.play().catch((err) => console.warn("Video playback deferred:", err.name));
}

// ---------------------------------------------------------------- screen wake lock + visibility

async function keepScreenOn() {
  try {
    if ("wakeLock" in navigator) wakeLock = await navigator.wakeLock.request("screen");
  } catch (err) {
    console.warn("Wake lock not available", err);
  }
}

document.addEventListener("visibilitychange", () => {
  if (!started) return;
  if (document.visibilityState === "visible") {
    // The browser releases the wake lock (and may pause the camera) while hidden.
    keepScreenOn();
    if (els.video.paused) els.video.play().catch(() => {});
    speak("Drishti is back.", { interrupt: true });
  }
});

// ---------------------------------------------------------------- motion: save battery when still

let lastMovedAt = performance.now();
let motionSeen = false;
let lastAccel = null;

function onMotion(event) {
  const a = event.accelerationIncludingGravity;
  if (!a || a.x === null) return;
  motionSeen = true;
  if (lastAccel) {
    const change = Math.abs(a.x - lastAccel.x) + Math.abs(a.y - lastAccel.y) + Math.abs(a.z - lastAccel.z);
    if (change > 0.8) lastMovedAt = performance.now();   // m/s², walking easily exceeds this
  }
  lastAccel = { x: a.x, y: a.y, z: a.z };
}

function requestMotionPermission() {
  // iOS asks for permission (must be inside a tap); Android just delivers the events.
  const ask = window.DeviceMotionEvent?.requestPermission;
  if (typeof ask === "function") {
    ask().then((state) => { if (state === "granted") window.addEventListener("devicemotion", onMotion); })
      .catch(() => {});
  } else {
    window.addEventListener("devicemotion", onMotion);
  }
}

function currentFps() {
  // No motion sensor (laptop) -> always full speed.
  if (!motionSeen) return CONFIG.maxFps;
  return performance.now() - lastMovedAt < CONFIG.stillAfterMs ? CONFIG.maxFps : CONFIG.idleFps;
}

// ---------------------------------------------------------------- voice input

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let wantListening = false;   // the user wants the mic on (false after a permission error)
let listening = false;       // the recognizer is actually running
let armedUntil = 0;          // until this time, any sentence counts as a question

function setupVoice() {
  if (!SpeechRecognition) {
    els.mic.textContent = "not supported";
    setStatus("Voice questions need Chrome on Android. Obstacle alerts still work.");
    return;
  }
  recognition = new SpeechRecognition();
  recognition.lang = CONFIG.lang;
  recognition.continuous = true;
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;

  recognition.onstart = () => { listening = true; els.mic.textContent = "listening"; };
  recognition.onend = () => { listening = false; els.mic.textContent = "paused"; };
  recognition.onerror = (event) => {
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      wantListening = false;
      els.mic.textContent = "blocked";
      speak("Please allow the microphone to ask questions.", { interrupt: true });
      vibrate(VIBRATE.error);
    }
    // "no-speech", "aborted", "network": the keep-alive loop restarts it.
  };
  recognition.onresult = (event) => {
    for (let i = event.resultIndex; i < event.results.length; i++) {
      if (event.results[i].isFinal) handleTranscript(event.results[i][0].transcript.trim());
    }
  };

  wantListening = true;
  // Keep-alive loop: browsers stop recognition after silence, and we stop it while speaking.
  // Every 300 ms, turn it back on if it should be on.
  setInterval(() => {
    if (wantListening && !listening && !speechSynthesis.speaking && !document.hidden) startListening();
  }, 300);

  // Tap anywhere (except the debug panel) = "I'm about to ask something".
  els.live.addEventListener("click", (event) => {
    if (event.target.closest("details")) return;
    arm();
  });
}

function startListening() {
  try { recognition.start(); } catch { /* already started */ }
}

function stopListening() {
  if (recognition && listening) recognition.abort();
}

function arm() {
  armedUntil = performance.now() + CONFIG.armedMs;
  vibrate(VIBRATE.tap);
  speak("Yes?", { interrupt: true });
}

function handleTranscript(text) {
  if (!text) return;
  els.heard.textContent = text;

  const match = text.match(WAKE_RE);
  if (match) {
    const question = match[1].trim();
    if (question) sendQuestion(question);
    else arm();                       // just "Drishti": wait for the question
    return;
  }
  if (performance.now() < armedUntil) {
    armedUntil = 0;
    sendQuestion(text);
  }
  // Otherwise it's background talk: ignore it.
}

function sendQuestion(text) {
  armedUntil = 0;
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    speak("I'm not connected right now.", { interrupt: true });
    vibrate(VIBRATE.error);
    return;
  }
  ws.send(JSON.stringify({ type: "question", id: ++questionId, text }));
  setStatus(`You asked: ${text}`);
  vibrate(VIBRATE.questionSent);
  // Detailed answers can take a few seconds: say so, so the silence isn't confusing.
  clearTimeout(waitingTimer);
  waitingTimer = setTimeout(() => speak("Let me look."), CONFIG.waitingMs);
}

// ---------------------------------------------------------------- WebSocket

// One connection and one frame loop, however many times startup code asks for them.
function ensureConnected() {
  if (ws) return;
  connect();
  scheduleCapture();
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  ws.binaryType = "arraybuffer";
  els.conn.textContent = "connecting…";

  ws.onopen = () => {
    els.conn.textContent = "connected";
    inFlight = null;
    // Restore voice settings ("pause", "fewer alerts") that the previous connection had.
    if (Object.keys(serverSettings).length) ws.send(JSON.stringify({ type: "settings", ...serverSettings }));
  };

  ws.onmessage = (event) => handleMessage(JSON.parse(event.data));

  ws.onclose = () => {
    els.conn.textContent = "disconnected";
    if (hasConnectedBefore && started) {
      setStatus("Connection lost. Reconnecting…");
      speak("Connection lost. Reconnecting.");
      vibrate(VIBRATE.error);
    }
    setTimeout(connect, CONFIG.reconnectMs);
  };
}

function handleMessage(msg) {
  switch (msg.type) {
    case "status": {
      const firstReady = msg.state === "ready" && !hasConnectedBefore;
      if (msg.state === "ready") hasConnectedBefore = true;
      if (!started) break;   // before the first tap, speech isn't possible yet; start() announces it
      setStatus(msg.text);
      // "ready" is only announced the first time; reconnects are quieter.
      if (msg.state !== "ready" || firstReady) speak(msg.text, { interrupt: msg.state === "error" });
      if (msg.state === "error") vibrate(VIBRATE.error);
      break;
    }

    case "alert": {
      if (!started) break;
      const urgent = msg.level === "urgent";
      els.lastAlert.textContent = msg.text;
      els.lastAlert.classList.toggle("urgent", urgent);
      vibrate(msg.vibrate);
      speak(msg.text, { interrupt: urgent });
      break;
    }

    case "capture":
      sendStill(msg.id, msg.max_side);
      break;

    case "answer":
      clearTimeout(waitingTimer);
      if (msg.action?.speech_rate_delta) setSpeechRate(speechRate + msg.action.speech_rate_delta);
      if (msg.settings) {
        serverSettings = msg.settings;
        store.set("settings", serverSettings);
      }
      setStatus(msg.text);
      vibrate(VIBRATE.answer);
      // The user asked for this, so it interrupts warnings (urgent alerts will interrupt it in turn).
      speak(msg.text, { interrupt: true });
      break;

    case "frame_result":
      if (inFlight && inFlight.id === msg.frame) {
        const rtt = performance.now() - inFlight.sentAt;
        rttAvg = rttAvg === null ? rtt : rttAvg * 0.8 + rtt * 0.2;
        inFlight = null;
      }
      els.rtt.textContent = `${Math.round(rttAvg)} ms`;
      els.server.textContent = `${Math.round(msg.server_ms)} ms`;
      els.objects.textContent = `${msg.objects} / ${msg.obstacles}`;
      break;
  }
}

// ---------------------------------------------------------------- frames

const KIND_LIVE = 0;   // must match ImageKind in app/live/protocol.py
const KIND_STILL = 1;

// Grab the current camera image as JPEG bytes, longest side at most maxSide.
function grabJpeg(maxSide, quality) {
  const { videoWidth: vw, videoHeight: vh } = els.video;
  if (!vw || !vh || els.video.readyState < 2) return Promise.resolve(null);
  const scale = Math.min(1, maxSide / Math.max(vw, vh));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(vw * scale);
  canvas.height = Math.round(vh * scale);
  canvas.getContext("2d").drawImage(els.video, 0, 0, canvas.width, canvas.height);
  const encoded = new Promise((resolve) => {
    canvas.toBlob(async (blob) => resolve(blob ? new Uint8Array(await blob.arrayBuffer()) : null),
      "image/jpeg", quality);
  });
  // The browser sometimes never calls back (e.g. while throttling a background page). Without a
  // time limit the frame loop would wait forever and obstacle alerts would silently stop.
  const timeout = new Promise((resolve) => setTimeout(() => resolve(null), CONFIG.encodeTimeoutMs));
  return Promise.race([encoded, timeout]);
}

// Binary message: 1-byte kind + 4-byte big-endian id + JPEG.
function sendImage(kind, id, jpeg) {
  const message = new Uint8Array(5 + jpeg.length);
  const view = new DataView(message.buffer);
  view.setUint8(0, kind);
  view.setUint32(1, id);
  message.set(jpeg, 5);
  ws.send(message);
}

// Frame loop with a variable rate: fast while walking, slow while standing still.
function scheduleCapture() {
  const fps = currentFps();
  els.fps.textContent = fps === CONFIG.maxFps ? `${fps} (moving)` : `${fps} (still)`;
  setTimeout(async () => {
    await captureAndSend();
    scheduleCapture();
  }, 1000 / fps);
}

async function captureAndSend() {
  // Not before the first tap: alerts the user can't hear yet would only start their cooldowns.
  if (!started || !ws || ws.readyState !== WebSocket.OPEN || capturing || document.hidden) return;

  // Only one frame in flight: if the server is slow we send less, instead of building up lag.
  if (inFlight && performance.now() - inFlight.sentAt < CONFIG.staleFrameMs) return;

  capturing = true;
  try {
    const jpeg = await grabJpeg(CONFIG.frameWidth, CONFIG.jpegQuality);
    if (!jpeg || ws.readyState !== WebSocket.OPEN) return;
    sendImage(KIND_LIVE, frameId, jpeg);
    inFlight = { id: frameId, sentAt: performance.now() };
    frameId = (frameId + 1) >>> 0;
    els.sent.textContent = ++framesSent;
  } finally {
    capturing = false;
  }
}

// The server asked for a sharp, larger photo (e.g. to read small text).
async function sendStill(captureId, maxSide) {
  const jpeg = await grabJpeg(maxSide || 960, 0.9);
  if (jpeg && ws && ws.readyState === WebSocket.OPEN) sendImage(KIND_STILL, captureId, jpeg);
}

// ---------------------------------------------------------------- installable app (PWA)

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").catch((err) => console.warn("Service worker not registered", err));
}
