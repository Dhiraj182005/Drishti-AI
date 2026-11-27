// Drishti AI — live mode client.
// Streams camera frames to the server over a WebSocket, speaks/vibrates the alerts it sends back,
// and listens for hands-free voice questions ("Drishti, what's in front of me?").

const CONFIG = {
  maxFps: 4,            // upper limit on frames sent per second
  frameWidth: 640,      // frames are resized to this width before sending
  jpegQuality: 0.7,
  staleFrameMs: 2000,   // if no reply for this long, stop waiting and send a new frame
  reconnectMs: 2000,
  armedMs: 7000,        // after "Drishti" or a tap, the next sentence is a question for this long
  lang: "en-IN",
};

// Speech recognizers often mishear "Drishti". Accept the common variants.
const WAKE_WORDS = [
  "drishti", "dristi", "drishty", "drishtee", "drushti", "dhristi", "dristy", "drishte",
  "dishti", "disti", "christy", "kristi", "kristy", "trishti", "rishti",
];
const WAKE_RE = new RegExp(`^(?:hey |hi |ok |okay )?(?:${WAKE_WORDS.join("|")})\\b[\\s,.!?]*(.*)$`, "i");

const $ = (id) => document.getElementById(id);
const els = {
  start: $("start"), live: $("live"), video: $("camera"), canvas: $("frame"),
  status: $("status"), lastAlert: $("last-alert"),
  conn: $("d-conn"), sent: $("d-sent"), rtt: $("d-rtt"), server: $("d-server"), objects: $("d-objects"),
  mic: $("d-mic"), heard: $("d-heard"),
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
  u.rate = 1.1;
  speechSynthesis.speak(u);
  stopListening(); // don't let the microphone hear our own voice
}

function vibrate(pattern) {
  if (navigator.vibrate) navigator.vibrate(pattern);
}

function setStatus(text) {
  els.status.textContent = text;
}

// ---------------------------------------------------------------- start

els.start.addEventListener("click", start);

async function start() {
  els.start.hidden = true;
  els.live.hidden = false;
  // Speaking inside the tap handler "unlocks" speech on mobile browsers.
  speak("Starting Drishti", { interrupt: true });

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    els.video.srcObject = stream;
    await els.video.play();
  } catch (err) {
    const msg = window.isSecureContext
      ? "I can't open the camera. Please allow camera access."
      : "The camera needs a secure connection. Open this page over HTTPS.";
    setStatus(msg);
    speak(msg, { interrupt: true });
    console.error(err);
    return;
  }

  await keepScreenOn();
  connect();
  setInterval(captureAndSend, 1000 / CONFIG.maxFps);
  setupVoice();
}

// ---------------------------------------------------------------- screen wake lock

async function keepScreenOn() {
  try {
    if ("wakeLock" in navigator) wakeLock = await navigator.wakeLock.request("screen");
  } catch (err) {
    console.warn("Wake lock not available", err);
  }
}

document.addEventListener("visibilitychange", () => {
  // The browser releases the lock when the page is hidden; take it again when we come back.
  if (document.visibilityState === "visible" && els.start.hidden) keepScreenOn();
});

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
    if (wantListening && !listening && !speechSynthesis.speaking) startListening();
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
  vibrate([60]);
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
    return;
  }
  ws.send(JSON.stringify({ type: "question", id: ++questionId, text }));
  setStatus(`You asked: ${text}`);
  vibrate([40]);
}

// ---------------------------------------------------------------- WebSocket

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  ws.binaryType = "arraybuffer";
  els.conn.textContent = "connecting…";

  ws.onopen = () => {
    els.conn.textContent = "connected";
    inFlight = null;
  };

  ws.onmessage = (event) => handleMessage(JSON.parse(event.data));

  ws.onclose = () => {
    els.conn.textContent = "disconnected";
    if (hasConnectedBefore) {
      setStatus("Connection lost. Reconnecting…");
      speak("Connection lost. Reconnecting.");
    }
    setTimeout(connect, CONFIG.reconnectMs);
  };
}

function handleMessage(msg) {
  switch (msg.type) {
    case "status":
      setStatus(msg.text);
      // "ready" is only announced the first time; reconnects are quieter.
      if (msg.state !== "ready" || !hasConnectedBefore) speak(msg.text, { interrupt: msg.state === "error" });
      if (msg.state === "ready") hasConnectedBefore = true;
      break;

    case "alert": {
      const urgent = msg.level === "urgent";
      els.lastAlert.textContent = msg.text;
      els.lastAlert.classList.toggle("urgent", urgent);
      vibrate(msg.vibrate);
      speak(msg.text, { interrupt: urgent });
      break;
    }

    case "answer":
      // The user asked for this, so it interrupts warnings (urgent alerts will interrupt it in turn).
      setStatus(msg.text);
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

function captureAndSend() {
  if (!ws || ws.readyState !== WebSocket.OPEN || capturing) return;
  if (els.video.readyState < 2) return; // no frame yet

  // Only one frame in flight: if the server is slow we send less, instead of building up lag.
  if (inFlight && performance.now() - inFlight.sentAt < CONFIG.staleFrameMs) return;

  const { videoWidth: vw, videoHeight: vh } = els.video;
  if (!vw || !vh) return;
  const scale = Math.min(1, CONFIG.frameWidth / Math.max(vw, vh));
  els.canvas.width = Math.round(vw * scale);
  els.canvas.height = Math.round(vh * scale);
  els.canvas.getContext("2d").drawImage(els.video, 0, 0, els.canvas.width, els.canvas.height);

  capturing = true;
  els.canvas.toBlob(async (blob) => {
    try {
      if (!blob || ws.readyState !== WebSocket.OPEN) return;
      const jpeg = new Uint8Array(await blob.arrayBuffer());
      const message = new Uint8Array(4 + jpeg.length);
      new DataView(message.buffer).setUint32(0, frameId); // 4-byte big-endian frame number
      message.set(jpeg, 4);
      ws.send(message);
      inFlight = { id: frameId, sentAt: performance.now() };
      frameId = (frameId + 1) >>> 0;
      els.sent.textContent = ++framesSent;
    } finally {
      capturing = false;
    }
  }, "image/jpeg", CONFIG.jpegQuality);
}
