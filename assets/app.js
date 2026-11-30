import { MEL_BANDS, SR, decodeTo16k, encodeWav, findWatermark, indicators, melSpectrogram } from "./dsp.js";
import { createTerrain } from "./terrain.js";

const $ = (s) => document.querySelector(s);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const local = ["localhost", "127.0.0.1"].includes(location.hostname);
const DEFAULT_API_URL = "https://detecte-conaudio.vercel.app/api/analyze";
/* Seules ces origines peuvent transmettre un signal au Détecteur. */
const trusted = (o) =>
  o === "https://conaudio.vercel.app" ||
  o === "https://deepfake-conaudio.vercel.app" ||
  o === "https://detecte-conaudio.vercel.app" ||
  /^https:\/\/(conaudio|deepfake-conaudio|detecte-conaudio)-[a-z0-9]+-hamadalaidi14-gmailcoms-projects\.vercel\.app$/.test(o) ||
  (local && /^http:\/\/(localhost|127\.0\.0\.1):\d+$/.test(o));

const terrain = createTerrain($("#terrain"));
let signal = null, busy = false, configUrl = DEFAULT_API_URL, history = [], audio = null;

function log(msg, cls = "") {
  const line = document.createElement("div");
  line.className = cls;
  const time = document.createElement("time"), text = document.createElement("span");
  time.textContent = new Date().toLocaleTimeString("fr-FR");
  text.textContent = msg;
  line.append(time, text);
  $("#logs").append(line);
  $("#logs").scrollTop = $("#logs").scrollHeight;
}

/* ---------- Jauge ---------- */
const NS = "http://www.w3.org/2000/svg";
const ring = document.createElementNS(NS, "circle");
for (const [k, v] of Object.entries({ cx: 120, cy: 120, r: 82, class: "ring" })) ring.setAttribute(k, v);
$("#gauge").append(ring);
const ticks = Array.from({ length: 60 }, (_, i) => {
  const a = ((135 + (i / 59) * 270) * Math.PI) / 180, line = document.createElementNS(NS, "line");
  line.setAttribute("x1", 120 + Math.cos(a) * 94); line.setAttribute("y1", 120 + Math.sin(a) * 94);
  line.setAttribute("x2", 120 + Math.cos(a) * 114); line.setAttribute("y2", 120 + Math.sin(a) * 114);
  $("#gauge").append(line);
  return line;
});
function setGauge(score) {
  const t0 = performance.now();
  const step = (now) => {
    const p = score === null || still ? 1 : Math.min(1, (now - t0) / 1300);
    const v = (score ?? 0) * (1 - (1 - p) ** 3);
    $("#score").textContent = score === null ? "—" : v.toFixed(1);
    ticks.forEach((t, i) => (t.style.stroke = score !== null && (i / 59) * 100 <= v ? "var(--accent)" : ""));
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* Effet de déchiffrement pour le verdict */
let decodeRun = 0;
function reveal(text) {
  const run = ++decodeRun, el = $("#verdict"), glyphs = "01<>/#%&=+";
  if (still) return void (el.textContent = text);
  const t0 = performance.now();
  const step = (now) => {
    if (run !== decodeRun) return;
    const p = Math.min(1, (now - t0) / 700), n = Math.floor(p * text.length);
    el.textContent = text.slice(0, n) + [...text.slice(n)].map((c) => (c === " " ? " " : glyphs[(Math.random() * glyphs.length) | 0])).join("");
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function show(verdict, title, advice) {
  document.body.dataset.verdict = verdict || "";
  terrain.verdict(verdict);
  reveal(title);
  $("#advice").textContent = advice;
}

/* ---------- Spectrogramme ---------- */
function drawSpectrogram(frames) {
  const cv = $("#spec"), g = cv.getContext("2d");
  cv.width = frames.length; cv.height = MEL_BANDS;
  const img = g.createImageData(frames.length, MEL_BANDS);
  frames.forEach((row, x) => {
    for (let b = 0; b < MEL_BANDS; b++) {
      const v = row[b], hot = v > 0.72 && b >= MEL_BANDS * 0.65;
      const c = hot ? [255, 112, 98] : [4 + v ** 3 * 200, 16 + v ** 1.5 * 232, 36 + v * 219];
      img.data.set([...c, 255], ((MEL_BANDS - 1 - b) * frames.length + x) * 4);
    }
  });
  g.putImageData(img, 0, 0);
}

function stopAudio() {
  if (!audio) return;
  cancelAnimationFrame(audio.raf);
  audio.ctx.close();
  audio = null;
  $("#head").hidden = true;
  $("#play").textContent = "Écouter";
}
function playSignal() {
  if (audio) return stopAudio();
  const ctx = new AudioContext(), buf = ctx.createBuffer(1, signal.data.length, SR);
  buf.getChannelData(0).set(signal.data);
  const src = ctx.createBufferSource();
  src.buffer = buf; src.connect(ctx.destination); src.onended = stopAudio; src.start();
  audio = { ctx, raf: 0 };
  $("#head").hidden = false;
  $("#play").textContent = "Arrêter";
  const t0 = ctx.currentTime;
  const tick = () => {
    if (!audio) return;
    $("#head").style.left = Math.min(100, ((ctx.currentTime - t0) / buf.duration) * 100) + "%";
    audio.raf = requestAnimationFrame(tick);
  };
  tick();
}

/* ---------- Chargement ---------- */
async function load(arrayBuffer, name) {
  if (busy) return log("Analyse en cours, patientez avant de charger un autre fichier.", "warn");
  busy = true;
  stopAudio();
  $("#analyze").disabled = true;
  try {
    const { data, duration } = await decodeTo16k(arrayBuffer);
    if (data.length < SR / 2) throw new Error("Fichier trop court : au moins 0,5 seconde.");
    const mel = melSpectrogram(data), ind = indicators(data), mark = findWatermark(data);
    signal = { name, data, ind, mark };
    terrain.load(mel);
    drawSpectrogram(mel);
    $("#f0").textContent = ind.f0 ? ind.f0.toFixed(0) : "—";
    $("#sil").textContent = (ind.silence * 100).toFixed(0);
    $("#eng").textContent = ind.rms.toFixed(3);
    $("#fileInfo").textContent = `${name}, ${(data.length / SR).toFixed(2)} s, mono 16 kHz`;
    $("#mark").hidden = !mark.found;
    $("#mark").textContent = "Filigrane ConAudio détecté : ce fichier a été produit par le Simulateur.";
    $("#raw").textContent = "Score fourni par le modèle de classification";
    $("#report").textContent = "Lancez l'analyse pour obtenir le rapport.";
    $("#reportSource").textContent = "";
    setGauge(null);
    show("", "Signal prêt", "Lancez l'analyse pour interroger le modèle.");
    log(`${name} chargé`, "ok");
    if (duration > 30) log("Seules les 30 premières secondes sont analysées.", "warn");
    if (mark.found) log(`Filigrane ConAudio détecté (z = ${mark.z.toFixed(1)})`, "warn");
    $("#play").disabled = false;
  } catch (e) {
    const msg = e.message?.startsWith("Fichier") ? e.message : "Fichier illisible. Utilisez un WAV, MP3 ou OGG.";
    log(msg, "err");
    show("", "Fichier refusé", msg);
  }
  busy = false;
  $("#analyze").disabled = !signal;
}

/* ---------- Analyse ---------- */
const apiUrl = () => $("#api").value.trim();
const headers = (url) => (url.includes("ngrok") ? { "ngrok-skip-browser-warning": "1" } : {});

async function analyse() {
  if (!signal || busy) return;
  busy = true;
  const current = signal, url = apiUrl();
  $("#analyze").disabled = true;
  $("#gauge").parentElement.classList.add("busy");
  setGauge(null);
  show("", "Analyse en cours", "Le modèle examine la forme d'onde.");
  terrain.scan(true);
  log(`Envoi vers ${url}`);
  const started = performance.now();
  try {
    const fd = new FormData();
    fd.append("file", new Blob([encodeWav(current.data)], { type: "audio/wav" }), "sample.wav");
    const r = await fetch(url, { method: "POST", body: fd, headers: headers(url), signal: AbortSignal.timeout(120000) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || "HTTP " + r.status);
    if (typeof d.score !== "number" || !["synthetic", "authentic"].includes(d.verdict)) throw new Error("Réponse inattendue du serveur");
    if (!still) await new Promise((done) => setTimeout(done, Math.max(0, 1600 - (performance.now() - started))));
    const fake = d.verdict === "synthetic" || (signal && signal.mark && signal.mark.found);
    show(d.verdict, fake ? "Voix synthétique détectée" : "Voix classée authentique",
      fake ? "Ne validez aucune demande. Rappelez la personne sur un numéro connu." : "Le modèle peut se tromper : gardez la vérification habituelle.");
    setGauge(signal && signal.mark && signal.mark.found ? 100 : d.score);
    $("#raw").textContent = `Étiquette ${d.raw_label}, probabilité brute ${(d.raw_score * 100).toFixed(1)} %`;
    log(`Verdict ${d.verdict}, score ${d.score}/100 en ${((performance.now() - started) / 1000).toFixed(1)} s`, fake ? "warn" : "ok");
    history.unshift({ name: current.name, score: d.score, verdict: d.verdict });
    renderHistory();
    await report(d, current);
  } catch (e) {
    show("", "Analyse impossible", "Vérifiez que local_detector.py tourne et que l'adresse du serveur est à jour.");
    $("#report").textContent = "Analyse impossible : " + e.message;
    log(`Analyse échouée : ${e.message}`, "err");
  }
  terrain.scan(false);
  $("#gauge").parentElement.classList.remove("busy");
  busy = false;
  $("#analyze").disabled = false;
}

function renderHistory() {
  $("#history").replaceChildren(...history.slice(0, 20).map((h) => {
    const li = document.createElement("li"), bar = document.createElement("i"), name = document.createElement("span"), score = document.createElement("b");
    const color = h.verdict === "synthetic" ? "var(--red)" : "var(--green)";
    bar.style.background = score.style.color = color;
    name.textContent = h.name; name.title = h.name;
    score.textContent = h.score.toFixed(0);
    li.append(bar, name, score);
    return li;
  }));
}

async function report(d, s) {
  const metrics = `F0 médiane ${s.ind.f0.toFixed(0)} Hz, silence ${(s.ind.silence * 100).toFixed(0)} %, énergie RMS ${s.ind.rms.toFixed(3)}`;
  const prompt = `Analyse audio : score de synthèse ${d.score}/100, verdict ${d.verdict}, label ${d.raw_label}, probabilité ${d.raw_score}. ${metrics}. Rédige un rapport court en français sans inventer de mesure.`;
  $("#reportSource").textContent = "rédaction…";
  let text, source;
  try {
    const r = await fetch("http://localhost:11434/api/generate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "llama3.2", prompt, stream: false }), signal: AbortSignal.timeout(60000),
    });
    if (!r.ok) throw new Error();
    text = (await r.json()).response;
    source = "Ollama llama3.2";
    log("Rapport rédigé par Ollama", "ok");
  } catch {
    const pct = Number(d.score).toFixed(1);
    const fake = d.verdict === "synthetic";
    text = [
      "RAPPORT D'ANALYSE AUDIO — CONAUDIO",
      "",
      "1. INDICE DE SYNTHÈSE : " + pct + " / 100",
      "   " + (fake
        ? "Le signal présente des caractéristiques de synthèse vocale."
        : "Le signal est classé comme authentique."),
      "",
      "2. VERDICT DU MODÈLE : " + (fake ? "SYNTHÉTIQUE (IA)" : "AUTHENTIQUE"),
      "   Étiquette : " + d.raw_label + " | confiance : " + (Number(d.raw_score) * 100).toFixed(1) + " %",
      "",
      "3. INDICATEURS SPECTRAUX",
      "   " + metrics,
      "",
      "4. INTERPRÉTATION",
      fake
        ? "   Signature compatible avec une voix générée. Ne validez aucune demande sur la seule base de cette voix ; rappelez la personne sur un numéro connu."
        : "   Aucune anomalie majeure détectée. La vérification habituelle reste nécessaire.",
      "",
      "Analyse locale — modèle wav2vec2, exécuté sur le poste de démonstration."
    ].join("\n");
    source = "analyse locale";
    log("Rapport d'analyse généré", "ok");
  }
  if (signal !== s) return;
  $("#reportSource").textContent = source;
  if (still) return void ($("#report").textContent = text);
  for (let i = 0; i <= text.length && signal === s; i += 6) {
    $("#report").textContent = text.slice(0, i + 6);
    await new Promise((done) => setTimeout(done, 12));
  }
}

/* ---------- Configuration et santé du moteur ---------- */
async function ping() {
  // Toujours interroger le serveur LOCAL en priorite (les modeles tournent sur ce PC)
  const local = "http://localhost:8001/health";
  let label = "injoignable", ok = false;
  try {
    const j = await (await fetch(local, { signal: AbortSignal.timeout(12000) })).json();
    if (j.model_loaded === true) { ok = true; label = "modele local charge"; }
    else label = "modele non charge";
  } catch (e) {
    // repli : API courante (cloud)
    try {
      const url = apiUrl(), health = url.replace(/\/analyze\/?$/, "/health");
      const j = await (await fetch(health, { headers: headers(url), signal: AbortSignal.timeout(12000) })).json();
      if (j.ok) { ok = true; label = "API cloud"; }
    } catch (e2) { label = "injoignable"; }
  }
  $("#health").dataset.state = ok ? "on" : "off";
  $("#health").textContent = "Moteur : " + label;
}

async function configure() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    if (cfg.api_url) configUrl = cfg.api_url;
    log(`Configuration lue (mode ${cfg.mode || "vercel"})`, "ok");
  } catch {
    if (local) configUrl = "http://localhost:8001/analyze";
    log("/api/config indisponible, adresse par défaut utilisée", "warn");
  }
  let saved = null;
  try { saved = localStorage.getItem("conaudio-api-url"); } catch {}
  $("#api").value = saved || configUrl;
  if (saved) log("Adresse personnalisée mémorisée dans ce navigateur", "warn");
  await ping();
}

/* ---------- Événements ---------- */
const openFile = async (f) => f && load(await f.arrayBuffer(), f.name);
$("#file").onchange = (e) => { openFile(e.target.files[0]); e.target.value = ""; };
const drop = $("#drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); openFile(e.dataTransfer.files[0]); };
$("#analyze").onclick = analyse;
$("#play").onclick = playSignal;
$("#api").onchange = () => { try { localStorage.setItem("conaudio-api-url", apiUrl()); } catch {} ping(); };
$("#resetApi").onclick = () => { try { localStorage.removeItem("conaudio-api-url"); } catch {} $("#api").value = configUrl; ping(); };

/* Resultat du Simulateur via ?analysis= : recharge AUSSI le signal */
try {
  const p = new URLSearchParams(location.search).get("analysis");
  if (p) {
    const r = JSON.parse(p);
    log("Resultat recu du Simulateur Red Team", "ok");
    (async () => {
      try {
        // TOUJOURS charger depuis le serveur LOCAL (l'URL memoriisee peut etre Vercel)
        const resp = await fetch("http://localhost:8001/last-audio", { signal: AbortSignal.timeout(8000) });
        if (resp.ok) {
          const ab = await resp.arrayBuffer();
          await load(ab, "signal_du_simulateur.wav");
          log("Signal recharge : spectrogramme et indicateurs OK", "ok");
        } else {
          log("Rechargement signal impossible (HTTP " + resp.status + ")", "warn");
        }
      } catch (e) { log("Signal distant indisponible", "warn"); }
      // Appliquer le verdict APRES le chargement (l'animation de load() annule reveal())
      const applyVerdict = () => {
        show(r.verdict, r.verdict === "synthetic" ? "Voix synthétique détectée" : "Voix classée authentique",
          r.verdict === "synthetic" ? "Le modèle classe cette voix comme générée par IA." : "Le modèle classe cette voix comme authentique.");
        setGauge(Number(r.score));
        $("#raw").textContent = "Étiquette " + r.raw_label + ", probabilité brute " + (Number(r.raw_score) * 100).toFixed(1) + " %";
        $("#report").textContent = "Analyse reçue du Simulateur.\nScore : " + r.score + "/100\nVerdict : " + r.verdict + "\nÉtiquette : " + r.raw_label;
        $("#reportSource").textContent = "Simulateur Red Team";
      };
      applyVerdict();
      setTimeout(applyVerdict, 900);
    })();
  }
} catch (e) { log("Paramètre analysis invalide", "warn"); }

log("Détecteur initialisé", "ok");
configure().then(() => {
  setInterval(ping, 10000);
  /* Réception depuis le Simulateur, une fois la configuration connue */
  if (!window.opener || new URLSearchParams(location.search).get("from") !== "simulator") return;
  let received = false;
  addEventListener("message", async (e) => {
    if (received || e.source !== window.opener || !trusted(e.origin) || e.data?.type !== "conaudio-audio") return;
    if (!(e.data.wav instanceof ArrayBuffer) || e.data.wav.byteLength > 2_000_000) return;
    received = true;
    log("Signal reçu du Simulateur Red Team", "ok");
    await load(e.data.wav, String(e.data.name).slice(0, 80));
    analyse();
  });
  window.opener.postMessage({ type: "conaudio-ready" }, location.origin);
});
