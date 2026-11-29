// DSP navigateur : FFT, spectrogramme Mel, F0, silence, RMS, filigrane ConAudio, WAV.
export const SR = 16000;
export const MEL_BANDS = 64;
export const HOP = 256;

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const a = i + j, b = a + len / 2;
        const vr = re[b] * cr - im[b] * ci, vi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - vr; im[b] = im[a] - vi; re[a] += vr; im[a] += vi;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}

const hzToMel = (h) => 2595 * Math.log10(1 + h / 700);
const melToHz = (m) => 700 * (10 ** (m / 2595) - 1);

/** Spectrogramme Mel normalisé entre 0 et 1 (plage de 70 dB sous le maximum). */
export function melSpectrogram(x) {
  const N = 1024, top = hzToMel(SR / 2);
  const bins = Array.from({ length: MEL_BANDS + 2 }, (_, i) => (melToHz((top * i) / (MEL_BANDS + 1)) * N) / SR);
  const frames = [];
  let max = -Infinity;
  for (let off = 0; off + N <= x.length; off += HOP) {
    const re = new Float32Array(N), im = new Float32Array(N);
    for (let i = 0; i < N; i++) re[i] = x[off + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1)));
    fft(re, im);
    const row = new Float32Array(MEL_BANDS);
    for (let b = 0; b < MEL_BANDS; b++) {
      const l = bins[b], c = bins[b + 1], r = bins[b + 2];
      let e = 0, w = 0;
      for (let k = Math.ceil(l); k <= r && k < N / 2; k++) {
        const g = k < c ? (k - l) / (c - l) : (r - k) / (r - c);
        e += g * (re[k] ** 2 + im[k] ** 2); w += g;
      }
      if (!w) { const k = Math.round(c); e = re[k] ** 2 + im[k] ** 2; w = 1; }
      row[b] = 10 * Math.log10(e / w + 1e-10);
      if (row[b] > max) max = row[b];
    }
    frames.push(row);
  }
  for (const row of frames) for (let b = 0; b < MEL_BANDS; b++) row[b] = Math.max(0, (row[b] - max + 70) / 70);
  return frames;
}

function framePitch(x, s, size = 640) {
  const minLag = 40, maxLag = 200; // 400 Hz à 80 Hz
  if (s + size + maxLag >= x.length) return 0;
  let e0 = 0;
  for (let i = 0; i < size; i++) e0 += x[s + i] ** 2;
  if (e0 / size < 1e-4) return 0;
  const r = new Float32Array(maxLag + 1);
  let best = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let c = 0, e = 0;
    for (let i = 0; i < size; i++) { c += x[s + i] * x[s + i + lag]; e += x[s + i + lag] ** 2; }
    r[lag] = c / Math.sqrt(e0 * e + 1e-12);
    if (r[lag] > best) best = r[lag];
  }
  if (best < 0.5) return 0;
  for (let lag = minLag + 1; lag < maxLag; lag++)
    if (r[lag] >= best * 0.9 && r[lag] >= r[lag - 1] && r[lag] >= r[lag + 1]) return SR / lag;
  return 0;
}

export function indicators(x) {
  const f0 = [];
  for (let s = 0; s < x.length; s += 320) { const f = framePitch(x, s); if (f) f0.push(f); }
  f0.sort((a, b) => a - b);
  let silent = 0, energy = 0;
  for (const v of x) { if (Math.abs(v) < 0.01) silent++; energy += v * v; }
  return { f0: f0.length ? f0[f0.length >> 1] : 0, silence: silent / x.length, rms: Math.sqrt(energy / x.length) };
}

/** Recherche le filigrane du Simulateur ConAudio (corrélation sur le signal différencié). */
export function findWatermark(x) {
  const chips = new Float32Array(4096);
  let s = 0x0c0a0d10;
  for (let i = 0; i < chips.length; i++) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; chips[i] = s >>> 31 ? 1 : -1; }
  let xy = 0, xx = 0, yy = 0;
  for (let i = 1; i < x.length; i++) {
    const a = x[i] - x[i - 1], b = chips[i % 4096] - chips[(i - 1) % 4096];
    xy += a * b; xx += a * a; yy += b * b;
  }
  const z = xx && yy ? (xy / Math.sqrt(xx * yy)) * Math.sqrt(x.length) : 0;
  return { found: z > 6, z };
}

export async function decodeTo16k(arrayBuffer, maxSeconds = 30) {
  const ctx = new AudioContext();
  try {
    const buf = await ctx.decodeAudioData(arrayBuffer);
    const off = new OfflineAudioContext(1, Math.max(1, Math.floor(Math.min(buf.duration, maxSeconds) * SR)), SR);
    const src = off.createBufferSource();
    src.buffer = buf; src.connect(off.destination); src.start();
    return { data: (await off.startRendering()).getChannelData(0).slice(), duration: buf.duration };
  } finally { await ctx.close(); }
}

export function encodeWav(x) {
  const v = new DataView(new ArrayBuffer(44 + x.length * 2));
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, SR, true); v.setUint32(28, SR * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) {
    const s = Math.max(-1, Math.min(1, x[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return v.buffer;
}
