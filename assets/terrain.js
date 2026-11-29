// Relief acoustique 3D : chaque crête est un instant du spectrogramme Mel.
import { MEL_BANDS } from "./dsp.js";

export function createTerrain(canvas) {
  const g = canvas.getContext("2d");
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ROWS = 64;
  let rows = null, shownAt = 0, scanning = false, tint = [88, 232, 255], target = tint, aim = 0, look = 0;

  canvas.addEventListener("pointermove", (e) => {
    const b = canvas.getBoundingClientRect();
    aim = (e.clientX - b.left) / b.width - 0.5;
  });
  canvas.addEventListener("pointerleave", () => (aim = 0));

  function frame(ms) {
    requestAnimationFrame(frame);
    const t = ms / 1000;
    const dpr = Math.min(2, devicePixelRatio || 1);
    const W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
    if (!W) return;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    g.clearRect(0, 0, W, H);
    look += (aim - look) * 0.06;
    tint = tint.map((c, i) => c + (target[i] - c) * 0.05);
    const reveal = calm ? 1 : Math.min(1, (t - shownAt) / 1.8);
    const scan = (t * 0.55) % 1;

    for (let r = 0; r < ROWS; r++) {
      const depth = r / (ROWS - 1); // 0 = fond, 1 = avant
      if (rows && depth > reveal) break;
      const scale = 0.5 + depth * 0.5;
      const y = H * (0.44 + 0.49 * depth ** 1.25);
      const width = W * 0.96 * scale;
      const x0 = (W - width) / 2 + look * W * 0.12 * (1 - depth);
      const lit = scanning ? Math.max(0, 1 - Math.abs(depth - scan) * 11) : 0;
      const crest = [];
      for (let b = 0; b < MEL_BANDS; b++) {
        let v;
        if (rows) v = rows[r][b] ** 2.2;
        else {
          const w = calm ? 0 : t;
          v = 0.07 + 0.09 * Math.max(0, Math.sin(b * 0.21 + w * 1.1 + r * 0.17)) * Math.sin(r * 0.11 - w * 0.7) ** 2 * Math.sin((Math.PI * b) / MEL_BANDS);
        }
        crest.push([x0 + (b / (MEL_BANDS - 1)) * width, y - v * H * 0.23 * scale * (1 + lit * 0.35)]);
      }
      g.beginPath();
      g.moveTo(x0, y);
      crest.forEach(([px, py]) => g.lineTo(px, py));
      g.lineTo(x0 + width, y);
      const fill = g.createLinearGradient(0, y - H * 0.25, 0, y);
      fill.addColorStop(0, `rgba(10,42,74,${0.92})`);
      fill.addColorStop(1, "rgba(3,12,28,.96)");
      g.fillStyle = fill;
      g.fill();
      g.beginPath(); // seule la crête est tracée
      crest.forEach(([px, py], i) => (i ? g.lineTo(px, py) : g.moveTo(px, py)));
      const [cr, cg, cb] = lit > 0.05 ? [235, 253, 255] : tint;
      g.strokeStyle = `rgba(${cr | 0},${cg | 0},${cb | 0},${Math.min(1, 0.16 + depth * 0.68 + lit)})`;
      g.lineWidth = dpr * (0.6 + depth * 0.7 + lit * 1.6);
      g.stroke();
    }
  }
  requestAnimationFrame(frame);

  return {
    load(frames) {
      rows = Array.from({ length: ROWS }, (_, r) => {
        const a = Math.floor((r / ROWS) * frames.length), z = Math.max(a + 1, Math.floor(((r + 1) / ROWS) * frames.length));
        const row = new Float32Array(MEL_BANDS);
        for (let i = a; i < z; i++) for (let b = 0; b < MEL_BANDS; b++) row[b] = Math.max(row[b], frames[i]?.[b] || 0);
        return row;
      });
      shownAt = performance.now() / 1000;
      target = [88, 232, 255];
    },
    scan(on) { scanning = on; },
    verdict(v) { target = v === "synthetic" ? [255, 112, 98] : v === "authentic" ? [82, 240, 168] : [88, 232, 255]; },
  };
}
