/* Core and arms of one nanostar mask; a port of src/branches.py (see there for the method).
 * starBranches(mask, width, height, image) -> {center, radius, arms: [{base, tip, length,
 * width, reach, angle, gap, flag}]} in mask pixels as [x, y], or null for an empty mask.
 * image: [left, top, right, bottom] of the whole image, if the mask is a crop of it.
 * flag: "" or why the length is doubtful ("cut", "bent", "short", "base"). */
"use strict";
(function (root) {
  const CORES = [0.7, 0.8, 0.9], MIN_LENGTH = 1.0, MIN_REACH = 0.5, MIN_PIECE = 0.02, WORK_SIZE = 320;
  const SHORT = 2.0, DOUBT = 0.15, BENT = 0.04, OUTSIDE = 0.05;
  const STEPS = [[-1, 0, 1], [1, 0, 1], [0, -1, 1], [0, 1, 1],
                 [-1, -1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [1, 1, Math.SQRT2]];

  // Euclidean distance of every set pixel to the nearest unset one (Felzenszwalb).
  function distance(m, w, h) {
    const n = Math.max(w, h), d = new Float64Array(w * h), f = new Float64Array(n);
    const v = new Int32Array(n), z = new Float64Array(n + 1);
    const line = (start, step, len) => {
      let k = -1;
      for (let q = 0; q < len; q++) {
        f[q] = d[start + q * step];
        if (f[q] === Infinity) continue;
        let s = -Infinity;
        while (k >= 0) {
          s = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * (q - v[k]));
          if (s > z[k]) break;
          k--;
        }
        if (k < 0) s = -Infinity;
        v[++k] = q; z[k] = s; z[k + 1] = Infinity;
      }
      if (k < 0) return;
      for (let q = 0, j = 0; q < len; q++) {
        while (z[j + 1] < q) j++;
        d[start + q * step] = (q - v[j]) ** 2 + f[v[j]];
      }
    };
    for (let i = 0; i < d.length; i++) d[i] = m[i] ? Infinity : 0;
    for (let x = 0; x < w; x++) line(x, w, h);
    for (let y = 0; y < h; y++) line(y * w, 1, w);
    return d.map(Math.sqrt);
  }

  // 8-connected parts: labels from 1 and their sizes. The outermost pixels must be unset.
  function parts(m, w, h) {
    const label = new Int32Array(w * h), size = [0], stack = [];
    const jump = STEPS.map(([dx, dy]) => dy * w + dx);
    for (let i = 0; i < m.length; i++) {
      if (!m[i] || label[i]) continue;
      const k = size.length;
      size.push(0); label[i] = k; stack.push(i);
      while (stack.length) {
        const p = stack.pop();
        size[k]++;
        for (let s = 0; s < 8; s++) {
          const q = p + jump[s];
          if (m[q] && !label[q]) { label[q] = k; stack.push(q); }
        }
      }
    }
    return { label, size };
  }

  // Dijkstra: lowers `cost` (and sets `from`) starting at `starts`, which get cost 0.
  function spread(price, cost, from, starts, w, h) {
    const keys = [], items = [];
    const push = (key, item) => {
      let i = keys.length;
      keys.push(key); items.push(item);
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (keys[p] <= key) break;
        keys[i] = keys[p]; items[i] = items[p]; i = p;
      }
      keys[i] = key; items[i] = item;
    };
    const pop = () => {
      const top = items[0], key = keys.pop(), item = items.pop(), n = keys.length;
      if (n) {
        let i = 0;
        for (;;) {
          let c = 2 * i + 1;
          if (c >= n) break;
          if (c + 1 < n && keys[c + 1] < keys[c]) c++;
          if (keys[c] >= key) break;
          keys[i] = keys[c]; items[i] = items[c]; i = c;
        }
        keys[i] = key; items[i] = item;
      }
      return top;
    };
    const jump = STEPS.map(([dx, dy]) => dy * w + dx);
    for (const s of starts) { cost[s] = 0; push(0, s); }
    while (keys.length) {
      const key = keys[0], p = pop();
      if (key > cost[p]) continue;
      const x = p % w, here = price[p];
      for (let k = 0; k < 8; k++) {
        const q = p + jump[k], dx = STEPS[k][0];
        if (q < 0 || q >= cost.length || x + dx < 0 || x + dx >= w) continue;
        const c = key + STEPS[k][2] * (here + price[q]) / 2;
        if (c < cost[q]) { cost[q] = c; if (from) from[q] = p; push(c, q); }
      }
    }
  }

  function shrink(m, w, h, w2, h2) {           // area average, then threshold at one half
    const out = new Uint8Array(w2 * h2), fx = w / w2, fy = h / h2;
    for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) {
      let sum = 0;
      const y1 = (y + 1) * fy, x1 = (x + 1) * fx;
      for (let b = Math.floor(y * fy); b < Math.min(y1, h); b++)
        for (let a = Math.floor(x * fx); a < Math.min(x1, w); a++)
          if (m[b * w + a]) sum += (Math.min(b + 1, y1) - Math.max(b, y * fy)) * (Math.min(a + 1, x1) - Math.max(a, x * fx));
      out[y * w2 + x] = sum > 0.5 * fx * fy ? 1 : 0;
    }
    return out;
  }

  const median = (a) => {
    const s = Float64Array.from(a).sort(), k = s.length >> 1;
    return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2;
  };
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);

  function smooth(path, sigma) {
    const r = Math.floor(4 * sigma + 0.5), last = path.length - 1;
    return path.map((_, i) => {
      let x = 0, y = 0, sum = 0;
      for (let k = -r; k <= r; k++) {
        const g = Math.exp(-0.5 * (k / sigma) ** 2), p = path[Math.min(Math.max(i + k, 0), last)];
        x += g * p[0]; y += g * p[1]; sum += g;
      }
      return [x / sum, y / sum];
    });
  }

  function toOutline(path, half, inside) {
    path = smooth(path, Math.max(1, half / 2));
    const end = path[path.length - 1];
    const keep = Math.max(path.filter((p) => dist(p, end) > half).length, Math.min(3, path.length));
    const line = path.slice(0, keep), far = straight(line, half, inside);
    return far ? line.concat([far]) : path;
  }

  // Where `line`, continued straight, leaves the mask. null if the line has no direction.
  function straight(line, half, inside) {
    const last = line[line.length - 1];
    const behind = line.find((p) => dist(p, last) <= 3 * half), d = dist(last, behind);
    if (!d) return null;
    const sx = 0.25 * (last[0] - behind[0]) / d, sy = 0.25 * (last[1] - behind[1]) / d;
    let [x, y] = last;
    while (inside(x + sx, y + sy)) { x += sx; y += sy; }
    return [x, y];
  }

  // Where the walk from `start` in quarter `step`s enters `core`; null if it leaves the mask
  // or gets farther than `limit` first.
  function back(start, step, limit, inside, core) {
    for (let k = 0; k <= Math.floor(4 * limit); k++) {
      const x = start[0] + 0.25 * k * step[0], y = start[1] + 0.25 * k * step[1];
      if (!inside(x, y)) return null;
      if (core(x, y)) return [x, y];
    }
    return null;
  }

  function starBranches(mask, width, height, image = [0, 0, width, height]) {
    let x0 = width, y0 = height, x1 = -1, y1 = -1;
    for (let y = 0, i = 0; y < height; y++) for (let x = 0; x < width; x++, i++) if (mask[i]) {
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    if (x1 < 0) return null;
    let cw = x1 - x0 + 1, ch = y1 - y0 + 1, crop = new Uint8Array(cw * ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) crop[y * cw + x] = mask[(y + y0) * width + x + x0] ? 1 : 0;
    const scale = Math.min(1, WORK_SIZE / Math.max(cw, ch));
    if (scale < 1) {
      const w2 = Math.max(1, Math.round(cw * scale)), h2 = Math.max(1, Math.round(ch * scale));
      crop = shrink(crop, cw, ch, w2, h2); cw = w2; ch = h2;
    }
    const w = cw + 2, h = ch + 2, m = new Uint8Array(w * h);
    let area = 0;
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) area += m[(y + 1) * w + x + 1] = crop[y * cw + x];
    if (!area) return null;
    const { label, size } = parts(m, w, h);
    for (let i = 0; i < m.length; i++) if (m[i] && size[label[i]] < MIN_PIECE * area) m[i] = 0;
    const pieces = size.filter((s, k) => k && s >= MIN_PIECE * area).length;

    const depth = distance(m, w, h);
    let center = 0;
    for (let i = 0; i < depth.length; i++) if (depth[i] > depth[center]) center = i;
    const radius = depth[center];
    const cores = CORES.map((part) => {
      const limit = part * radius, toDeep = distance(depth.map((d) => (d < limit ? 1 : 0)), w, h);
      const core = parts(m.map((v, i) => (v && toDeep[i] < limit ? 1 : 0)), w, h).label;
      const mask = core.map((k) => (k === core[center] ? 1 : 0));
      return (x, y) => mask[Math.round(y) * w + Math.round(x)];
    });
    const known = new Int32Array(w * h);
    for (let i = 0; i < known.length; i++) known[i] = cores[0](i % w, Math.floor(i / w));

    const outside = pieces > 1 ? 5 : Infinity;
    const middle = depth.map((d, i) => (m[i] ? 1 + (radius / Math.max(d, 1)) ** 2 : outside * radius ** 2));
    const from = new Int32Array(w * h).fill(-1);
    spread(middle, new Float64Array(w * h).fill(Infinity), from, [center], w, h);
    const walk = Float64Array.from(m, (v) => (v ? 1 : outside)), reach = new Float64Array(w * h).fill(Infinity);
    let fresh = [];
    known.forEach((k, i) => { if (k) fresh.push(i); });
    const inside = (x, y) => m[Math.round(y) * w + Math.round(x)];

    const arms = [];
    while (arms.length < 30) {
      spread(walk, reach, null, fresh, w, h);
      let tip = -1;
      for (let i = 0, far = 0; i < m.length; i++) if (reach[i] > far && m[i]) { tip = i; far = reach[i]; }
      if (tip < 0 || reach[tip] < Math.max(MIN_REACH * radius, 1.5)) break;
      const path = [], half = [];
      for (let p = tip; p >= 0; p = from[p]) if (!known[p]) { path.unshift([p % w, Math.floor(p / w)]); half.unshift(depth[p]); }
      fresh = [];
      path.forEach(([px, py], i) => {
        const r = Math.ceil(half[i]);
        for (let y = Math.max(py - r, 0); y <= Math.min(py + r, h - 1); y++)
          for (let x = Math.max(px - r, 0); x <= Math.min(px + r, w - 1); x++) {
            const q = y * w + x;
            if (m[q] && !known[q] && (x - px) ** 2 + (y - py) ** 2 <= r * r) { known[q] = 1; fresh.push(q); }
          }
      });
      let line = toOutline(path, median(half), inside);
      let length = 0;
      for (let i = 1; i < line.length; i++) length += dist(line[i], line[i - 1]);
      const n = half.length;
      const armWidth = 2 * median(half.slice(Math.floor(n / 5), Math.max(Math.floor(n * 4 / 5), 1))) - 0.5;
      if (length < MIN_LENGTH * armWidth) continue;
      // One straight line: from the tip through the start of the centre line and on to the core, at
      // most one core radius farther (the foot may be hidden under another arm).
      const start = line[0], end = line[line.length - 1], chord = dist(start, end);
      const step = [(start[0] - end[0]) / chord, (start[1] - end[1]) / chord];
      const [near, mid, far] = cores.map((core) => back(start, step, radius, inside, core));
      const base = mid || start;
      let off = 0;
      for (let i = 0; i < 50; i++) if (!inside(base[0] + (end[0] - base[0]) * i / 49, base[1] + (end[1] - base[1]) * i / 49)) off++;
      const doubt = dist(far || [start[0] + radius * step[0], start[1] + radius * step[1]], near || start);
      const flag = length > (1 + BENT) * chord || off / 50 > OUTSIDE ? "bent"
        : dist(end, base) < SHORT * armWidth ? "short" : doubt > DOUBT * dist(end, base) ? "base" : "";
      arms.push({ base, end, armWidth, flag });
    }

    const out = (p) => [(p[0] - 0.5) / scale + x0 - 0.5, (p[1] - 0.5) / scale + y0 - 0.5];
    const origin = out([center % w, Math.floor(center / w)]);
    const result = arms.map((arm) => {
      const base = out(arm.base), tip = out(arm.end), armWidth = arm.armWidth;
      const cut = tip[0] < image[0] + 2 || tip[1] < image[1] + 2 || tip[0] > image[2] - 3 || tip[1] > image[3] - 3;
      return {
        base, tip, length: dist(base, tip), width: armWidth / scale, reach: dist(tip, origin),
        angle: (Math.atan2(tip[1] - base[1], tip[0] - base[0]) * 180 / Math.PI + 360) % 360, gap: 360,
        flag: cut ? "cut" : arm.flag,
      };
    }).sort((a, b) => a.angle - b.angle);
    result.forEach((a, i) => { a.gap = (result[(i + 1) % result.length].angle - a.angle + 360) % 360 || 360; });
    return { center: origin, radius: (radius - 0.5) / scale, arms: result };
  }

  root.starBranches = starBranches;
  if (typeof module !== "undefined") module.exports = starBranches;
})(typeof globalThis !== "undefined" ? globalThis : this);
