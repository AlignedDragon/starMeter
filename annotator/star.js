/* starMeter additions to the VIA annotator:
 *   - point tool: + and - clicks reshape a star with SAM 3 (left / right mouse button, or tap)
 *   - touch and pen input, pinch / wheel zoom, a finger-sized toolbar
 *   - one button (or H) hides every mask
 *   - arm lengths and widths, measured live (branches.js)
 *   - each image is saved to annotator/serve.py as soon as it changes
 * Points and brush edit the same mask session (va._brush, see _via_brush.js), so they can be mixed.
 */
'use strict';
(() => {
const FA = _via_file_annotator.prototype, va = via.va, stage = va.c;
const LOW = 288, INPUT = 1008, MAX_ZOOM = 16;
const annotator = () => va.view_mode === _VIA_VIEW_MODE.IMAGE1 && va.file_annotator[0] && va.file_annotator[0][0];
const ready = () => { const fa = annotator(); return fa && fa.input ? fa : null; };
const say = text => _via_util_msg_show(text);
const session = () => { const fa = ready(), b = va._brush; return fa && b && b.vid === fa.vid ? b : null; };

// ---------------------------------------------------------------- toolbar
let tool = 'plus', fresh = false, busy = false;
const arms = { on: false, worker: null, known: new Map() };   // region id -> { tag, star }
const bar = document.createElement('div');
bar.id = 'star_bar';
new ResizeObserver(() => document.body.style.setProperty('--bar', bar.offsetHeight + 'px')).observe(bar);
document.getElementById('via_container').appendChild(bar);
const buttons = {};
function button(name, text, title, run) {
  const el = document.createElement('button');
  el.type = 'button'; el.className = name; el.textContent = text; el.title = title;
  el.setAttribute('aria-label', title);
  el.onclick = () => { run(); el.blur(); refresh(); };
  bar.appendChild(el);
  return buttons[name] = el;
}
const gap = () => bar.appendChild(Object.assign(document.createElement('span'), { className: 'gap' }));
button('prev', '‹', 'Previous image', () => via.vm._on_prev_view());
button('next', '›', 'Next image', () => via.vm._on_next_view());
gap();
button('plus', '+ Point', 'Add to the star (left mouse button)', () => use('plus'));
button('minus', '− Point', 'Remove from the star (right mouse button)', () => use('minus'));
button('brush', 'Brush', 'Paint (right mouse button erases)', () => use('brush'));
button('erase', 'Erase', 'Erase with the brush', () => use('erase'));
const size = document.createElement('label');
size.innerHTML = 'Size <input type="range" min="3" max="150" value="25" aria-label="Brush size">';
size.firstElementChild.oninput = e => { va.brush_radius = +e.target.value; };
bar.appendChild(size);
gap();
button('new', 'New star', 'The next + point starts a new star, even on top of another one', () => { finish(); fresh = !fresh; if (fresh) use('plus'); });
button('undo', 'Undo', 'Undo (Ctrl+Z)', () => ready() && ready()._brush_undo());
button('redo', 'Redo', 'Redo (Ctrl+Shift+Z)', () => ready() && ready()._brush_redo());
button('delete', 'Delete', 'Delete the star being edited', remove);
button('cancel', 'Cancel', 'Drop the changes to this star (Esc)', () => ready() && ready()._brush_discard());
button('done', 'Done', 'Keep this star (Enter)', finish);
gap();
button('masks', 'Hide masks', 'Hide or show all masks (H)', () => hide(!hidden()));
button('branches', 'Branches', 'Show or hide the measured arms', () => { arms.on = !arms.on; ready() && ready()._creg_draw_all(); });
const status = bar.appendChild(Object.assign(document.createElement('span'), { id: 'star_status' }));
status.setAttribute('role', 'status');

const hidden = () => document.body.classList.contains('masks-hidden');
function hide(on) { document.body.classList.toggle('masks-hidden', on); refresh(); }

function use(name) {
  tool = name;
  if (name) {
    va.region_draw_shape = _VIA_RSHAPE.BRUSH;     // VIA then routes the shared shortcuts to the brush code
    va.brush_erase = name === 'erase';
    for (const el of Object.values(via.cp.shape_selector_list || {})) el.classList.remove('svg_button_selected');
  }
  refresh();
}

function refresh() {
  const b = session();
  for (const name of ['plus', 'minus', 'brush', 'erase']) buttons[name].classList.toggle('on', tool === name);
  buttons.new.classList.toggle('on', fresh);
  buttons.masks.classList.toggle('on', hidden());
  buttons.branches.classList.toggle('on', arms.on);
  buttons.masks.textContent = hidden() ? 'Show masks' : 'Hide masks';
  buttons.masks.setAttribute('aria-pressed', hidden());
  size.style.display = tool === 'brush' || tool === 'erase' ? '' : 'none';
  size.querySelector('input').value = va.brush_radius || 25;
  for (const name of ['done', 'cancel']) buttons[name].disabled = !b;
  buttons.delete.disabled = !b || b.mid === null;
  buttons.undo.disabled = !b || !b.undo.length;
  buttons.redo.disabled = !b || !b.redo.length;
  const fa = ready();
  if (fa) fa._brush_redraw();
}

function finish() { const fa = ready(); if (fa && session()) { fa._brush_finish(); fa._creg_draw_all(); } }
function remove() {
  const fa = ready(), b = session();
  if (!b || b.mid === null) return;
  va._brush = null;
  fa.d.metadata_delete_bulk(b.vid, [b.mid], true);
  say('Star deleted.');
}

// VIA's own shape buttons switch the star tools off; its brush icon is the same tool as ours
via.cp.on_event('region_shape', 'star', (_, { shape }) => use(shape === 'BRUSH' ? 'brush' : null));

// ---------------------------------------------------------------- mask session shared by points and brush
function begin(fa, mid) {
  const b = fa._brush_begin_session(mid);
  Object.assign(b, { clicks: [], logits: null, scratch: b.mid === null, version: Math.random(), name: fa.d.store.file[fa.fid].fname.replace(/\.[^.]*$/, '') });
  b.anchor = b.scratch ? null : thickest(b);
  fresh = false;
  fa._creg_draw_all();
  return b;
}

// smallest star under the point, so a small star on top of a big one can be picked
function starAt(fa, cx, cy) {
  const area = xy => { let a = 0; for (let i = 1, j = xy.length - 2; i < xy.length; j = i, i += 2) a += xy[j] * xy[i + 1] - xy[i] * xy[j + 1]; return Math.abs(a); };
  return fa._is_point_inside_existing_regions(cx, cy)
    .filter(mid => fa.creg[mid][0] === _VIA_RSHAPE.POLYGON)
    .sort((a, b) => area(fa.creg[a]) - area(fa.creg[b]))[0] ?? null;
}

// record a change as the list of flipped pixels: flipping them again undoes it, and once more redoes it
function record(b, idx, before) {
  b.version = Math.random();
  if (idx.length) b.modified = true;
  b.undo.push({ idx, state: before });
  if (b.undo.length > 40) b.undo.shift();
  b.redo = [];
}
const state = b => ({ clicks: b.clicks, logits: b.logits, scratch: b.scratch });
function step(fa, from, to) {
  const b = session();
  if (busy || !b || !b[from].length) return;
  const { idx, state: other } = b[from].pop();
  for (const i of idx) b.mask[i] ^= 1;
  b[to].push({ idx, state: state(b) });
  Object.assign(b, other);
  b.version = Math.random();
  fa._brush_render_mask_to_canvas(b);
  if (arms.on) fa._creg_draw_all();
  refresh();
}
FA._brush_undo = function() { step(this, 'undo', 'redo'); };
FA._brush_redo = function() { step(this, 'redo', 'undo'); };
FA._brush_stroke_end = function(b) {
  if (b.cur_idx.length) {
    record(b, b.cur_idx, state(b));
    b.logits = null;                              // the decoder must now start from the painted mask
    b.scratch = false;
    b.anchor = b.anchor || thickest(b);
  }
  b.painting = false;
  b.last_ix = undefined;
};
for (const name of ['_brush_finish', '_brush_discard', '_brush_keydown']) {
  const original = FA[name];
  FA[name] = function(e) {
    if (busy && name !== '_brush_keydown') return;
    const used = original.call(this, e);
    if (name === '_brush_keydown') { if (tool === 'brush' || tool === 'erase') tool = va.brush_erase ? 'erase' : 'brush'; else va.brush_erase = false; }
    else this._creg_draw_all();
    refresh();
    return used;
  };
}

// ---------------------------------------------------------------- SAM 3 clicks
let worker = null, waiting = null, loaded = '';
function decoder() {
  if (worker) return worker;
  worker = new Worker('decoder-worker.js');
  worker.onmessage = ({ data }) => {
    if (data.type === 'image') { loaded = data.name; return; }
    if (data.id === undefined) return;            // a failed preload: reported when the user clicks
    if (waiting && data.id === waiting.id) { waiting.done(data); waiting = null; }
  };
  worker.onerror = e => { if (waiting) { waiting.done({ type: 'error', message: e.message || 'The click tool could not start.' }); waiting = null; } worker = null; };
  return worker;
}
const run = message => new Promise(done => { waiting = { id: message.id, done }; decoder().postMessage(message); });

async function click(fa, ix, iy, label) {
  if (busy) return;
  if (hidden()) hide(false);
  let b = session();
  if (!b) {
    const mid = fresh ? null : starAt(fa, ix * fa.fscale, iy * fa.fscale);
    if (mid !== null) { begin(fa, mid); refresh(); say('Star selected. + adds a part, − removes one, Done keeps it.'); return; }
    if (!label) { say('Tap a star to select it, or use + to start a new one.'); return; }
    b = begin(fa, null);
  }
  busy = true;
  const before = state(b), clicks = b.clicks.concat({ x: ix, y: iy, label });
  b.clicks = clicks;
  if (loaded !== b.name) say('Loading this image for the click tool…');
  refresh();
  const all = b.anchor ? [b.anchor, ...clicks] : clicks;
  const first = b.scratch && clicks.length === 1;
  const answer = await run({
    type: 'decode', id: Date.now() + Math.random(), name: b.name, first,
    points: all.flatMap(p => [p.x * INPUT / fa.original_width, p.y * INPUT / fa.original_height]),
    labels: all.map(p => p.label),
    previous: first ? null : b.logits || toLogits(b),
  });
  busy = false;
  if (va._brush !== b) return refresh();          // the user moved on to another image
  if (answer.type === 'error') {
    b.clicks = before.clicks;
    if (b.scratch && !b.clicks.length) va._brush = null;
    say(answer.message);
    return refresh();
  }
  loaded = b.name;
  const next = toMask(answer.logits, b);
  const idx = b.scratch ? difference(b, next) : changeUnder(b, next, ix * b.s, iy * b.s);
  record(b, idx, before);
  b.logits = b.scratch ? answer.logits.map(v => Math.max(-32, Math.min(32, v))) : null;
  for (const i of idx) b.mask[i] ^= 1;
  if (!idx.length) say('No change there. Try another point or the brush.');
  const now = ready();
  if (now) { now._brush_render_mask_to_canvas(b); if (arms.on) now._creg_draw_all(); }
  refresh();
}

// session mask -> decoder input: average coverage per cell, as logits from -10 to 10
function toLogits(b) {
  const out = new Float32Array(LOW * LOW);
  for (let v = 0; v < LOW; v++) {
    const y0 = Math.floor(v * b.mh / LOW), y1 = Math.max(y0 + 1, Math.floor((v + 1) * b.mh / LOW));
    for (let u = 0; u < LOW; u++) {
      const x0 = Math.floor(u * b.mw / LOW), x1 = Math.max(x0 + 1, Math.floor((u + 1) * b.mw / LOW));
      let sum = 0;
      for (let y = y0; y < y1; y++) for (let x = x0, i = y * b.mw + x0; x < x1; x++, i++) sum += b.mask[i];
      out[v * LOW + u] = 20 * sum / ((y1 - y0) * (x1 - x0)) - 10;
    }
  }
  return out;
}

// decoder output -> session mask (bilinear, thresholded at 0)
function toMask(low, b) {
  const out = new Uint8Array(b.mw * b.mh), at = new Int32Array(b.mw), next = new Int32Array(b.mw), part = new Float32Array(b.mw);
  for (let x = 0; x < b.mw; x++) {
    const u = Math.max(0, Math.min(LOW - 1, (x + 0.5) * LOW / b.mw - 0.5));
    at[x] = Math.floor(u); next[x] = Math.min(LOW - 1, at[x] + 1); part[x] = u - at[x];
  }
  for (let y = 0, i = 0; y < b.mh; y++) {
    const v = Math.max(0, Math.min(LOW - 1, (y + 0.5) * LOW / b.mh - 0.5));
    const r0 = Math.floor(v) * LOW, r1 = Math.min(LOW - 1, Math.floor(v) + 1) * LOW, q = v - Math.floor(v);
    for (let x = 0; x < b.mw; x++, i++) {
      const top = low[r0 + at[x]] * (1 - part[x]) + low[r0 + next[x]] * part[x];
      const low_ = low[r1 + at[x]] * (1 - part[x]) + low[r1 + next[x]] * part[x];
      if (top * (1 - q) + low_ * q > 0) out[i] = 1;
    }
  }
  return out;
}

function difference(b, next) {
  const idx = [];
  for (let i = 0; i < next.length; i++) if (next[i] !== b.mask[i]) idx.push(i);
  return idx;
}

// When correcting a star, accept only the changed area under the click; the rest of the mask stays as it was.
function changeUnder(b, next, mx, my) {
  const { mw, mh, mask } = b, reach = 20 * b.s;   // 20 image pixels
  let start = -1, nearest = reach * reach;
  for (let y = Math.max(0, Math.floor(my - reach)); y <= Math.min(mh - 1, my + reach); y++)
    for (let x = Math.max(0, Math.floor(mx - reach)); x <= Math.min(mw - 1, mx + reach); x++) {
      const i = y * mw + x, d = (x - mx) ** 2 + (y - my) ** 2;
      if (d <= nearest && next[i] !== mask[i]) { nearest = d; start = i; }
    }
  if (start < 0) return [];
  const seen = new Uint8Array(mask.length), idx = [start];
  seen[start] = 1;
  for (let k = 0; k < idx.length; k++) {
    const i = idx[k], x = i % mw;
    for (let dy = -mw; dy <= mw; dy += mw) for (let dx = -1; dx <= 1; dx++) {
      const j = i + dy + dx;
      if (j < 0 || j >= mask.length || x + dx < 0 || x + dx >= mw || seen[j] || next[j] === mask[j]) continue;
      seen[j] = 1; idx.push(j);
    }
  }
  return idx;
}

// Centre of the star's thickest part: an automatic + point that keeps the decoder on this star.
function thickest(b) {
  const f = 4, w = Math.floor(b.mw / f), h = Math.floor(b.mh / f), d = new Float32Array(w * h);
  const get = (x, y) => x < 0 || y < 0 || x >= w || y >= h ? 0 : d[y * w + x];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
    if (b.mask[y * f * b.mw + x * f]) d[y * w + x] = Math.min(get(x - 1, y) + 1, get(x, y - 1) + 1, get(x - 1, y - 1) + 1.4, get(x + 1, y - 1) + 1.4);
  let best = 0, at = -1;
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) {
    const i = y * w + x;
    if (!d[i]) continue;
    d[i] = Math.min(d[i], get(x + 1, y) + 1, get(x, y + 1) + 1, get(x + 1, y + 1) + 1.4, get(x - 1, y + 1) + 1.4);
    if (d[i] > best) { best = d[i]; at = i; }
  }
  return at < 0 ? null : { x: (at % w) * f / b.s, y: Math.floor(at / w) * f / b.s, label: 1 };
}

// ---------------------------------------------------------------- drawing
const drawRegion = FA._creg_draw;
FA._creg_draw = function(mid) { const b = session(); if (!b || b.mid !== mid) drawRegion.call(this, mid); };

FA._brush_redraw = function() {
  const ctx = this.brushctx, b = session(), px = 1 / view.k;
  if (!ctx) return;
  wipe(ctx);
  if (b) {
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = 0.45;
    ctx.drawImage(b.mask_canvas, 0, 0, this.cwidth, this.cheight);
    ctx.globalAlpha = 1;
    for (const p of b.clicks || []) {
      const x = p.x * this.fscale, y = p.y * this.fscale, r = 8 * px;
      ctx.fillStyle = p.label ? '#0a6b3d' : '#b3261e';
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 2 * px;
      ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x - r / 2, y); ctx.lineTo(x + r / 2, y);
      if (p.label) { ctx.moveTo(x, y - r / 2); ctx.lineTo(x, y + r / 2); }
      ctx.stroke();
    }
  }
  if ((tool === 'brush' || tool === 'erase') && this._brush_has_cursor) {
    for (const [color, extra] of [['#fff', 0], ['#000', 1.5]]) {
      ctx.strokeStyle = color; ctx.lineWidth = 1.5 * px;
      ctx.beginPath(); ctx.arc(this.last_cx, this.last_cy, va.brush_radius * this.fscale + extra * px, 0, 2 * Math.PI); ctx.stroke();
    }
  }
};

// ---------------------------------------------------------------- arms
function measure(key, tag, mask, w, h, x0, y0, s) {
  const old = arms.known.get(key);
  if (old && old.tag === tag) return;
  arms.known.set(key, { tag, star: old && old.star, place: old && old.place, next: { x0, y0, s } });
  if (!arms.worker) {
    arms.worker = new Worker('branch-worker.js');
    arms.worker.onmessage = ({ data }) => {
      const known = arms.known.get(data.key), fa = ready();
      if (!known || known.tag !== data.tag) return;
      known.star = data.star; known.place = known.next;
      if (fa && arms.on) { clearTimeout(arms.redraw); arms.redraw = setTimeout(() => fa._creg_draw_all(), 60); }
    };
  }
  const crop = mask();
  arms.worker.postMessage({ key, tag, mask: crop, w, h }, [crop.buffer]);
}
function measureRegion(fa, mid) {
  const xy = fa.d.store.metadata[mid].xy, s = 0.5;
  if (xy[0] !== _VIA_RSHAPE.POLYGON) return;
  let x0 = Infinity, y0 = Infinity, x1 = 0, y1 = 0;
  for (let i = 1; i < xy.length; i += 2) { x0 = Math.min(x0, xy[i]); x1 = Math.max(x1, xy[i]); y0 = Math.min(y0, xy[i + 1]); y1 = Math.max(y1, xy[i + 1]); }
  x0 = Math.floor(x0) - 4; y0 = Math.floor(y0) - 4;
  const w = Math.ceil((x1 + 4 - x0) * s), h = Math.ceil((y1 + 4 - y0) * s);
  const moved = xy.map((v, i) => i === 0 ? v : v - (i % 2 ? x0 : y0));
  measure(mid, xy.join(), () => fa._brush_rasterize_polygon(moved, s, w, h), w, h, x0, y0, s);
}
function measureSession(b) {
  let x0 = b.mw, y0 = b.mh, x1 = -1, y1 = -1;
  for (let i = 0; i < b.mask.length; i++) if (b.mask[i]) { const x = i % b.mw, y = (i - x) / b.mw; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 < 0) return arms.known.delete('session');
  const w = x1 - x0 + 1, h = y1 - y0 + 1;
  measure('session', b.version, () => { const out = new Uint8Array(w * h); for (let y = 0; y < h; y++) out.set(b.mask.subarray((y + y0) * b.mw + x0, (y + y0) * b.mw + x0 + w), y * w); return out; }, w, h, x0 / b.s, y0 / b.s, b.s);
}
function drawArms(fa, key, detailed) {
  const known = arms.known.get(key), ctx = fa.rshapectx, px = 1 / view.k;
  if (!known || !known.star) return;
  const { x0, y0, s } = known.place, at = p => [((p[0] + 0.5) / s + x0) * fa.fscale, ((p[1] + 0.5) / s + y0) * fa.fscale];
  const { center, radius, arms: list } = known.star;
  ctx.lineCap = 'round';
  for (const [color, width] of [['#16181d', 5], ['#4fd1ff', 2.5]]) {
    ctx.strokeStyle = color; ctx.lineWidth = width * px;
    ctx.beginPath(); ctx.arc(...at(center), radius / s * fa.fscale, 0, 2 * Math.PI); ctx.stroke();
    for (const arm of list) { ctx.beginPath(); arm.path.forEach(p => ctx.lineTo(...at(p))); ctx.stroke(); }
  }
  if (!detailed) return;
  ctx.font = `600 ${14 * px}px system-ui, sans-serif`; ctx.lineWidth = 3 * px; ctx.lineJoin = 'round';
  for (const arm of list) {
    const [x, y] = at(arm.tip), text = `${Math.round(arm.length / s)} × ${Math.round(arm.width / s)} px`;
    ctx.strokeStyle = '#16181d'; ctx.strokeText(text, x + 5 * px, y - 5 * px);
    ctx.fillStyle = '#fff'; ctx.fillText(text, x + 5 * px, y - 5 * px);
  }
}
const drawAll = FA._creg_draw_all;
FA._creg_draw_all = function() {
  drawAll.call(this);
  if (!arms.on || this !== ready()) return;
  const b = session();
  for (const mid in this.creg) if (!b || b.mid !== mid) { measureRegion(this, mid); drawArms(this, mid, view.k >= 3); }
  if (b) { measureSession(b); drawArms(this, 'session', true); }
};

const fileReady = FA._file_html_element_ready;
FA._file_html_element_ready = function() {
  fileReady.call(this);
  if (va.view_mode !== _VIA_VIEW_MODE.IMAGE1) return;
  if (view.vid !== this.vid) { arms.known.clear(); view.vid = this.vid; view.k = 1; view.x = view.y = 0; }
  this.basics = Object.assign({}, this.conf);
  place(); settle();
  const name = fid => this.d.store.file[fid].fname.replace(/\.[^.]*$/, '');
  if (served) decoder().postMessage({ type: 'image', name: name(this.fid) });
  refresh();
};

// ---------------------------------------------------------------- zoom and pan (a CSS transform; nothing is reloaded)
const view = { k: 1, x: 0, y: 0, vid: null };
// The drawing canvases always cover just the visible area at screen resolution, so lines stay sharp at any zoom.
function wipe(ctx) {
  ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height); ctx.restore();
}
FA._creg_clear = function() { wipe(this.rshapectx); };
const clearTemporary = FA._tmpreg_clear;
FA._tmpreg_clear = function() { clearTemporary.call(this); wipe(this.temprctx); };
function fitCanvases(fa) {
  const w = fa.c.clientWidth, h = fa.c.clientHeight, dpr = Math.min(2, window.devicePixelRatio || 1), q = view.k * dpr;
  for (const [canvas, ctx] of [[fa.rshape_canvas, fa.rshapectx], [fa.tempr_canvas, fa.temprctx], [fa.brush_canvas, fa.brushctx]]) {
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    Object.assign(canvas.style, { left: -view.x / view.k + 'px', top: -view.y / view.k + 'px', width: w / view.k + 'px', height: h / view.k + 'px' });
    ctx.setTransform(q, 0, 0, q, (fa.left_pad * view.k + view.x) * dpr, view.y * dpr);
  }
}
function place() {
  const fa = ready();
  if (!fa) return;
  const w = fa.c.clientWidth, h = fa.c.clientHeight, keep = (at, len) => Math.min(len / 2, Math.max(len / 2 - len * view.k, at));
  if (view.k <= 1.001) { view.k = 1; view.x = view.y = 0; }
  view.x = keep(view.x, w); view.y = keep(view.y, h);
  fa.c.style.transform = view.k === 1 ? '' : `translate(${view.x}px,${view.y}px) scale(${view.k})`;
  fa.c.style.setProperty('--unzoom', 1 / view.k);
  if (!redrawing) redrawing = requestAnimationFrame(() => { redrawing = 0; settle(); });
}
let redrawing = 0;
function settle() {                                // redraw with constant on-screen line widths and touch tolerances
  const fa = ready();
  if (!fa || !fa.basics) return;
  for (const key of ['REGION_LINE_WIDTH', 'SEL_REGION_LINE_WIDTH', 'CONTROL_POINT_RADIUS', 'FIRST_VERTEX_CLICK_TOL', 'FIRST_VERTEX_BOUNDARY_WIDTH'])
    fa.conf[key] = fa.basics[key] / view.k;
  fa.conf.CONTROL_POINT_CLICK_TOL = (touching ? 14 : 4) / view.k;
  fitCanvases(fa);
  fa._creg_draw_all(); fa._brush_redraw();
}
function zoomAt(k, clientX, clientY) {
  const fa = ready();
  if (!fa) return;
  const r = fa.c.parentElement.getBoundingClientRect(), x = clientX - r.left, y = clientY - r.top;
  k = Math.max(1, Math.min(MAX_ZOOM, k));
  view.x = x - (x - view.x) * k / view.k; view.y = y - (y - view.y) * k / view.k; view.k = k;
  place();
}
const zoomCentre = f => { const r = stage.getBoundingClientRect(); zoomAt(view.k * f, r.left + r.width / 2, r.top + r.height / 2); };
FA._zoom_in = () => zoomCentre(1.5);
FA._zoom_out = () => zoomCentre(1 / 1.5);
FA._zoom_reset = FA._zoom_fit_screen = () => zoomCentre(0);
stage.addEventListener('wheel', e => {
  if (!ready() || e.target.closest('.metadata_container')) return;
  e.preventDefault(); e.stopPropagation();
  zoomAt(view.k * Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : e.ctrlKey ? 0.01 : 0.002)), e.clientX, e.clientY);
}, { capture: true, passive: false });

// ---------------------------------------------------------------- pointer input: mouse, finger and pen
const pointers = new Map();
let action = null, pinch = null, touching = false, penSeen = false;
const inImage = e => ready() && e.target.closest('.view_content_container') && !e.target.closest('.metadata_container, .error_page');

function local(fa, e) {                            // position on VIA's canvases, whatever the zoom
  const r = fa.input.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width * fa.cwidth, (e.clientY - r.top) / r.height * fa.cheight];
}
function toVia(fa, kind, e) {
  const [offsetX, offsetY] = local(fa, e);
  fa['_rinput_mouse' + kind + '_handler']({ offsetX, offsetY, button: 0, shiftKey: e.shiftKey, ctrlKey: e.ctrlKey, metaKey: e.metaKey, stopPropagation() {}, preventDefault() {} });
}
function paint(fa, b, e, starting) {
  const [cx, cy] = local(fa, e);
  fa.last_cx = cx; fa.last_cy = cy; fa._brush_has_cursor = true;
  if (b) {
    fa._brush_paint_segment(b, cx * fa.cscale, cy * fa.cscale, action.erase);
    fa._brush_flush_dirty(b);
  }
  fa._brush_redraw();
}
function abandon(fa) {                             // a second finger landed: this was a pinch, not a stroke or a tap
  const b = session();
  if (action && action.kind === 'paint' && b) {
    for (const i of b.cur_idx) b.mask[i] ^= 1;
    b.cur_idx = []; b.painting = false;
    if (action.began) va._brush = null; else fa._brush_render_mask_to_canvas(b);
    fa._creg_draw_all();
  } else if (action && action.kind === 'via') {
    fa.user_input_pts = []; fa._tmpreg_clear(); fa._state_set(_VIA_RINPUT_STATE.IDLE);
  }
  action = null; refresh();
}

stage.addEventListener('pointerdown', e => {
  if (!inImage(e)) return;
  const fa = ready();
  touching = e.pointerType !== 'mouse';
  if (e.pointerType === 'pen') penSeen = true;
  if (tool || touching) e.preventDefault();
  if (touching) { try { stage.setPointerCapture(e.pointerId); } catch (_) { /* pointer already gone */ } }
  else if (tool) stage.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2) { abandon(fa); pinch = { ...middle(), k: view.k }; return; }
  if (pointers.size > 2 || pinch) return;
  const start = { id: e.pointerId, x: e.clientX, y: e.clientY };
  if (e.button === 1 || (penSeen && e.pointerType === 'touch')) action = { ...start, kind: 'pan', moved: true };  // with a pen, fingers only move the image
  else if (tool === 'plus' || tool === 'minus') action = { ...start, kind: 'point', label: e.button === 2 || tool === 'minus' ? 0 : 1 };
  else if (tool) {
    if (busy) return;
    if (hidden()) hide(false);
    fa._brush_settings();
    let b = session(), began = !b;
    if (!b) b = begin(fa, fresh ? null : starAt(fa, ...local(fa, e)));
    action = { ...start, kind: 'paint', began, erase: e.button === 2 || e.altKey || tool === 'erase' };
    fa._brush_stroke_begin(b, action.erase);
    paint(fa, b, e);
  } else if (touching) { action = { ...start, kind: 'via' }; toVia(fa, 'move', e); toVia(fa, 'down', e); }
}, true);

stage.addEventListener('pointermove', e => {
  const fa = ready();
  if (!fa) return;
  const last = pointers.get(e.pointerId);
  if (!last) { if (tool === 'brush' || tool === 'erase') { if (inImage(e)) paint(fa, null, e); } return; }
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pinch && pointers.size >= 2) {
    const m = middle();
    view.x += m.x - pinch.x; view.y += m.y - pinch.y;
    zoomAt(pinch.k * m.d / pinch.d, m.x, m.y);
    pinch.x = m.x; pinch.y = m.y;
    return;
  }
  if (!action || action.id !== e.pointerId) return;
  if (action.kind === 'paint') { for (const p of e.getCoalescedEvents ? e.getCoalescedEvents() : []) paint(fa, session(), p); paint(fa, session(), e); }
  else if (action.kind === 'via') toVia(fa, 'move', e);
  else {
    if (Math.hypot(e.clientX - action.x, e.clientY - action.y) > (touching ? 10 : 5)) action.moved = true;
    if (action.moved) { view.x += e.clientX - last.x; view.y += e.clientY - last.y; place(); }
  }
}, true);

function lift(e) {
  const fa = ready();
  if (!pointers.delete(e.pointerId)) return;
  if (pinch) { if (!pointers.size) pinch = null; return; }
  const done = action;
  if (!fa || !done || done.id !== e.pointerId) return;
  if (e.type === 'pointercancel') return abandon(fa);
  action = null;
  if (done.kind === 'paint') { const b = session(); if (b) { fa._brush_stroke_end(b); if (arms.on) fa._creg_draw_all(); } }
  else if (done.kind === 'via') toVia(fa, 'up', e);
  else if (done.kind === 'point' && !done.moved) { const [cx, cy] = local(fa, e); click(fa, cx * fa.cscale, cy * fa.cscale, done.label); }
  refresh();
}
stage.addEventListener('pointerup', lift, true);
stage.addEventListener('pointercancel', lift, true);
function middle() {
  const [a, b] = [...pointers.values()];
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)) };
}
// VIA listens to mouse events: keep them away from it while a star tool or a finger is in use
for (const type of ['mousedown', 'mousemove', 'mouseup'])
  stage.addEventListener(type, e => { if (inImage(e) && (tool || touching)) e.stopPropagation(); }, true);
stage.addEventListener('contextmenu', e => { if (inImage(e)) e.preventDefault(); }, true);
document.addEventListener('gesturestart', e => e.preventDefault());   // Safari's own page zoom

window.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey || /^(input|textarea|select)$/i.test(e.target.tagName) && e.target.type !== 'range') return;
  if (e.key === 'h' || e.key === 'H') { hide(!hidden()); e.preventDefault(); }
});

// rotating a tablet or resizing the window re-lays the image out once, not on every event
let resizing = 0, laidOut = '';
via._hook_on_browser_resize = () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => {
    const now = stage.clientWidth + 'x' + stage.clientHeight;
    if (va.vid !== undefined && now !== laidOut) { laidOut = now; va.view_show(va.vid); }
  }, 250);
};

// ---------------------------------------------------------------- saving to annotator/serve.py, one image at a time
let served = false, saving = false;
const changed = new Set();
function show(text, bad) { status.textContent = text; status.classList.toggle('bad', !!bad); }
function touched(_, { vid }) { if (served && vid !== undefined) { changed.add(String(vid)); save(); } }
for (const event of ['metadata_add', 'metadata_update', 'metadata_delete', 'metadata_delete_bulk', 'metadata_update_bulk', 'metadata_add_bulk'])
  via.d.on_event(event, 'star', touched);

async function save() {
  if (saving || !changed.size) return;
  saving = true;
  show('Saving…');
  await new Promise(r => setTimeout(r, 300));      // several changes in a row become one request
  while (changed.size) {
    const vid = changed.values().next().value;
    changed.delete(vid);
    const metadata = Object.fromEntries(Object.entries(via.d.store.metadata).filter(([, m]) => String(m.vid) === vid));
    try {
      const reply = await fetch('save', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vid, metadata }) });
      if (!reply.ok) throw new Error(await reply.text());
    } catch (e) {
      changed.add(vid);
      show('Not saved, retrying', true);
      await new Promise(r => setTimeout(r, 4000));
    }
  }
  saving = false;
  show('Saved');
}
window.addEventListener('beforeunload', e => { if (changed.size || saving || (session() && session().modified)) e.preventDefault(); });

// VIA only opens local files through a file picker; the server has them by name
const pickedFile = via.d.file_get_src;
via.d.file_get_src = function(fid) {
  return pickedFile.call(this, fid) || (served ? encodeURIComponent(this.store.file[fid].src || this.store.file[fid].fname) : '');
};
fetch('project').then(r => r.ok ? r.json() : Promise.reject()).then(project => {
  served = true;
  return via.d.project_load_json(project);
}).then(() => show('Saved')).catch(() => show(served ? 'Project could not be loaded' : 'Opened without server: no point tool', true));

use('plus');
window.star = { view, session, use, get busy() { return busy; }, get tool() { return tool; } };   // for tests
})();
