/* starMeter additions to the VIA annotator:
 *   - point tool: + and - clicks reshape a star with SAM 3 (left / right mouse button, or tap)
 *   - touch and pen input, pinch / wheel zoom
 *   - a short toolbar that shows only what applies now; VIA's own icons are behind 'All tools'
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
const fileName = fa => fa.d.store.file[fa.fid].fname;
const session = () => { const fa = ready(), b = va._brush; return fa && b && b.vid === fa.vid ? b : null; };

// ---------------------------------------------------------------- toolbar
let tool = 'plus', fresh = false, busy = false;      // fresh: the next point or stroke starts a new star
const arms = { on: false, workers: [], known: new Map(), scales: {} };   // known: region id -> { tag, star, place }
const buttons = {}, page = document.getElementById('via_container');
const make = (parent, tag, props) => parent.appendChild(Object.assign(document.createElement(tag), props));
const top = page.insertBefore(Object.assign(document.createElement('div'), { id: 'star_top' }), page.firstChild);
const bar = make(page, 'div', { id: 'star_bar' });
function button(parent, name, text, title, run) {
  const el = buttons[name] = make(parent, 'button', { type: 'button', className: name, textContent: text, title });
  el.onclick = () => { run(); el.blur(); refresh(); };
}
button(top, 'prev', '‹', 'Previous image', () => via.vm._on_prev_view());
const picker = make(top, 'select', { title: 'Choose an image', onchange: () => { va.view_show(picker.value); picker.blur(); } });
button(top, 'next', '›', 'Next image', () => via.vm._on_next_view());
button(top, 'masks', 'Hide masks', 'Hide or show all masks (H)', () => hide(!hidden()));
button(top, 'branches', 'Lengths', 'Show or hide branch lengths', () => { arms.on = !arms.on; ready() && ready()._creg_draw_all(); });
button(top, 'all', 'All tools', "Show or hide VIA's own tools", () => { document.body.classList.toggle('advanced'); use('plus'); via._hook_on_browser_resize(); });

const line = make(bar, 'div', { className: 'line' });
const hint = make(line, 'span', { className: 'hint' });
hint.setAttribute('role', 'status');
const size = make(line, 'label', { innerHTML: 'Size <input type="range" min="3" max="150" value="25" aria-label="Brush size">' });
size.firstElementChild.oninput = e => { va.brush_radius = +e.target.value; };
const status = make(line, 'span', { id: 'star_status' });
const idle = make(bar, 'div', { className: 'row' }), edit = make(bar, 'div', { className: 'row' });
button(idle, 'new', 'New star', 'Start a new star, even on top of another one', () => { fresh = true; use('plus'); });
const tools = make(edit, 'div', { className: 'tools' }), actions = make(edit, 'div', { className: 'actions' });
button(tools, 'plus', '+ Add', 'Tap a missing part (left mouse button)', () => use('plus'));
button(tools, 'minus', '− Remove', 'Tap a wrong part (right mouse button)', () => use('minus'));
button(tools, 'brush', 'Paint', 'Paint by hand (right mouse button erases)', () => use('brush'));
button(tools, 'erase', 'Erase', 'Erase by hand', () => use('erase'));
button(actions, 'undo', 'Undo', 'Undo (Ctrl+Z)', () => ready() && ready()._brush_undo());
button(actions, 'redo', 'Redo', 'Redo (Ctrl+Shift+Z)', () => ready() && ready()._brush_redo());
button(actions, 'cancel', 'Cancel', 'Drop the changes to this star (Esc)', () => leave('_brush_discard'));
button(actions, 'delete', 'Delete', 'Delete this star', remove);
button(actions, 'done', 'Done', 'Keep this star (Enter)', () => leave('_brush_finish'));

let notice = '', noticeEnds = 0;
function say(text) {                               // a short message in place of the hint
  notice = text; clearTimeout(noticeEnds);
  noticeEnds = setTimeout(() => { notice = ''; refresh(); }, 4000);
  refresh();
}
function advice(b) {
  if (notice) return notice;
  if (busy) return 'Working…';
  if (!tool) return 'Using a VIA tool. Close All tools to go back to the stars.';
  if (b && b.split) return 'Only the biggest piece will be kept. Paint to join the pieces.';
  const empty = b && b.mid === null && !b.undo.length;
  if (fresh || empty) return tool === 'brush' ? 'Paint the new star.' : 'Tap the middle of the new star.';
  if (!b && tool === 'plus') return 'Tap a star to fix it, or tap a star that has no outline yet.';
  return {
    plus: 'Tap a part that is missing.',
    minus: 'Tap a part that does not belong.',
    brush: 'Paint over what is missing.',
    erase: 'Rub out what does not belong.',
  }[tool];
}
function listImages() {
  const { view, file, project } = via.d.store, n = project.vid_list.length;
  picker.replaceChildren(...project.vid_list.map((vid, i) => new Option(`${file[view[vid].fid_list[0]].fname}  (${i + 1} of ${n})`, vid)));
}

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
  const b = session(), editing = !!b || fresh || !!tool && tool !== 'plus';
  for (const name of ['plus', 'minus', 'brush', 'erase']) buttons[name].classList.toggle('on', tool === name);
  buttons.masks.classList.toggle('on', hidden());
  buttons.masks.textContent = hidden() ? 'Show masks' : 'Hide masks';
  buttons.branches.classList.toggle('on', arms.on);
  buttons.all.classList.toggle('on', document.body.classList.contains('advanced'));
  idle.hidden = editing; edit.hidden = !editing;
  size.hidden = tool !== 'brush' && tool !== 'erase';
  size.firstElementChild.value = va.brush_radius || 25;
  hint.textContent = advice(b);
  picker.value = va.vid;
  for (const name of ['prev', 'next', 'done']) buttons[name].disabled = busy;
  picker.disabled = busy;
  buttons.minus.disabled = buttons.erase.disabled = fresh;
  buttons.delete.disabled = !b || busy;
  buttons.undo.disabled = !b || !b.undo.length || busy;
  buttons.redo.disabled = !b || !b.redo.length || busy;
  const fa = ready();
  if (fa) fa._brush_redraw();
}

function leave(how) {                              // close the open star: _brush_finish keeps it, _brush_discard drops the changes
  if (busy) return;
  const fa = ready();
  if (fa && session()) fa[how]();
  fresh = false;
  use('plus');
}
function remove() {
  const fa = ready(), b = session();
  if (!b || busy) return;
  if (b.mid !== null) { va._brush = null; fa.d.metadata_delete_bulk(b.vid, [b.mid], true); }
  leave('_brush_discard');
  say('Star deleted.');
}

// VIA's own shape buttons switch the star tools off; its brush icon is the same tool as ours
via.cp.on_event('region_shape', 'star', (_, { shape }) => use(shape === 'BRUSH' ? 'brush' : null));

// ---------------------------------------------------------------- mask session shared by points and brush
function begin(fa, mid) {
  const b = fa._brush_begin_session(mid);
  Object.assign(b, { clicks: [], logits: null, scratch: b.mid === null, split: false, version: Math.random(), name: fileName(fa) });
  fresh = false;
  fa._creg_draw_all();
  return b;
}

// smallest star under the point, so a small star on top of a big one can be picked
function starAt(fa, cx, cy) {
  const area = xy => {
    let sum = 0;
    for (let i = 1, j = xy.length - 2; i < xy.length; j = i, i += 2) sum += xy[j] * xy[i + 1] - xy[i] * xy[j + 1];
    return Math.abs(sum);
  };
  return fa._is_point_inside_existing_regions(cx, cy)
    .filter(mid => fa.creg[mid][0] === _VIA_RSHAPE.POLYGON)
    .sort((a, b) => area(fa.creg[a]) - area(fa.creg[b]))[0] ?? null;
}

// record a change as the list of flipped pixels: flipping them again undoes it, and once more redoes it
function record(b, idx, before) {
  if (idx.length) b.modified = true;
  b.undo.push({ idx, state: before });
  if (b.undo.length > 40) b.undo.shift();
  b.redo = [];
}
const state = b => ({ clicks: b.clicks, logits: b.logits, scratch: b.scratch, modified: b.modified });
function maskChanged(fa, b) {
  b.version = Math.random();                      // makes the lengths be measured again
  const total = b.mask.reduce((sum, v) => sum + v, 0), biggest = _via_brush_largest_component(b.mask, b.mw, b.mh);
  b.split = total > 0 && total - biggest.size > 0.02 * total;
  fa._brush_render_mask_to_canvas(b);
  if (arms.on) fa._creg_draw_all();
}
function step(fa, from, to) {
  const b = session();
  if (busy || !b || !b[from].length) return;
  const { idx, state: other } = b[from].pop();
  for (const i of idx) b.mask[i] ^= 1;
  b[to].push({ idx, state: state(b) });
  Object.assign(b, other);
  maskChanged(fa, b);
  refresh();
}
FA._brush_undo = function() { step(this, 'undo', 'redo'); };
FA._brush_redo = function() { step(this, 'redo', 'undo'); };
FA._brush_stroke_end = function(b) {
  b.painting = false;
  b.last_ix = undefined;
  if (!b.cur_idx.length) return;
  record(b, b.cur_idx, b.before);
  b.logits = null;                                // the decoder must now start from the painted mask
  b.scratch = false;
  maskChanged(this, b);
};
for (const name of ['_brush_finish', '_brush_discard']) {
  const original = FA[name];
  FA[name] = function() {
    if (busy) return;
    original.call(this);
    fresh = false;
    this._creg_draw_all();
    if (tool) use('plus');
    refresh();
  };
}
const brushKey = FA._brush_keydown;
FA._brush_keydown = function(e) {
  const used = brushKey.call(this, e);
  if (tool === 'brush' || tool === 'erase') tool = va.brush_erase ? 'erase' : 'brush';   // E switches between them
  else va.brush_erase = false;
  refresh();
  return used;
};

// VIA's outline runs through the centres of the border pixels, which loses a pixel on the right and at
// the bottom each time a star is reopened. This one joins the middles of the outer pixel edges, clockwise.
_via_brush_trace = function(mask, w, h, start) {
  const on = (x, y) => x >= 0 && y >= 0 && x < w && y < h && mask[y * w + x];
  const x0 = start % w, y0 = Math.floor(start / w), outline = [];
  let x = x0, y = y0, dx = 1, dy = 0;
  do {
    outline.push([x + dx / 2, y + dy / 2]);
    x += dx; y += dy;
    // the pixels ahead, on the left and right of the direction of travel
    const left = on(x + (dx + dy - 1) / 2, y + (dy - dx - 1) / 2), right = on(x + (dx - dy - 1) / 2, y + (dy + dx - 1) / 2);
    if (!right) [dx, dy] = [-dy, dx];
    else if (left) [dx, dy] = [dy, -dx];
  } while (x !== x0 || y !== y0);
  return outline;
};

// ---------------------------------------------------------------- SAM 3 clicks
let worker = null, waiting = null;
function decoder() {
  if (worker) return worker;
  worker = new Worker('decoder-worker.js');
  worker.onmessage = ({ data }) => {
    if (waiting && data.id === waiting.id) { waiting.done(data); waiting = null; }
  };
  worker.onerror = e => {
    if (waiting) waiting.done({ type: 'error', message: e.message || 'The click tool could not start.' });
    waiting = worker = null;
  };
  return worker;
}
const run = message => new Promise(done => { waiting = { id: message.id, done }; decoder().postMessage(message); });

const outside = (fa, ix, iy) => ix < 0 || iy < 0 || ix >= fa.original_width || iy >= fa.original_height;
async function click(fa, ix, iy, label) {
  if (busy || outside(fa, ix, iy)) return;
  if (hidden()) hide(false);
  let b = session();
  if (!b) {
    const mid = fresh ? null : starAt(fa, ix * fa.fscale, iy * fa.fscale);
    if (mid !== null) { begin(fa, mid); refresh(); return; }
    if (!label) { say('Tap a star first.'); return; }
    b = begin(fa, null);
  }
  busy = true;
  const before = state(b), clicks = b.clicks.concat({ x: ix, y: iy, label });
  b.clicks = clicks;
  refresh();
  const anchor = b.scratch ? null : thickest(b), all = anchor ? [anchor, ...clicks] : clicks;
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
  const next = toMask(answer.logits, b);
  const idx = b.scratch ? difference(b, next) : changeUnder(b, next, ix * b.s, iy * b.s, label);
  record(b, idx, before);
  b.logits = b.scratch ? answer.logits.map(v => Math.max(-32, Math.min(32, v))) : null;
  for (const i of idx) b.mask[i] ^= 1;
  if (!idx.length) say('No change there. Try another spot, or paint it.');
  const now = ready();
  if (now) maskChanged(now, b);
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

// decoder output -> session mask (bilinear, thresholded at 0); only the part around the positive cells is computed
function toMask(low, b) {
  const out = new Uint8Array(b.mw * b.mh), at = new Int32Array(b.mw), next = new Int32Array(b.mw), part = new Float32Array(b.mw);
  for (let x = 0; x < b.mw; x++) {
    const u = Math.max(0, Math.min(LOW - 1, (x + 0.5) * LOW / b.mw - 0.5));
    at[x] = Math.floor(u); next[x] = Math.min(LOW - 1, at[x] + 1); part[x] = u - at[x];
  }
  let u0 = LOW, u1 = -1, v0 = LOW, v1 = -1;
  for (let i = 0; i < low.length; i++) if (low[i] > 0) {
    const u = i % LOW, v = (i - u) / LOW;
    u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
  }
  const from = (cell, side) => Math.max(0, Math.floor((cell - 1) * side / LOW)), to = (cell, side) => Math.min(side, Math.ceil((cell + 2) * side / LOW));
  for (let y = from(v0, b.mh); y < to(v1, b.mh); y++) {
    const v = Math.max(0, Math.min(LOW - 1, (y + 0.5) * LOW / b.mh - 0.5));
    const r0 = Math.floor(v) * LOW, r1 = Math.min(LOW - 1, Math.floor(v) + 1) * LOW, q = v - Math.floor(v);
    for (let x = from(u0, b.mw), i = y * b.mw + x; x < to(u1, b.mw); x++, i++) {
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

// When correcting a star, accept only the area under the click that is added by + or removed by -.
function changeUnder(b, next, mx, my, label) {
  const { mw, mh, mask } = b, reach = 20 * b.s;   // 20 image pixels
  const wanted = i => next[i] === label && mask[i] !== label;
  let start = -1, nearest = reach * reach;
  for (let y = Math.max(0, Math.floor(my - reach)); y <= Math.min(mh - 1, my + reach); y++)
    for (let x = Math.max(0, Math.floor(mx - reach)); x <= Math.min(mw - 1, mx + reach); x++) {
      const i = y * mw + x, d = (x - mx) ** 2 + (y - my) ** 2;
      if (d <= nearest && wanted(i)) { nearest = d; start = i; }
    }
  if (start < 0) return [];
  const seen = new Uint8Array(mask.length), idx = [start];
  seen[start] = 1;
  for (let k = 0; k < idx.length; k++) {
    const i = idx[k], x = i % mw;
    for (let dy = -mw; dy <= mw; dy += mw) for (let dx = -1; dx <= 1; dx++) {
      const j = i + dy + dx;
      if (j < 0 || j >= mask.length || x + dx < 0 || x + dx >= mw || seen[j] || !wanted(j)) continue;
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
_VIA_BRUSH_FILL.splice(0, 3, 20, 90, 200);
FA._creg_draw = function(mid) {
  const b = session(), xy = this.creg[mid], ctx = this.rshapectx;
  if (b && b.mid === mid) return;
  if (!tool || xy[0] !== _VIA_RSHAPE.POLYGON) return drawRegion.call(this, mid);
  ctx.save();                                      // a plain outline, faint while another star is open
  ctx.globalAlpha = b ? 0.4 : 1;
  ctx.strokeStyle = '#ffe600'; ctx.lineWidth = 2 / view.k; ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 1; i < xy.length; i += 2) ctx.lineTo(xy[i], xy[i + 1]);
  ctx.closePath(); ctx.stroke(); ctx.restore();
};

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
      ctx.fillStyle = p.label ? '#145ac8' : '#c8500f';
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
function measure(fa, key, tag, mask, w, h, x0, y0, s) {      // (x0, y0): image position of the mask's corner
  const old = arms.known.get(key);
  if (old && old.tag === tag) return;
  arms.known.set(key, { tag, star: old && old.star, place: old && old.place, next: { x0, y0, s } });
  const crop = mask(), image = [-x0 * s, -y0 * s, (fa.original_width - x0) * s, (fa.original_height - y0) * s];
  armWorker(key).postMessage({ key, tag, mask: crop, w, h, image }, [crop.buffer]);
}
// The open star has its own worker, so it never waits for the others.
const HELPERS = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
let turn = 0;
function armWorker(key) {
  const i = key === 'session' ? 0 : 1 + turn++ % HELPERS;
  if (arms.workers[i]) return arms.workers[i];
  const helper = arms.workers[i] = new Worker('branch-worker.js');
  helper.onmessage = ({ data }) => {
    const known = arms.known.get(data.key), fa = ready();
    if (!known || known.tag !== data.tag) return;
    known.star = data.star; known.place = known.next;
    if (fa && arms.on) { clearTimeout(arms.redraw); arms.redraw = setTimeout(() => fa._creg_draw_all(), 60); }
  };
  return helper;
}
function forgetArms() {
  arms.workers.forEach(helper => helper.terminate());
  arms.workers = [];
  arms.known.clear();
}
function measureRegion(fa, mid) {
  const xy = fa.d.store.metadata[mid].xy;
  if (xy[0] !== _VIA_RSHAPE.POLYGON) return;
  const s = Math.min(1, _VIA_BRUSH_MASK_CAP / Math.max(fa.original_width, fa.original_height));   // as for an open star
  const xs = xy.filter((_, i) => i % 2), ys = xy.filter((_, i) => i && i % 2 === 0);
  const x0 = Math.floor(Math.min(...xs)) - 4, y0 = Math.floor(Math.min(...ys)) - 4;
  const w = Math.ceil((Math.max(...xs) + 4 - x0) * s), h = Math.ceil((Math.max(...ys) + 4 - y0) * s);
  const crop = () => fa._brush_rasterize_polygon(fa._metadata_move_xy(xy, -x0, -y0), s, w, h);
  measure(fa, mid, xy.join(), crop, w, h, x0, y0, s);
}
function measureSession(fa, b) {
  measure(fa, 'session', b.version, () => b.mask.slice(), b.mw, b.mh, 0, 0, b.s);
}
function drawArms(fa, key, detailed) {
  const known = arms.known.get(key), ctx = fa.rshapectx, px = 1 / view.k;
  if (!known || !known.star) return;
  const { x0, y0, s } = known.place, at = p => [((p[0] + 0.5) / s + x0) * fa.fscale, ((p[1] + 0.5) / s + y0) * fa.fscale];
  const { center, radius, arms: list } = known.star, nm = arms.scales[fileName(fa)];
  ctx.lineCap = 'round';
  for (const [color, width, doubtful = color] of [['#16181d', 5], ['#4fd1ff', 2.5, '#ff9a3c']]) {
    ctx.strokeStyle = color; ctx.lineWidth = width * px;
    ctx.beginPath(); ctx.arc(...at(center), radius / s * fa.fscale, 0, 2 * Math.PI); ctx.stroke();
    for (const arm of list) {
      ctx.strokeStyle = arm.flag ? doubtful : color;
      ctx.beginPath(); ctx.moveTo(...at(arm.base)); ctx.lineTo(...at(arm.tip)); ctx.stroke();
    }
  }
  if (!detailed) return;
  ctx.font = `600 ${14 * px}px system-ui, sans-serif`; ctx.lineWidth = 3 * px; ctx.lineJoin = 'round';
  for (const arm of list) {
    const [x, y] = at(arm.tip), length = arm.length / s;
    const text = (nm ? `${(length * nm).toFixed(1)} nm` : `${Math.round(length)} px`) + (arm.flag ? ' ?' : '');
    ctx.strokeStyle = '#16181d'; ctx.strokeText(text, x + 5 * px, y - 5 * px);
    ctx.fillStyle = '#fff'; ctx.fillText(text, x + 5 * px, y - 5 * px);
  }
}
va.on_event('view_show', 'star', () => refresh());
const drawAll = FA._creg_draw_all;
FA._creg_draw_all = function() {
  drawAll.call(this);
  if (!arms.on || this !== ready()) return;
  const b = session();
  for (const mid in this.creg) if (!b || b.mid !== mid) { measureRegion(this, mid); drawArms(this, mid, view.k >= 3); }
  if (b) { measureSession(this, b); drawArms(this, 'session', true); }
};

const fileReady = FA._file_html_element_ready;
FA._file_html_element_ready = function() {
  fileReady.call(this);
  if (va.view_mode !== _VIA_VIEW_MODE.IMAGE1) return;
  if (view.vid !== this.vid) { forgetArms(); view.vid = this.vid; view.k = 1; view.x = view.y = 0; }
  this.basics = Object.assign({}, this.conf);
  place(); settle();
  if (served) decoder().postMessage({ type: 'image', name: fileName(this) });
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
    const width = Math.round(w * dpr), height = Math.round(h * dpr);
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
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
  const { shiftKey, ctrlKey, metaKey } = e;
  fa['_rinput_mouse' + kind + '_handler']({
    offsetX, offsetY, button: 0, shiftKey, ctrlKey, metaKey, stopPropagation() {}, preventDefault() {},
  });
}
function brushCursor(fa, e) {
  [fa.last_cx, fa.last_cy] = local(fa, e);
  fa._brush_has_cursor = true;
  fa._brush_redraw();
}
function paint(fa, b, e) {                         // a fast pen reports several positions per event
  const steps = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  for (const p of [...steps, e]) {
    const [cx, cy] = local(fa, p);
    fa._brush_paint_segment(b, cx * fa.cscale, cy * fa.cscale, action.erase);
  }
  fa._brush_flush_dirty(b);
  brushCursor(fa, e);
}
function abandon(fa) {                             // a second finger landed: this was a pinch, not a stroke or a tap
  const b = session();
  if (action && action.kind === 'paint' && b) {
    for (const i of b.cur_idx) b.mask[i] ^= 1;
    b.cur_idx = []; b.painting = false;
    Object.assign(b, b.before);
    if (action.began) va._brush = null; else fa._brush_render_mask_to_canvas(b);
    fa._creg_draw_all();
  } else if (action && action.kind === 'via') {
    fa.user_input_pts = action.points; fa._tmpreg_clear(); fa._state_set(action.state);   // keeps a half-drawn polygon
  }
  action = null; refresh();
}

stage.addEventListener('pointerdown', e => {
  if (!inImage(e)) return;
  const fa = ready();
  touching = e.pointerType !== 'mouse';
  if (e.pointerType === 'pen') {                   // the pen wins from a resting hand
    penSeen = true;
    if (pointers.size) { abandon(fa); pointers.clear(); pinch = null; }
  } else if (action && action.pen) return;
  if (tool || touching) e.preventDefault();
  if (touching) { try { stage.setPointerCapture(e.pointerId); } catch (_) { /* pointer already gone */ } }
  else if (tool) stage.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2) { abandon(fa); pinch = { ...middle(), k: view.k }; return; }
  if (pointers.size > 2 || pinch) return;
  const start = { id: e.pointerId, x: e.clientX, y: e.clientY, pen: e.pointerType === 'pen' };
  if (e.button === 1 || (penSeen && e.pointerType === 'touch')) action = { ...start, kind: 'pan', moved: true };  // with a pen, fingers only move the image
  else if (tool === 'plus' || tool === 'minus') action = { ...start, kind: 'point', label: e.button === 2 || tool === 'minus' ? 0 : 1 };
  else if (tool) {
    if (busy) return;
    if (hidden()) hide(false);
    fa._brush_settings();
    const [cx, cy] = local(fa, e), began = !session();
    if (began && outside(fa, cx * fa.cscale, cy * fa.cscale)) return;
    const b = session() || begin(fa, fresh ? null : starAt(fa, cx, cy));
    b.before = state(b);
    action = { ...start, kind: 'paint', began, erase: e.button === 2 || e.altKey || tool === 'erase' };
    fa._brush_stroke_begin(b, action.erase);
    paint(fa, b, e);
  } else if (touching) {
    action = { ...start, kind: 'via', points: fa.user_input_pts.slice(), state: fa.state_id };
    toVia(fa, 'move', e); toVia(fa, 'down', e);
  }
}, true);

stage.addEventListener('pointermove', e => {
  const fa = ready();
  if (!fa) return;
  const last = pointers.get(e.pointerId);
  if (!last) {
    if ((tool === 'brush' || tool === 'erase') && e.pointerType !== 'touch' && inImage(e)) brushCursor(fa, e);
    return;
  }
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pinch && pointers.size >= 2) {
    const m = middle();
    view.x += m.x - pinch.x; view.y += m.y - pinch.y;
    zoomAt(pinch.k * m.d / pinch.d, m.x, m.y);
    pinch.x = m.x; pinch.y = m.y;
    return;
  }
  if (!action || action.id !== e.pointerId) return;
  if (action.kind === 'paint') { if (session()) paint(fa, session(), e); }   // Esc closes the star in mid-stroke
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
  if (done.kind === 'paint') { if (session()) fa._brush_stroke_end(session()); }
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
// served: images and features come from serve.py; keeps: changes go into its project file
let served = false, keeps = false, saving = false;
const changed = new Set(), onDisk = {};            // onDisk: image id -> { region id: JSON } as last loaded or saved
function regions(vid) {
  const ids = via.d.cache.mid_list[vid] || [];
  return Object.fromEntries(ids.map(mid => [mid, JSON.stringify(via.d.store.metadata[mid])]));
}
function show(text, bad) { status.textContent = text; status.classList.toggle('bad', !!bad); }
function touched(_, { vid }) { if (keeps) { changed.add(String(vid)); save(); } }
for (const event of ['metadata_add', 'metadata_update', 'metadata_delete', 'metadata_delete_bulk', 'metadata_update_bulk'])
  via.d.on_event(event, 'star', touched);

async function save() {
  if (saving || !changed.size) return;
  saving = true;
  show('Saving…');
  await new Promise(r => setTimeout(r, 300));      // several changes in a row become one request
  while (changed.size) {
    const vid = changed.values().next().value;
    changed.delete(vid);
    // send only what changed here, so stars added on another device stay
    const now = regions(vid), old = onDisk[vid] || {};
    const metadata = Object.fromEntries(Object.keys(now).filter(mid => now[mid] !== old[mid]).map(mid => [mid, JSON.parse(now[mid])]));
    const body = JSON.stringify({ vid, metadata, deleted: Object.keys(old).filter(mid => !(mid in now)) });
    try {
      const reply = await fetch('save', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body });
      if (!reply.ok) throw new Error(await reply.text());
      onDisk[vid] = now;
    } catch (e) {
      if (!keeps) break;
      changed.add(vid);
      show('Not saved, retrying', true);
      await new Promise(r => setTimeout(r, 4000));
    }
  }
  saving = false;
  if (keeps) show('Saved');
}
function projectReady() {
  keeps = true;
  for (const vid of via.d.store.project.vid_list) onDisk[vid] = regions(vid);
  listImages(); refresh(); show('Saved');
  via.d.on_event('project_loaded', 'star', () => {
    keeps = false; changed.clear();
    listImages(); show('Another project is open: not saved to the server', true);
  });
  for (const event of ['attribute_add', 'attribute_update', 'attribute_del', 'view_add', 'view_bulk_add', 'view_del'])
    via.d.on_event(event, 'star', () => say('The server saves stars only, not changes to attributes or the image list.'));
}
window.addEventListener('beforeunload', e => { if (changed.size || saving || (session() && session().modified)) e.preventDefault(); });

// VIA only opens local files through a file picker; the server has them by name
const pickedFile = via.d.file_get_src;
via.d.file_get_src = function(fid) {
  return pickedFile.call(this, fid) || (served ? encodeURIComponent(this.store.file[fid].src || this.store.file[fid].fname) : '');
};
fetch('encoded/scales.json').then(r => r.json()).then(scales => { arms.scales = scales; }).catch(() => {});   // without it lengths are in pixels
fetch('project').then(r => r.ok ? r.json() : Promise.reject()).then(project => {
  served = true;
  return via.d.project_load_json(project);
}).then(projectReady).catch(() => show(served ? 'Project could not be loaded' : 'Opened without server: no point tool', true));

use('plus');
window.star = { view, session, use, get busy() { return busy; }, get hint() { return hint.textContent; }, get tool() { return tool; } };   // for tests
})();
