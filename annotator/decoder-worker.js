// Runs SAM 3's small click decoder on stored image features, off the main thread.
// in:  {type:'image', name}                      -> nothing; loads the image ahead of the first click
//      {type:'decode', id, name, points, labels, previous|null, first}
//                                                -> {id, logits: Float32Array(288*288)} or {type:'error', id, message}
importScripts('encoded/ort/ort.wasm.min.js');
ort.env.wasm.wasmPaths = new URL('encoded/ort/', self.location.href).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const LEVELS = [[32, 288], [64, 144], [256, 72]], N = 288 * 288;
const STABLE = { delta: 0.05, least: 0.98 };     // SAM 3's own rule for trusting its single-mask answer
let session = null;
function decoder() {                             // tried again after a failed download
  session = session || ort.InferenceSession.create('encoded/decoder.onnx').catch(e => { session = null; throw e; });
  return session;
}
const images = new Map();                        // name -> Promise of the feature tensors; the last three are kept

function features(name) {
  if (!images.has(name)) {
    const loading = load(name);
    loading.catch(() => images.delete(name));
    images.set(name, loading);
    if (images.size > 3) images.delete(images.keys().next().value);
  }
  return images.get(name);
}

async function load(name) {
  const reply = await fetch('encoded/' + encodeURIComponent(name) + '.bin');
  if (!reply.ok) throw new Error('This image has not been encoded yet (run annotator/encode.py).');
  const data = await reply.arrayBuffer();
  const scales = new Float32Array(data, 0, 352), out = [];
  let at = 352 * 4, channel = 0;
  for (const [channels, side] of LEVELS) {
    const n = side * side, from = new Int8Array(data, at, channels * n), to = new Float32Array(channels * n);
    for (let c = 0; c < channels; c++, channel++)
      for (let i = c * n; i < (c + 1) * n; i++) to[i] = from[i] * scales[channel];
    out.push(new ort.Tensor('float32', to, [1, channels, side, side]));
    at += channels * n;
  }
  return out;
}

function choose(masks, scores, first) {
  let best = 1;
  for (let i = 2; i < 4; i++) if (scores[i] > scores[best]) best = i;
  if (!first) {
    let inner = 0, outer = 0;
    for (let i = 0; i < N; i++) { inner += masks[i] > STABLE.delta; outer += masks[i] > -STABLE.delta; }
    if (!outer || inner / outer >= STABLE.least) best = 0;
  }
  return masks.slice(best * N, (best + 1) * N);
}

self.onmessage = async ({ data: m }) => {
  try {
    const f = await features(m.name);
    if (m.type === 'image') return await decoder();
    const out = await (await decoder()).run({
      f0: f[0], f1: f[1], f2: f[2],
      points: new ort.Tensor('float32', Float32Array.from(m.points), [1, 1, m.labels.length, 2]),
      labels: new ort.Tensor('int64', BigInt64Array.from(m.labels, BigInt), [1, 1, m.labels.length]),
      previous: new ort.Tensor('float32', m.previous || new Float32Array(N), [1, 1, 288, 288]),
      has_previous: new ort.Tensor('float32', [m.previous ? 1 : 0], [1]),
    });
    const logits = choose(out.masks.data, out.scores.data, m.first);
    postMessage({ id: m.id, logits }, [logits.buffer]);
  } catch (e) {
    postMessage({ type: 'error', id: m.id, message: String(e.message || e) });
  }
};
