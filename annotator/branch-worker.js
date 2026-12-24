// Measures star arms off the main thread: {key, tag, mask, w, h} -> {key, tag, star}
importScripts('branches.js');
self.onmessage = ({ data: { key, tag, mask, w, h } }) => {
  let star = null;
  try { star = starBranches(mask, w, h); } catch (e) { console.warn('branches', e); }
  postMessage({ key, tag, star });
};
