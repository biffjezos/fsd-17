// Keyframe selection by shared features (the rule SLAM systems use, e.g. ORB-SLAM): a new keyframe is due when fewer than
// OVERLAP of the last keyframe's features are still matched in the candidate. Then the LAST candidate that was still well
// connected becomes the keyframe, so consecutive keyframes always share enough features for the camera solve, however fast or
// slow the camera moves. Blurry or plain frames find few features (< 40 % of the typical count) and are skipped; no separate
// blur test, no fixed time step.

// ORB-SLAM inserts a keyframe as soon as the current frame tracks < 90 % of the reference keyframe's points (dense keyframes,
// culled later). Raw descriptor matches (ratio test + cross-check) are a stricter count than tracked map points, so the same idea
// is expressed as: start dense (0.8) and let `pickKeyframes` relax the threshold until at most maxN keyframes remain.
// (Measured on the lobby clip: with 0.5 the pyramid extractor picked only 54 keyframes and 14 were placed.)
export const OVERLAP = 0.8;
/** Live capture cannot look ahead and every keyframe costs seconds of depth + segmentation on a phone: it keeps the sparser rule. */
export const LIVE_OVERLAP = 0.5;

/**
 * ids: Scanner ids of the candidates in time order. Returns indices into ids (at most maxN: the overlap requirement is
 * relaxed until few enough keyframes remain).
 */
export function pickKeyframes(sc, ids, maxN, overlap = OVERLAP) {
  const counts = ids.map((i) => sc.count(i));
  const med = [...counts].sort((a, b) => a - b)[counts.length >> 1] || 0;
  const usable = ids.map((_, k) => k).filter((k) => counts[k] >= 0.4 * med && counts[k] >= 30);
  const run = (R) => {
    if (!usable.length) return [];
    let key = usable[0], prev = key;
    const keys = [key];
    for (let u = 1; u < usable.length; u++) {
      const c = usable[u];
      const m = sc.matches(ids[key], ids[c]) / counts[key];
      if (m < R) {
        const pick = prev !== key ? prev : c;       // the last well-connected candidate, or (a jump) the candidate itself
        keys.push(pick); key = pick;
        if (pick === prev) u--;                     // judge c again against the new keyframe
        prev = pick;
      } else prev = c;
    }
    return keys;
  };
  let R = overlap, keys = run(R);
  while (keys.length > maxN && R > 0.15) { R -= 0.05; keys = run(R); }
  if (keys.length > maxN) keys = keys.filter((_, i) => Math.floor(i * maxN / keys.length) !== Math.floor((i - 1) * maxN / keys.length) || i === 0);
  return keys;
}
