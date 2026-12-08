// Small matrix / orientation helpers used by the app (pure functions, no DOM, no wasm).

export const IDENTITY = Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

export const mul3 = (A, B) => A.map((_, i) => [0, 1, 2].map((j) => A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]));
export const rotX = (t) => [[1, 0, 0], [0, Math.cos(t), -Math.sin(t)], [0, Math.sin(t), Math.cos(t)]];
export const rotY = (t) => [[Math.cos(t), 0, Math.sin(t)], [0, 1, 0], [-Math.sin(t), 0, Math.cos(t)]];
export const rotZ = (t) => [[Math.cos(t), -Math.sin(t), 0], [Math.sin(t), Math.cos(t), 0], [0, 0, 1]];

export function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return Float32Array.from([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}


/** Direction of gravity ('up') in the solved world, from the gyro of each placed frame (else the average camera up). */
export function gravityUp(placed, kfs) {
  const up = [0, 0, 0];
  let n = 0;
  for (const p of placed) {
    const g = kfs[p.i]?.gyro;
    if (!g) continue;
    const v = [g[1], g[5], g[9]];                       // R_gravity^T · e_y = row 1 of R_gravity
    for (let r = 0; r < 3; r++) up[r] += p.pose[r] * v[0] + p.pose[4 + r] * v[1] + p.pose[8 + r] * v[2];
    n++;
  }
  if (n >= Math.max(2, placed.length / 2)) return up;
  const avg = [0, 0, 0];
  for (const p of placed) for (let k = 0; k < 3; k++) avg[k] += p.pose[4 + k];
  return avg;
}
/**
 * The solved world is the first camera's frame: if the phone looked at the floor then, the whole scene is tilted.
 * Rotate all poses about the origin so that gravity points straight up (y), as the grid and the floor test expect.
 */
export function alignToGravity(placed, kfs, upIn) {
  if (!placed.length) return;
  const u = upIn || gravityUp(placed, kfs), l = Math.hypot(...u);
  if (!(l > 1e-6)) return;
  const up = u.map((v) => v / l);
  const c = up[1];                                  // cos of the angle between up and +y
  if (c > 0.999999) return;
  // axis = up × y, Rodrigues: R = I + [k]x sin + [k]x² (1 - cos)
  let k = [-up[2], 0, up[0]];                        // up × (0,1,0)
  const s = Math.hypot(...k);
  if (s < 1e-9) k = [1, 0, 0]; else k = k.map((v) => v / s);
  const sn = Math.sqrt(Math.max(0, 1 - c * c));
  const K = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]];
  const R = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 : 0) + K[i][j] * sn + K[i][0] * K[0][j] * (1 - c) + K[i][1] * K[1][j] * (1 - c) + K[i][2] * K[2][j] * (1 - c)));
  for (const p of placed) {
    const m = p.pose, out = Float32Array.from(m);
    for (let col = 0; col < 4; col++) {
      const v = col < 3 ? [m[4 * col], m[4 * col + 1], m[4 * col + 2]] : [m[12], m[13], m[14]];
      for (let r = 0; r < 3; r++) out[4 * col + r] = R[r][0] * v[0] + R[r][1] * v[1] + R[r][2] * v[2];
    }
    p.pose = out;
  }
}
