// Run: node --test web/
import test from 'node:test';
import assert from 'node:assert/strict';
import { IDENTITY, mul3, rotX, rotY, perspective, gravityUp, alignToGravity } from './geometry.js';

const near = (a, b, eps = 1e-5) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

test('mul3 of rotations composes angles', () => {
  const r = mul3(rotX(0.3), rotX(0.4)), e = rotX(0.7);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) near(r[i][j], e[i][j]);
  const id = mul3(rotY(1.1), rotY(-1.1));
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) near(id[i][j], i === j ? 1 : 0);
});

test('perspective maps the near and far planes to -1 and 1', () => {
  const p = perspective(1, 1.5, 0.1, 100);
  const z = (d) => { const c = p[10] * -d + p[14], w = p[11] * -d; return c / w; };
  near(z(0.1), -1); near(z(100), 1);
});

test('gravityUp falls back to the average camera up when there is no gyro', () => {
  const placed = [{ i: 0, pose: IDENTITY }, { i: 1, pose: IDENTITY }];
  assert.deepEqual(gravityUp(placed, [{}, {}]), [0, 2, 0]);
});

test('alignToGravity rotates a tilted world so that up becomes +y and keeps rigid distances', () => {
  // world where "up" is +z (the first camera looked at the floor): two cameras 1 m apart along x
  const poseAt = (x) => Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1]);
  const placed = [{ i: 0, pose: poseAt(0) }, { i: 1, pose: poseAt(1) }];
  alignToGravity(placed, [{}, {}], [0, 0, 1]);
  // the old +z axis must now point along +y
  const m = placed[0].pose;
  near(m[8], 0); near(m[9], 1); near(m[10], 0);
  const d = Math.hypot(placed[1].pose[12] - m[12], placed[1].pose[13] - m[13], placed[1].pose[14] - m[14]);
  near(d, 1);
});

test('alignToGravity does nothing when up is already +y', () => {
  const placed = [{ i: 0, pose: Float32Array.from(IDENTITY) }];
  alignToGravity(placed, [{}], [0, 3, 0]);
  assert.deepEqual(Array.from(placed[0].pose), Array.from(IDENTITY));
});

test('the app never reads the URL (rule: no URL parameters)', async () => {
  const fs = await import('node:fs');
  const src = fs.readFileSync(new URL('./main.js', import.meta.url), 'utf8');
  assert.ok(!/URLSearchParams|location\.search|location\.href/.test(src), 'main.js must not read URL parameters');
});
