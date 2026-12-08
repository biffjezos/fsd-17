// WebGL2 splat renderer for the surfel map + a tiny mat4 toolkit.
// Surfels are drawn as screen-facing round point sprites sized from their
// world radius, so neighbouring splats overlap and fill the gaps.

export const M = {
  perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  },
  lookAt(eye, target, up = [0, 1, 0]) {
    let z = norm(sub(eye, target)), x = norm(cross(up, z));
    if (!isFinite(x[0]) || len(cross(up, z)) < 1e-6) x = [1, 0, 0];
    const y = cross(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  },
};
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

const SPLAT_VS = `#version 300 es
layout(location=0) in vec4 a_pos;   // xyz + radius
layout(location=1) in vec4 a_col;
uniform mat4 u_view, u_proj;
uniform float u_pxPerUnit;           // P[5] * viewportHeight / 2
uniform float u_size;                // user point-size multiplier
out vec3 v_col;
void main() {
  vec4 vp = u_view * vec4(a_pos.xyz, 1.0);
  gl_Position = u_proj * vp;
  float dist = max(-vp.z, 0.05);
  // perspective size; for orthographic-ish top views this still behaves well
  gl_PointSize = clamp(a_pos.w * u_pxPerUnit / dist * 1.1 * u_size, 1.0, 12.0);
  v_col = a_col.rgb;
}`;
const SPLAT_FS = `#version 300 es
precision mediump float;
uniform float u_flat;                // 1 = geometry only: one neutral colour instead of the texture
in vec3 v_col;
out vec4 o;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  // flat colour: overlapping discs then read as a continuous surface
  o = vec4((u_flat > 0.5 ? vec3(0.78) : v_col) * (1.0 - 0.15 * r2), 1.0);
}`;

// 3D Gaussian splats: every surfel is a thin Gaussian lying in its surface (normal from the map).
// The 3D covariance is projected to a 2D ellipse (EWA); soft alpha, drawn back to front.
const GS_VS = `#version 300 es
layout(location=0) in vec4 a_pos;   // xyz + radius
layout(location=1) in vec4 a_nrm;   // normal (0 = unknown -> round dot)
layout(location=2) in vec4 a_col;
uniform mat4 u_view, u_proj;
uniform vec2 u_vp;
uniform float u_size;
out vec3 v_col;
out vec2 v_q;
out float v_shade;
void main() {
  vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1)) * 2.0 - 1.0;
  vec4 vp = u_view * vec4(a_pos.xyz, 1.0);
  float z = max(-vp.z, 0.05);
  float r = a_pos.w * u_size;
  vec3 n = mat3(u_view) * a_nrm.xyz;
  float nl = length(n);
  float st = r * 0.6, sn = nl > 0.5 ? r * 0.12 : r * 0.6;
  n = nl > 0.5 ? n / nl : vec3(0.0, 0.0, 1.0);
  v_shade = nl > 0.5 ? abs(n.z) : 0.7;
  mat3 S = mat3(st * st) + (sn * sn - st * st) * mat3(n.x * n, n.y * n, n.z * n);
  float fx = u_proj[0][0] * u_vp.x * 0.5, fy = u_proj[1][1] * u_vp.y * 0.5;
  // view space looks down -z (z = -vp.z): px = fx*x/z, py = fy*y/z
  vec3 r0 = vec3(fx / z, 0.0, fx * vp.x / (z * z));
  vec3 r1 = vec3(0.0, fy / z, fy * vp.y / (z * z));
  float a = dot(r0, S * r0) + 0.3, b = dot(r0, S * r1), c = dot(r1, S * r1) + 0.3;
  float tr = 0.5 * (a + c), df = sqrt(max(0.25 * (a - c) * (a - c) + b * b, 0.0));
  float l1 = tr + df, l2 = max(tr - df, 0.05);
  vec2 e1 = abs(b) > 1e-6 ? normalize(vec2(l1 - c, b)) : (a >= c ? vec2(1, 0) : vec2(0, 1));
  vec2 e2 = vec2(-e1.y, e1.x);
  vec2 off = (e1 * sqrt(l1) * corner.x + e2 * sqrt(l2) * corner.y) * 3.0;
  off = clamp(off, vec2(-40.0), vec2(40.0));
  vec4 clip = u_proj * vp;
  gl_Position = vec4(clip.xy + off * 2.0 / u_vp * clip.w, clip.z, clip.w);
  v_q = corner * 3.0;
  v_col = a_col.rgb;
}`;
const GS_FS = `#version 300 es
precision mediump float;
uniform float u_flat;
in vec3 v_col; in vec2 v_q; in float v_shade; out vec4 o;
void main() {
  float a = exp(-0.5 * dot(v_q, v_q)) * 0.92;
  if (a < 0.02) discard;
  o = vec4(u_flat > 0.5 ? vec3(0.30 + 0.55 * v_shade) : v_col, a);
}`;
const LINE_VS = `#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_col;
uniform mat4 u_view, u_proj;
out vec3 v_col;
void main() { gl_Position = u_proj * u_view * vec4(a_pos, 1.0); v_col = a_col; }`;
const LINE_FS = `#version 300 es
precision mediump float;
in vec3 v_col; out vec4 o;
void main() { o = vec4(v_col, 1.0); }`;

function program(gl, vs, fs) {
  const mk = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

const MESH_VS = `#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec2 a_uv;
uniform mat4 u_view, u_proj;
out vec2 v_uv;
out vec3 v_vp;
void main() { vec4 vp = u_view * vec4(a_pos, 1.0); gl_Position = u_proj * vp; v_uv = a_uv; v_vp = vp.xyz; }`;
const MESH_FS = `#version 300 es
precision mediump float;
uniform sampler2D u_tex;
uniform float u_flat;
in vec2 v_uv; in vec3 v_vp; out vec4 o;
void main() {
  vec4 c = texture(u_tex, v_uv);
  if (c.a < 0.5) discard;
  if (u_flat > 0.5) {                     // geometry only: one colour, shaded by the surface angle
    vec3 n = normalize(cross(dFdx(v_vp), dFdy(v_vp)));
    o = vec4(vec3(0.30 + 0.55 * abs(n.z)), 1.0);
  } else o = vec4(c.rgb, 1.0);
}`;

/**
 * Textured keyframe meshes: each keyframe is a depth-map grid mesh textured with
 * the camera image it came from. A new view of the same place replaces the old keyframe.
 */
export class MeshRenderer {
  constructor(gl, maxKeyframes = 160) {
    this.gl = gl; this.max = maxKeyframes;
    this.prog = program(gl, MESH_VS, MESH_FS);
    this.uView = gl.getUniformLocation(this.prog, 'u_view');
    this.uProj = gl.getUniformLocation(this.prog, 'u_proj');
    this.uFlat = gl.getUniformLocation(this.prog, 'u_flat');
    this.flat = false;      // true: no texture, one shaded colour
    this.frames = [];
  }
  get triangles() { return this.frames.reduce((n, f) => n + f.count / 3, 0); }

  /**
   * pose: camera-to-world (column-major). Returns true if a keyframe was added/updated.
   * opts.q     quality of this keyframe: it replaces a nearby older one only if it scores at least 0.9× as well
   */
  add(verts, indices, rgba, w, h, pose, now, minAge = 1.0, opts = {}) {
    if (indices.length === 0) return false;
    const fwd = [-pose[8], -pose[9], -pose[10]], pos = [pose[12], pose[13], pose[14]];
    let near = -1;
    for (let i = 0; i < this.frames.length && !opts.keepAll; i++) {
      const f = this.frames[i];
      const cos = fwd[0] * f.fwd[0] + fwd[1] * f.fwd[1] + fwd[2] * f.fwd[2];
      const dist = Math.hypot(pos[0] - f.pos[0], pos[1] - f.pos[1], pos[2] - f.pos[2]);
      if (cos > 0.978 && dist < 0.3) { near = i; break; }     // within ~12 degrees and 30 cm
    }
    if (near >= 0 && now - this.frames[near].time < minAge) return false;
    if (near >= 0 && opts.q !== undefined && this.frames[near].q > opts.q / 0.9) return false;   // the old one stitched better: keep it
    if (near >= 0) this.dispose(this.frames.splice(near, 1)[0]);
    else if (this.frames.length >= this.max) this.dispose(this.frames.shift());
    const gl = this.gl;
    const vao = gl.createVertexArray(), vb = gl.createBuffer(), ib = gl.createBuffer(), tex = gl.createTexture();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const frame = { vao, vb, ib, tex, count: indices.length, fwd, pos, time: now, q: opts.q ?? 1, verts: verts.slice(), indices: indices.slice() };
    this.frames.push(frame);
    return true;
  }
  dispose(f) {
    const gl = this.gl;
    gl.deleteVertexArray(f.vao); gl.deleteBuffer(f.vb); gl.deleteBuffer(f.ib); gl.deleteTexture(f.tex);
  }
  clear() { this.frames.forEach((f) => this.dispose(f)); this.frames = []; }
  draw(view, proj) {
    if (!this.frames.length) return;
    const gl = this.gl;
    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.uView, false, view);
    gl.uniformMatrix4fv(this.uProj, false, proj);
    gl.uniform1f(this.uFlat, this.flat ? 1 : 0);
    gl.depthFunc(gl.LEQUAL);
    gl.activeTexture(gl.TEXTURE0);
    for (const f of this.frames) {          // oldest first: newer keyframes win ties
      gl.bindTexture(gl.TEXTURE_2D, f.tex);
      gl.bindVertexArray(f.vao);
      gl.drawElements(gl.TRIANGLES, f.count, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
    gl.depthFunc(gl.LESS);
  }
}

export class SplatRenderer {
  constructor(gl) {
    this.gl = gl;
    this.splat = program(gl, SPLAT_VS, SPLAT_FS);
    this.line = program(gl, LINE_VS, LINE_FS);
    this.u = {
      view: gl.getUniformLocation(this.splat, 'u_view'),
      proj: gl.getUniformLocation(this.splat, 'u_proj'),
      px: gl.getUniformLocation(this.splat, 'u_pxPerUnit'),
      size: gl.getUniformLocation(this.splat, 'u_size'),
      flat: gl.getUniformLocation(this.splat, 'u_flat'),
      lview: gl.getUniformLocation(this.line, 'u_view'),
      lproj: gl.getUniformLocation(this.line, 'u_proj'),
    };
    this.vao = gl.createVertexArray();
    this.posBuf = gl.createBuffer();
    this.colBuf = gl.createBuffer();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 4, 0);
    gl.bindVertexArray(null);

    this.lineVao = gl.createVertexArray();
    this.lineBuf = gl.createBuffer();
    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    gl.bindVertexArray(null);
    this.count = 0;
    this.lineCount = 0;
    this.sizeScale = 0.6;
    this.gs = program(gl, GS_VS, GS_FS);
    this.gu = { view: gl.getUniformLocation(this.gs, 'u_view'), proj: gl.getUniformLocation(this.gs, 'u_proj'), vp: gl.getUniformLocation(this.gs, 'u_vp'), size: gl.getUniformLocation(this.gs, 'u_size'), flat: gl.getUniformLocation(this.gs, 'u_flat') };
    this.gvao = gl.createVertexArray(); this.gBuf = gl.createBuffer(); this.gCol = gl.createBuffer();
    gl.bindVertexArray(this.gvao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gBuf);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0); gl.vertexAttribDivisor(0, 1);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16); gl.vertexAttribDivisor(1, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gCol);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 4, 0); gl.vertexAttribDivisor(2, 1);
    gl.bindVertexArray(null);
    this.roomVao = gl.createVertexArray(); this.roomBuf = gl.createBuffer(); this.roomTris = 0;
    this.roomLineVao = gl.createVertexArray(); this.roomLineBuf = gl.createBuffer(); this.roomLines = 0;
    for (const [vao, buf] of [[this.roomVao, this.roomBuf], [this.roomLineVao, this.roomLineBuf]]) {
      gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    }
    gl.bindVertexArray(null);
    this.showRoom = false;
    this.showPlanes = false;
    this.showGauss = false;
    this.g = null;               // CPU copies for depth sorting: { pos, nrm, col, n }
    this.gSortedView = null; this.gSortAt = 0;
    this.mesh = null;            // MeshRenderer, set by the app
    this.showMesh = false;
    this.showPoints = true;
    this.flat = false;           // geometry only (one colour) instead of the texture
  }

  /** Upload straight from WASM memory views (copied by the driver). */
  upload(pos, col, count) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, col, gl.DYNAMIC_DRAW);
    this.count = count;
  }

  /** Gaussian-splat data: pos (x,y,z,r), normals (xyz), colours; copied, so WASM memory may move. */
  uploadGauss(pos, nrm, col, n) {
    this.g = { pos: pos.slice(0, n * 4), nrm: nrm.slice(0, n * 3), col: col.slice(0, n * 4), n };
    this.gSortedView = null; this.gSortAt = 0;
  }

  /** Re-order the splats far-to-near for the current view (at most ~4 times a second). */
  sortGauss(view, now) {
    const g = this.g;
    if (!g || g.n === 0) return;
    if (this.gSortedView) {
      const v = this.gSortedView; let moved = 0;
      for (let i = 0; i < 16; i++) moved += Math.abs(v[i] - view[i]);
      if (moved < 0.02 && !this.gDirty) return;
      if (now - this.gSortAt < 250) return;
    }
    const n = g.n, keys = new Float64Array(n);
    let lo = Infinity, hi = -Infinity;
    const d = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const z = view[2] * g.pos[i * 4] + view[6] * g.pos[i * 4 + 1] + view[10] * g.pos[i * 4 + 2] + view[14];   // < 0 in front
      d[i] = z; if (z < lo) lo = z; if (z > hi) hi = z;
    }
    const span = Math.max(hi - lo, 1e-6);
    for (let i = 0; i < n; i++) keys[i] = Math.floor((d[i] - lo) / span * 1048575) * 262144 + i;   // far (most negative) first
    keys.sort();
    const buf = new Float32Array(n * 8), col = new Uint8Array(n * 4);
    for (let k = 0; k < n; k++) {
      const i = keys[k] % 262144;
      buf.set(g.pos.subarray(i * 4, i * 4 + 4), k * 8);
      buf.set(g.nrm.subarray(i * 3, i * 3 + 3), k * 8 + 4);
      col.set(g.col.subarray(i * 4, i * 4 + 4), k * 4);
    }
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gBuf); gl.bufferData(gl.ARRAY_BUFFER, buf, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gCol); gl.bufferData(gl.ARRAY_BUFFER, col, gl.DYNAMIC_DRAW);
    this.gCount = n; this.gSortedView = Float32Array.from(view); this.gSortAt = now; this.gDirty = false;
  }

  /** Room rectangles (15 floats each: 4 corners + mean colour 0-255): filled quads with dark outlines. */
  setRoom(r) {
    const gl = this.gl, k = r.length / 15, tri = [], lin = [];
    const v = (a, c, f = 1) => [a[0], a[1], a[2], c[0] * f, c[1] * f, c[2] * f];
    for (let i = 0; i < k; i++) {
      const o = i * 15, P = [0, 1, 2, 3].map((j) => [r[o + j * 3], r[o + j * 3 + 1], r[o + j * 3 + 2]]);
      const c = [r[o + 12] / 255, r[o + 13] / 255, r[o + 14] / 255];
      for (const j of [0, 1, 2, 0, 2, 3]) tri.push(...v(P[j], c));
      for (let j = 0; j < 4; j++) lin.push(...v(P[j], c, 0.35), ...v(P[(j + 1) % 4], c, 0.35));
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.roomBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(tri), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.roomLineBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lin), gl.DYNAMIC_DRAW);
    this.roomTris = tri.length / 6; this.roomLines = lin.length / 6;
  }

  /** Overlay lines: ground grid, camera trail, camera frustum. */
  setLines(cam, trail) {
    const v = [];
    const push = (a, b, c) => { v.push(a[0], a[1], a[2], c[0], c[1], c[2], b[0], b[1], b[2], c[0], c[1], c[2]); };
    const g = 0.18, gy = this.groundY ?? 0;
    for (let i = -10; i <= 10; i++) {
      const cx = Math.round(cam ? cam.pos[0] : 0), cz = Math.round(cam ? cam.pos[2] : 0);
      push([cx + i, gy, cz - 10], [cx + i, gy, cz + 10], [g, g, g + 0.03]);
      push([cx - 10, gy, cz + i], [cx + 10, gy, cz + i], [g, g, g + 0.03]);
    }
    for (let i = 1; i < trail.length; i++) push(trail[i - 1], trail[i], [0.2, 0.8, 1.0]);
    if (cam) {
      // frustum: apex at camera, 4 corners 0.5 m ahead
      const m = cam.pose, o = cam.pos;
      const P = (x, y, z) => [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
      const c = [P(-0.2, 0.3, -0.5), P(0.2, 0.3, -0.5), P(0.2, -0.3, -0.5), P(-0.2, -0.3, -0.5)];
      const y = [1, 0.85, 0.2];
      for (let i = 0; i < 4; i++) { push(o, c[i], y); push(c[i], c[(i + 1) % 4], y); }
    }
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
    this.lineCount = v.length / 6;
  }

  /** Draw into the current framebuffer inside viewport [x, y, w, h] (GL pixels). */
  draw(view, proj, vp, { clear = true, bg = [0.04, 0.05, 0.07, 1] } = {}) {
    const gl = this.gl;
    gl.viewport(vp[0], vp[1], vp[2], vp[3]);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(vp[0], vp[1], vp[2], vp[3]);
    if (clear) { gl.clearColor(...bg); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); }
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.BLEND);

    gl.useProgram(this.line);
    gl.uniformMatrix4fv(this.u.lview, false, view);
    gl.uniformMatrix4fv(this.u.lproj, false, proj);
    gl.bindVertexArray(this.lineVao);
    gl.drawArrays(gl.LINES, 0, this.lineCount);

    if (this.mesh && this.showMesh) this.mesh.draw(view, proj);
    if (this.planes && this.showPlanes) this.planes.draw(view, proj);

    if (this.showRoom && this.roomTris > 0) {
      gl.useProgram(this.line);
      gl.uniformMatrix4fv(this.u.lview, false, view);
      gl.uniformMatrix4fv(this.u.lproj, false, proj);
      gl.disable(gl.CULL_FACE);
      gl.bindVertexArray(this.roomVao); gl.drawArrays(gl.TRIANGLES, 0, this.roomTris);
      gl.bindVertexArray(this.roomLineVao); gl.drawArrays(gl.LINES, 0, this.roomLines);
    }
    if (this.showGauss && this.g && this.g.n > 0) {
      this.sortGauss(view, performance.now());
      gl.useProgram(this.gs);
      gl.uniformMatrix4fv(this.gu.view, false, view);
      gl.uniformMatrix4fv(this.gu.proj, false, proj);
      gl.uniform2f(this.gu.vp, vp[2], vp[3]);
      gl.uniform1f(this.gu.size, this.gaussScale ?? 1.4);
      gl.uniform1f(this.gu.flat, this.flat ? 1 : 0);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.bindVertexArray(this.gvao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.gCount || 0);
      gl.depthMask(true); gl.disable(gl.BLEND);
    } else if (this.count > 0 && this.showPoints) {
      gl.useProgram(this.splat);
      gl.uniformMatrix4fv(this.u.view, false, view);
      gl.uniformMatrix4fv(this.u.proj, false, proj);
      gl.uniform1f(this.u.px, proj[5] * vp[3] * 0.5);
      gl.uniform1f(this.u.size, this.sizeScale);
      gl.uniform1f(this.u.flat, this.flat ? 1 : 0);
      gl.bindVertexArray(this.vao);
      gl.drawArrays(gl.POINTS, 0, this.count);
    }
    gl.bindVertexArray(null);
    gl.disable(gl.SCISSOR_TEST);
  }
}

/**
 * Virtual "drone" camera that follows the phone.
 *  chase: behind & above, follows heading     top: straight down, north-up
 *  orbit: free (drag / pinch / wheel), still follows position
 */
export class DroneCam {
  constructor() {
    this.mode = 'chase';
    this.dist = 6;
    this.yaw = 0; this.pitch = 0.9;      // orbit state
    this.heading = 0;                     // smoothed phone heading
    this.target = [0, 0, 0];
    this.focus = 'camera';                // 'camera' | 'scene'
    this.scene = null;                    // { center: [x,y,z], size } bounding box of the map
    this.pan = [0, 0, 0];                 // user offset from two-finger dragging
    this.autoFit = true;                  // fit the zoom to the scene until the user zooms
  }
  setFocus(f) { this.focus = f; this.pan = [0, 0, 0]; this.autoFit = true; }
  follow(cam, dt = 1 / 30) {
    if (!cam) return;
    const m = cam.pose;
    const fx = -m[8], fz = -m[10];        // camera looks along -Z
    if (Math.hypot(fx, fz) > 0.2) {
      const h = Math.atan2(fz, fx);
      let d = h - this.heading;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      this.heading += d * Math.min(1, dt * 3);
    }
    const k = Math.min(1, dt * 4);
    const goal = this.focus === 'scene' && this.scene ? this.scene.center : cam.pos;
    for (let i = 0; i < 3; i++) this.target[i] += (goal[i] - this.target[i]) * k;
    if (this.focus === 'scene' && this.scene && this.autoFit) {
      const want = Math.min(80, Math.max(2.5, this.scene.size * 1.1));
      this.dist += (want - this.dist) * k;
    }
  }
  matrices(aspect) {
    const t = [this.target[0] + this.pan[0], this.target[1] - 0.8 + this.pan[1], this.target[2] + this.pan[2]];
    let eye;
    if (this.mode === 'top') {
      eye = [t[0], t[1] + this.dist * 1.6, t[2] + 0.001];
      return { view: M.lookAt(eye, t, [0, 0, -1]), proj: M.perspective(0.9, aspect, 0.05, 200) };
    }
    const yaw = this.mode === 'chase' ? this.heading : this.yaw;
    const pitch = this.mode === 'chase' ? 0.75 : this.pitch;
    const back = [-Math.cos(yaw), 0, -Math.sin(yaw)];
    eye = [t[0] + back[0] * this.dist * Math.cos(pitch), t[1] + this.dist * Math.sin(pitch), t[2] + back[2] * this.dist * Math.cos(pitch)];
    const ahead = [t[0] - back[0] * 1.5, t[1], t[2] - back[2] * 1.5];
    return { view: M.lookAt(eye, ahead), proj: M.perspective(1.0, aspect, 0.05, 200) };
  }
  /** Two-finger drag: move the scene with the fingers (dx, dy in screen pixels). */
  panBy(dx, dy) {
    const k = this.dist * 0.0022;
    if (this.mode === 'top') { this.pan[0] -= dx * k; this.pan[2] -= dy * k; return; }
    const yaw = this.mode === 'chase' ? this.heading : this.yaw;
    const f = [Math.cos(yaw), Math.sin(yaw)], r = [-Math.sin(yaw), Math.cos(yaw)];
    this.pan[0] += -r[0] * dx * k + f[0] * dy * k;
    this.pan[2] += -r[1] * dx * k + f[1] * dy * k;
  }
  /** Pointer / wheel controls for orbit + zoom + pan. */
  attach(el) {
    const pts = new Map();
    let lastPinch = 0, lastMid = null;
    el.addEventListener('pointerdown', (e) => { pts.set(e.pointerId, [e.clientX, e.clientY]); });
    el.addEventListener('pointerup', (e) => pts.delete(e.pointerId));
    el.addEventListener('pointercancel', (e) => pts.delete(e.pointerId));
    el.addEventListener('pointermove', (e) => {
      if (!pts.has(e.pointerId)) return;
      const prev = pts.get(e.pointerId);
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 1) {
        if (this.mode !== 'orbit') { this.mode = 'orbit'; this.yaw = this.heading; this.onModeChange?.(); }
        this.yaw += (e.clientX - prev[0]) * 0.008;
        this.pitch = Math.min(1.55, Math.max(0.05, this.pitch + (e.clientY - prev[1]) * 0.006));
      } else if (pts.size === 2) {
        const [a, b] = [...pts.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        if (lastPinch) {
          this.dist = Math.min(80, Math.max(1, this.dist * lastPinch / d));
          if (Math.abs(d - lastPinch) > 0.5) this.autoFit = false;
        }
        if (lastMid) this.panBy(mid[0] - lastMid[0], mid[1] - lastMid[1]);
        lastPinch = d; lastMid = mid;
      }
    });
    el.addEventListener('pointerup', () => { if (pts.size < 2) { lastPinch = 0; lastMid = null; } });
    el.addEventListener('wheel', (e) => { e.preventDefault(); this.autoFit = false; this.dist = Math.min(80, Math.max(1, this.dist * Math.exp(e.deltaY * 0.001))); }, { passive: false });
  }
}
