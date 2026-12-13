// The training kernels of fsd-gputrain (crates/gputrain/src/lib.rs, WGSL) in CUDA C. The same arithmetic in the same order, one thread per
// output element. Every kernel has the same signature, so one launcher serves them all: the values `u`, then five buffers A..E (a kernel
// that needs fewer gets null for the rest). The slots of each kernel are named in its comment.

struct U {
  unsigned b, cin, cout, p, w_off, b_off, flag, n;
  float f0, f1, f2, f3;
  unsigned dil, pad0, pad1, pad2;
};

#define IDX() (blockIdx.x * blockDim.x + threadIdx.x)
#define ARGS U u, float* A, float* B, float* C, float* D, float* E

// y = relu(conv3x3(x) + bias).  A = x, B = params, C = y
extern "C" __global__ void fwd(ARGS) {
  const float* x = A; const float* par = B; float* y = C;
  unsigned idx = IDX();
  if (idx >= u.n) return;
  unsigned p = u.p;
  unsigned ox = idx % p, oy = (idx / p) % p, o = (idx / (p * p)) % u.cout, b = idx / (p * p * u.cout);
  float s = par[u.b_off + o];
  for (unsigned i = 0; i < u.cin; i++) {
    for (unsigned ky = 0; ky < 3; ky++) {
      int iy = (int)oy + ((int)ky - 1) * (int)u.dil;
      if (iy < 0 || iy >= (int)p) continue;
      for (unsigned kx = 0; kx < 3; kx++) {
        int ix = (int)ox + ((int)kx - 1) * (int)u.dil;
        if (ix < 0 || ix >= (int)p) continue;
        s += x[((b * u.cin + i) * p + (unsigned)iy) * p + (unsigned)ix] * par[u.w_off + ((o * u.cin + i) * 3 + ky) * 3 + kx];
      }
    }
  }
  if (u.flag == 1) s = fmaxf(s, 0.0f);
  y[idx] = s;
}

// Loss element and gradient at the output: flag 0 = L1, 1 = L2; f0 = 1 / denominator.  A = pred, B = target, C = mask, D = dy, E = elem
extern "C" __global__ void loss(ARGS) {
  const float* pred = A; const float* tgt = B; const float* mask = C; float* dy = D; float* elem = E;
  unsigned j = IDX();
  if (j >= u.n) return;
  unsigned pp = u.p * u.p;
  float m = mask[(j / (u.cout * pp)) * pp + j % pp];
  float d = pred[j] - tgt[j];
  float l = fabsf(d);
  float gr = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
  if (u.flag == 1) { l = d * d; gr = 2.0f * d; }
  elem[j] = l * m * u.f0;
  dy[j] = gr * m * u.f0;
}

// 256 partial sums of the loss elements, one per thread (the 256 are added on the host).  A = elem, B = partial
extern "C" __global__ void sum_part(ARGS) {
  const float* elem = A; float* part = B;
  unsigned t = IDX();
  if (t >= 256) return;
  float s = 0.0f;
  for (unsigned j = t; j < u.n; j += 256) s += elem[j];
  part[t] = s;
}

// Gradient at the layer's input (flag 1: through the ReLU of the previous layer, using its output).  A = dy, B = params, C = xact, D = dx
extern "C" __global__ void bwd_in(ARGS) {
  const float* dy = A; const float* par = B; const float* xact = C; float* dx = D;
  unsigned idx = IDX();
  if (idx >= u.n) return;
  unsigned p = u.p;
  if (u.flag == 1 && xact[idx] <= 0.0f) { dx[idx] = 0.0f; return; }
  unsigned ix = idx % p, iy = (idx / p) % p, i = (idx / (p * p)) % u.cin, b = idx / (p * p * u.cin);
  float s = 0.0f;
  for (unsigned o = 0; o < u.cout; o++) {
    for (unsigned ky = 0; ky < 3; ky++) {
      int oy = (int)iy - ((int)ky - 1) * (int)u.dil;
      if (oy < 0 || oy >= (int)p) continue;
      for (unsigned kx = 0; kx < 3; kx++) {
        int ox = (int)ix - ((int)kx - 1) * (int)u.dil;
        if (ox < 0 || ox >= (int)p) continue;
        s += dy[((b * u.cout + o) * p + (unsigned)oy) * p + (unsigned)ox] * par[u.w_off + ((o * u.cin + i) * 3 + ky) * 3 + kx];
      }
    }
  }
  dx[idx] = s;
}

// Gradient of the weights (the first cout*cin*9 threads) and of the biases (the next cout).  A = dy, B = x, C = grad
extern "C" __global__ void bwd_w(ARGS) {
  const float* dy = A; const float* x = B; float* grad = C;
  unsigned idx = IDX();
  if (idx >= u.n) return;
  unsigned p = u.p;
  unsigned nw = u.cout * u.cin * 9;
  float s = 0.0f;
  if (idx < nw) {
    unsigned o = idx / (u.cin * 9), i = (idx / 9) % u.cin, ky = (idx / 3) % 3, kx = idx % 3;
    for (unsigned bb = 0; bb < u.b; bb++) {
      for (unsigned oy = 0; oy < p; oy++) {
        int iy = (int)oy + ((int)ky - 1) * (int)u.dil;
        if (iy < 0 || iy >= (int)p) continue;
        for (unsigned ox = 0; ox < p; ox++) {
          int ix = (int)ox + ((int)kx - 1) * (int)u.dil;
          if (ix < 0 || ix >= (int)p) continue;
          s += dy[((bb * u.cout + o) * p + oy) * p + ox] * x[((bb * u.cin + i) * p + (unsigned)iy) * p + (unsigned)ix];
        }
      }
    }
    grad[u.w_off + idx] = s;
  } else {
    unsigned o = idx - nw;
    for (unsigned bb = 0; bb < u.b; bb++) {
      for (unsigned k = 0; k < p * p; k++) s += dy[(bb * u.cout + o) * p * p + k];
    }
    grad[u.b_off + o] = s;
  }
}

// One value of a picture of side `side` (buffer of nchan channels) at the pixel (x, y) of a picture of side q: a block average when the
// source is bigger, the covering pixel when it is smaller (the same as convnet::resample).
__device__ float sample(const float* buf, unsigned b, unsigned nchan, unsigned ch, unsigned side, unsigned q, unsigned x, unsigned y) {
  if (side == q) return buf[((b * nchan + ch) * q + y) * q + x];
  if (side > q) {
    unsigned f = side / q;
    float acc = 0.0f;
    for (unsigned j = 0; j < f; j++)
      for (unsigned i = 0; i < f; i++)
        acc += buf[((b * nchan + ch) * side + y * f + j) * side + x * f + i];
    return acc / (float)(f * f);
  }
  unsigned f = q / side;
  return buf[((b * nchan + ch) * side + y / f) * side + x / f];
}

// The input of a layer that works at another scale or has a skip connection: the previous output (u.cout channels, side u.w_off) and the
// skip output (the other u.cin - u.cout channels, side u.b_off) resampled to the layer's side u.p.  A = prev, B = skip, C = dst
extern "C" __global__ void gather(ARGS) {
  const float* prev = A; const float* skip = B; float* dst = C;
  unsigned idx = IDX();
  if (idx >= u.n) return;
  unsigned q = u.p;
  unsigned x = idx % q, y = (idx / q) % q, c = (idx / (q * q)) % u.cin, b = idx / (q * q * u.cin);
  float v;
  if (c < u.cout) v = sample(prev, b, u.cout, c, u.w_off, q, x, y);
  else v = sample(skip, b, u.cin - u.cout, c - u.cout, u.b_off, q, x, y);
  dst[idx] = v;
}

// The gradient of the gather: g (u.cin channels of side u.p) goes back to a source of u.cout channels and side u.b_off, taking the channels
// from u.w_off on; flag 1 adds to what is already there.  A = g_in, B = dest
extern "C" __global__ void scatter(ARGS) {
  const float* g_in = A; float* dest = B;
  unsigned idx = IDX();
  if (idx >= u.n) return;
  unsigned ds = u.b_off, q = u.p;
  unsigned x = idx % ds, y = (idx / ds) % ds, c = (idx / (ds * ds)) % u.cout, b = idx / (ds * ds * u.cout);
  unsigned base = (b * u.cin + u.w_off + c) * q * q;
  float v = 0.0f;
  if (ds == q) {
    v = g_in[base + y * q + x];
  } else if (ds > q) {
    unsigned f = ds / q;
    v = g_in[base + (y / f) * q + x / f] / (float)(f * f);
  } else {
    unsigned f = q / ds;
    for (unsigned j = 0; j < f; j++)
      for (unsigned i = 0; i < f; i++) v += g_in[base + (y * f + j) * q + x * f + i];
  }
  if (u.flag == 1) dest[idx] = dest[idx] + v; else dest[idx] = v;
}

// The ReLU's gradient: zero where the layer's output was not positive.  A = act, B = dy
extern "C" __global__ void relu_mask(ARGS) {
  const float* act = A; float* dy = B;
  unsigned k = IDX();
  if (k >= u.n) return;
  if (act[k] <= 0.0f) dy[k] = 0.0f;
}

// Adam: f0 = learning rate, f1 / f2 = bias corrections of the first and second moment, f3 = epsilon.  A = params, B = grad, C = mom, D = vel
extern "C" __global__ void adam(ARGS) {
  float* par = A; const float* grad = B; float* mom = C; float* vel = D;
  unsigned k = IDX();
  if (k >= u.n) return;
  float gr = grad[k];
  float m = @BETA1@ * mom[k] + (1.0f - @BETA1@) * gr;
  float v = @BETA2@ * vel[k] + (1.0f - @BETA2@) * gr * gr;
  mom[k] = m;
  vel[k] = v;
  par[k] = par[k] - u.f0 * (m * u.f1) / (sqrtf(v * u.f2) + u.f3);
}
