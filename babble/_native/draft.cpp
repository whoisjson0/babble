// Native draft model for speculative decoding (`BABBLE_NATIVE_SPEC=draft`).
//
// A small dense decoder (RMSNorm, RoPE multi-head attention, SwiGLU, tied
// embedding) trained by experiments/spec_draft/train.py, run here next to the
// target engine (engine.cpp) as its own shared library, built and cached the
// same way (babble/_native/__init__.py) and driven by babble/specdraft.py.
//
// Weights are int8 with one fp32 scale per output row, row-major [N][K], so a
// whole model is a few MB and stays in L3 between the draft steps of a round.
// Activations are quantized to int8 per row for the matmuls (W8A8, see
// matmul8): the drafter only proposes, so its numerics never affect exactness.
// The output head is the tied embedding restricted to the `hv` most frequent
// reply tokens (head_ids): the drafter only proposes, so it never needs the
// long tail, and the head is what dominates per-token weight reads.
//
// Context: each stream keeps its whole history (prompt + accepted tokens) but
// the model only sees a window of it -- KV positions 0..ctx-1 hold
// hist[base ...]. When the window is full, it restarts from the last `keep`
// tokens (re-prefilled). The model was trained on such windows (positions
// start at 0 at the window start).
//
// One dr_draft call is one parallel region: catch-up rows (tokens accepted
// since the last round that have no KV yet), then up to kmax draft steps for
// every requested stream at once (one row per stream per step), each followed
// by sampling. Drafting a stream stops early when the running product of its
// drafts' proposal probabilities falls below `tau` (adaptive k).
//
// Proposals are either one-hot (argmax of the draft logits; greedy decoding,
// or `stochastic=0`) or sampled from q, the draft's own logits warped like the
// target sampler (repetition penalty, no-repeat-ngram ban, frequency/presence
// penalties, temperature, top-k, top-p). In the sampled mode the full sparse q
// of every draft position is returned, and the target accepts the draft with
// probability min(1, p/q) and otherwise samples from norm(max(0, p - q))
// (eng_spec_step_q in engine.cpp) -- exact speculative sampling either way.
//
// NOT thread-safe: callers serialize (the target engine's lock covers both).

#include <immintrin.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define BABBLE_DRAFT_ABI 1

namespace {

template <class T>
T* amalloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, std::max<size_t>(64, n * sizeof(T))) != 0) return nullptr;
  memset(p, 0, n * sizeof(T));
  return static_cast<T*>(p);
}

long futex(std::atomic<uint32_t>* addr, int op, uint32_t val) {
  return syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), op, val, nullptr, nullptr, 0);
}

// Spin-then-sleep pool: workers spin only briefly after a job (the target's
// verify forward runs right after a draft round and needs the cores).
struct Pool {
  int n = 1;
  std::vector<std::thread> th;
  alignas(64) std::atomic<uint32_t> gen{0};
  alignas(64) std::atomic<int> pending{0};
  alignas(64) std::atomic<int> bar_count{0};
  alignas(64) std::atomic<uint32_t> bar_gen{0};
  alignas(64) void (*fn)(void*, int) = nullptr;
  void* arg = nullptr;
  std::atomic<bool> quit{false};

  void start(int nthreads) {
    n = std::max(1, nthreads);
    for (int t = 1; t < n; ++t) th.emplace_back([this, t] { worker(t); });
  }
  void stop() {
    quit = true;
    gen.fetch_add(1, std::memory_order_release);
    futex(&gen, FUTEX_WAKE_PRIVATE, INT_MAX);
    for (auto& t : th) t.join();
    th.clear();
  }
  void worker(int tid) {
    uint32_t seen = gen.load(std::memory_order_acquire);
    for (;;) {
      int spins = 0;
      uint32_t g;
      while ((g = gen.load(std::memory_order_acquire)) == seen) {
        if (++spins < 2048)
          _mm_pause();
        else
          futex(&gen, FUTEX_WAIT_PRIVATE, seen);
      }
      seen = g;
      if (quit.load()) return;
      fn(arg, tid);
      pending.fetch_sub(1, std::memory_order_acq_rel);
    }
  }
  void run(void (*f)(void*, int), void* a) {
    fn = f;
    arg = a;
    pending.store(n - 1, std::memory_order_release);
    gen.fetch_add(1, std::memory_order_acq_rel);
    if (n > 1) futex(&gen, FUTEX_WAKE_PRIVATE, INT_MAX);
    f(a, 0);
    while (pending.load(std::memory_order_acquire) != 0) _mm_pause();
  }
  void barrier() {
    if (n == 1) return;
    uint32_t g = bar_gen.load(std::memory_order_acquire);
    if (bar_count.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
      bar_count.store(0, std::memory_order_relaxed);
      bar_gen.fetch_add(1, std::memory_order_release);
    } else {
      int spins = 0;
      while (bar_gen.load(std::memory_order_acquire) == g) {
        if (++spins < (1 << 14))
          _mm_pause();
        else
          sched_yield();
      }
    }
  }
};

inline void split(int n, int nt, int tid, int& lo, int& hi) {
  lo = (int)((long)n * tid / nt);
  hi = (int)((long)n * (tid + 1) / nt);
}

inline float hsum(__m256 v) {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_add_ps(a, _mm_movehl_ps(a, a));
  a = _mm_add_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}

// ------------------------------------------------------------- W8A8 kernels
// Activations are quantized per row (symmetric, qmax 127) and multiplied with
// the int8 weights by vpmaddubsw: u8 = |a| and s8 = sign(w, a) (vpsignb), so
// every s16 pair sum is |a0||w0| + |a1||w1| <= 2*127*127 < 32767 (never
// saturates), then vpmaddwd with ones -> s32. ~3x fewer uops per MAC than
// dequantizing the weights to fp32. Only the draft's own numerics change;
// exactness of speculative decoding never depends on them. K % 32 == 0.
struct QRows {
  int8_t* q = nullptr;   // [rows][ld] signed
  uint8_t* a = nullptr;  // [rows][ld] |q|
  float* s = nullptr;    // [rows] scale
  int ld = 0;
};

void quant_row(const float* x, int K, int8_t* q, uint8_t* a, float* s) {
  __m256 mx = _mm256_setzero_ps();
  const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  for (int i = 0; i < K; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(x + i), absmask));
  __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
  m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
  const float amax = _mm_cvtss_f32(m4);
  const float sc = amax > 0 ? amax / 127.0f : 1.0f;
  *s = sc;
  const __m256 inv = _mm256_set1_ps(1.0f / sc);
  for (int i = 0; i < K; i += 32) {
    __m256i v[4];
    for (int j = 0; j < 4; ++j)
      v[j] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8 * j), inv));  // round to nearest
    const __m256i p16a = _mm256_packs_epi32(v[0], v[1]);
    const __m256i p16b = _mm256_packs_epi32(v[2], v[3]);
    __m256i p8 = _mm256_packs_epi16(p16a, p16b);
    // packs interleave 128-bit lanes: restore element order
    p8 = _mm256_permutevar8x32_epi32(p8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    p8 = _mm256_max_epi8(p8, _mm256_set1_epi8(-127));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + i), p8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i), _mm256_abs_epi8(p8));
  }
}

inline int hsum_i32(__m256i v) {
  __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
  a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
  return _mm_cvtsi128_si32(a);
}

inline __m256i dot32(__m256i acc, __m256i A, __m256i Q, const int8_t* w, __m256i ones) {
  const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
  return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(A, _mm256_sign_epi8(wv, Q)), ones));
}

// y[m][n] (=|+=) ws[n] * xs[m] * dot(q[m], W[n]) for n in [n0, n1), rows m < M.
// Weight blocks of 4 rows outer, activation rows inner: a block (4 x K bytes)
// stays in L1 while every row passes over it, so a prefill streams the
// weights once instead of once per row.
void matmul8(const QRows& X, int M, const int8_t* W, const float* ws, int K, int n0, int n1, float* y, int ldy, bool add) {
  const __m256i ones = _mm256_set1_epi16(1);
  int n = n0;
  for (; n + 4 <= n1; n += 4) {
    const int8_t* w0 = W + (size_t)n * K;
    for (int m = 0; m < M; ++m) {
      const int8_t* q = X.q + (size_t)m * X.ld;
      const uint8_t* a = X.a + (size_t)m * X.ld;
      __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
      for (int k = 0; k < K; k += 32) {
        const __m256i A = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k));
        const __m256i Q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + k));
        c0 = dot32(c0, A, Q, w0 + k, ones);
        c1 = dot32(c1, A, Q, w0 + K + k, ones);
        c2 = dot32(c2, A, Q, w0 + 2 * K + k, ones);
        c3 = dot32(c3, A, Q, w0 + 3 * K + k, ones);
      }
      const float xs = X.s[m];
      float* ym = y + (size_t)m * ldy;
      const float r0 = hsum_i32(c0) * xs * ws[n], r1 = hsum_i32(c1) * xs * ws[n + 1];
      const float r2 = hsum_i32(c2) * xs * ws[n + 2], r3 = hsum_i32(c3) * xs * ws[n + 3];
      if (add) { ym[n] += r0; ym[n + 1] += r1; ym[n + 2] += r2; ym[n + 3] += r3; }
      else { ym[n] = r0; ym[n + 1] = r1; ym[n + 2] = r2; ym[n + 3] = r3; }
    }
  }
  for (; n < n1; ++n) {
    const int8_t* w0 = W + (size_t)n * K;
    for (int m = 0; m < M; ++m) {
      const int8_t* q = X.q + (size_t)m * X.ld;
      const uint8_t* a = X.a + (size_t)m * X.ld;
      __m256i c = _mm256_setzero_si256();
      for (int k = 0; k < K; k += 32)
        c = dot32(c, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + k)), w0 + k, ones);
      const float r = hsum_i32(c) * X.s[m] * ws[n];
      float* ym = y + (size_t)m * ldy;
      if (add) ym[n] += r;
      else ym[n] = r;
    }
  }
}

void rmsnorm(const float* x, const float* w, float* out, int H, float eps) {
  __m256 acc = _mm256_setzero_ps();
  for (int i = 0; i < H; i += 8) {
    __m256 v = _mm256_loadu_ps(x + i);
    acc = _mm256_fmadd_ps(v, v, acc);
  }
  const float r = 1.0f / std::sqrt(hsum(acc) / H + eps);
  const __m256 rv = _mm256_set1_ps(r);
  for (int i = 0; i < H; i += 8)
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), rv), _mm256_loadu_ps(w + i)));
}

struct SampleParams {  // same layout as engine.cpp / babble._native.SampleParams
  int greedy;
  float temperature;
  int top_k;
  float top_p;
  float repetition_penalty;
  int no_repeat_ngram;
  int eos_id;
  int stop_at_eos;
  float frequency_penalty;
  float presence_penalty;
};

struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Layer {
  float *n1 = nullptr, *n2 = nullptr;
  int8_t *qkv = nullptr, *o = nullptr, *gu = nullptr, *down = nullptr;  // gu rows interleaved g0,u0,g1,u1,...
  float *qkv_s = nullptr, *o_s = nullptr, *gu_s = nullptr, *down_s = nullptr;
};

struct DStream {
  std::vector<int32_t> hist;  // prompt + accepted tokens
  std::vector<int32_t> cnt;   // occurrences per vocab id (penalties)
  std::vector<int32_t> uniq;
  int base = 0;    // hist index at KV position 0
  int nvalid = 0;  // KV positions holding hist[base .. base + nvalid)
  // last round: drafts and how many of them were fed (have KV at nvalid0 + i)
  std::vector<int32_t> last;
  int fed = 0, nvalid0 = 0;
  Rng rng{0};
  float* K = nullptr;  // [layers][ctx][d]
  float* V = nullptr;
  void push(int t) {
    hist.push_back(t);
    if (cnt[t]++ == 0) uniq.push_back(t);
  }
};

struct Draft {
  int d = 0, L = 0, H = 0, hd = 0, F = 0, V = 0, HV = 0, ctx = 0, keep = 0, nt = 1;
  float eps = 1e-5f;
  int8_t* emb = nullptr;
  float* emb_s = nullptr;
  int8_t* head = nullptr;
  float* head_s = nullptr;
  int32_t* head_ids = nullptr;
  std::vector<int32_t> inv;  // vocab id -> head index or -1
  std::vector<Layer> ly;
  float* nf = nullptr;
  float *rc = nullptr, *rs = nullptr;  // [ctx][hd/2]
  Pool pool;
  std::vector<DStream> st;
  int ns_cap = 0;
  // scratch for up to Mcap rows
  int Mcap = 0;
  float *x = nullptr, *xn = nullptr, *qkv = nullptr, *att = nullptr, *act = nullptr, *lg = nullptr;
  QRows qx;  // quantized activation rows (ld = max(d, F))
  std::vector<float*> sc;  // per-thread attention scores [ctx]
  // the current forward
  int M = 0;
  std::vector<int32_t> rtok, rsid, rpos;
  std::vector<int> lrow;  // rows whose logits are needed (index into rows), packed into lg
  int nl = 0;
  bool want_conf = true;

  void ensure_rows(int m) {
    if (m <= Mcap) return;
    Mcap = std::max(m, 2 * Mcap);
    for (float* p : {x, xn, qkv, att, act}) free(p);
    x = amalloc<float>((size_t)Mcap * d);
    xn = amalloc<float>((size_t)Mcap * d);
    qkv = amalloc<float>((size_t)Mcap * 3 * d);
    att = amalloc<float>((size_t)Mcap * d);
    act = amalloc<float>((size_t)Mcap * F);
    free(qx.q);
    free(qx.a);
    free(qx.s);
    qx.ld = std::max(d, F);
    qx.q = amalloc<int8_t>((size_t)Mcap * qx.ld);
    qx.a = amalloc<uint8_t>((size_t)Mcap * qx.ld);
    qx.s = amalloc<float>(Mcap);
  }
  void ensure_streams(int ns) {
    if ((int)st.size() < ns) st.resize(ns);
    for (int s = 0; s < ns; ++s) {
      if (!st[s].K) {
        st[s].K = amalloc<float>((size_t)L * ctx * d);
        st[s].V = amalloc<float>((size_t)L * ctx * d);
      }
    }
    if (ns > ns_cap) {
      ns_cap = ns;
      free(lg);
      lg = amalloc<float>((size_t)ns_cap * HV);
    }
  }
};

// ------------------------------------------------------------------ forward
// Rows (rtok, rsid, rpos): token, stream, KV position. Every row's K/V is
// written before any attention, so rows of one stream in one forward see each
// other causally. Logits (head vocabulary) for rows lrow[0..nl) land in lg.
inline void quant(Draft& D, const float* x, int K, int row) {
  quant_row(x, K, D.qx.q + (size_t)row * D.qx.ld, D.qx.a + (size_t)row * D.qx.ld, D.qx.s + row);
}

void forward(Draft& D, int tid) {
  const int M = D.M, d = D.d, H = D.H, hd = D.hd, F = D.F, nt = D.nt, ctx = D.ctx;
  int lo, hi;
  split(M, nt, tid, lo, hi);
  for (int m = lo; m < hi; ++m) {
    const int8_t* e = D.emb + (size_t)D.rtok[m] * d;
    const float s = D.emb_s[D.rtok[m]];
    for (int i = 0; i < d; ++i) D.x[(size_t)m * d + i] = e[i] * s;
  }
  D.pool.barrier();
  const float scale = 1.0f / std::sqrt((float)hd);
  for (int l = 0; l < D.L; ++l) {
    const Layer& Y = D.ly[l];
    split(M, nt, tid, lo, hi);
    for (int m = lo; m < hi; ++m) {
      rmsnorm(D.x + (size_t)m * d, Y.n1, D.xn + (size_t)m * d, d, D.eps);
      quant(D, D.xn + (size_t)m * d, d, m);
    }
    D.pool.barrier();
    split(3 * d / 4, nt, tid, lo, hi);
    matmul8(D.qx, M, Y.qkv, Y.qkv_s, d, 4 * lo, 4 * hi, D.qkv, 3 * d, false);
    D.pool.barrier();
    // rope + KV write, per (row, head)
    split(M * H, nt, tid, lo, hi);
    for (int u = lo; u < hi; ++u) {
      const int m = u / H, h = u % H, pos = D.rpos[m];
      DStream& S = D.st[D.rsid[m]];
      float* q = D.qkv + (size_t)m * 3 * d + h * hd;
      float* k = q + d;
      const float* v = q + 2 * d;
      const float* c = D.rc + (size_t)pos * (hd / 2);
      const float* sn = D.rs + (size_t)pos * (hd / 2);
      const int half = hd / 2;
      for (int i = 0; i < half; ++i) {
        const float q1 = q[i], q2 = q[i + half], k1 = k[i], k2 = k[i + half];
        q[i] = q1 * c[i] - q2 * sn[i];
        q[i + half] = q2 * c[i] + q1 * sn[i];
        k[i] = k1 * c[i] - k2 * sn[i];
        k[i + half] = k2 * c[i] + k1 * sn[i];
      }
      float* Kd = S.K + ((size_t)l * ctx + pos) * d + h * hd;
      float* Vd = S.V + ((size_t)l * ctx + pos) * d + h * hd;
      memcpy(Kd, k, hd * sizeof(float));
      memcpy(Vd, v, hd * sizeof(float));
    }
    D.pool.barrier();
    // attention, per (row, head)
    float* sc = D.sc[tid];
    for (int u = lo; u < hi; ++u) {
      const int m = u / H, h = u % H, pos = D.rpos[m];
      const DStream& S = D.st[D.rsid[m]];
      const float* q = D.qkv + (size_t)m * 3 * d + h * hd;
      const float* Kb = S.K + (size_t)l * ctx * d + h * hd;
      const float* Vb = S.V + (size_t)l * ctx * d + h * hd;
      float mx = -INFINITY;
      for (int t = 0; t <= pos; ++t) {
        const float* kk = Kb + (size_t)t * d;
        __m256 a = _mm256_setzero_ps();
        for (int i = 0; i < hd; i += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_loadu_ps(kk + i), a);
        const float s = hsum(a) * scale;
        sc[t] = s;
        mx = std::max(mx, s);
      }
      float z = 0;
      for (int t = 0; t <= pos; ++t) {
        sc[t] = std::exp(sc[t] - mx);
        z += sc[t];
      }
      const float iz = 1.0f / z;
      float* o = D.att + (size_t)m * d + h * hd;
      for (int i = 0; i < hd; i += 8) {
        __m256 a = _mm256_setzero_ps();
        for (int t = 0; t <= pos; ++t) a = _mm256_fmadd_ps(_mm256_set1_ps(sc[t]), _mm256_loadu_ps(Vb + (size_t)t * d + i), a);
        _mm256_storeu_ps(o + i, _mm256_mul_ps(a, _mm256_set1_ps(iz)));
      }
    }
    D.pool.barrier();
    split(M, nt, tid, lo, hi);
    for (int m = lo; m < hi; ++m) quant(D, D.att + (size_t)m * d, d, m);
    D.pool.barrier();
    split(d / 4, nt, tid, lo, hi);
    matmul8(D.qx, M, Y.o, Y.o_s, d, 4 * lo, 4 * hi, D.x, d, true);
    D.pool.barrier();
    split(M, nt, tid, lo, hi);
    for (int m = lo; m < hi; ++m) {
      rmsnorm(D.x + (size_t)m * d, Y.n2, D.xn + (size_t)m * d, d, D.eps);
      quant(D, D.xn + (size_t)m * d, d, m);
    }
    D.pool.barrier();
    // gate/up interleaved: output pair (2j, 2j+1) = (g_j, u_j) -> act_j = silu(g) * u
    {
      split(F / 2, nt, tid, lo, hi);
      lo *= 2;
      hi *= 2;
      float tmp[2 * 64];
      for (int j0 = lo; j0 < hi; j0 += 64) {
        const int j1 = std::min(hi, j0 + 64);
        for (int m = 0; m < M; ++m) {
          QRows one{D.qx.q + (size_t)m * D.qx.ld, D.qx.a + (size_t)m * D.qx.ld, D.qx.s + m, D.qx.ld};
          matmul8(one, 1, Y.gu, Y.gu_s, d, 2 * j0, 2 * j1, tmp - 2 * j0, 0, false);
          float* a = D.act + (size_t)m * F;
          for (int j = j0; j < j1; ++j) {
            const float g = tmp[2 * (j - j0)], up = tmp[2 * (j - j0) + 1];
            a[j] = g / (1.0f + std::exp(-g)) * up;
          }
        }
      }
    }
    D.pool.barrier();
    split(M, nt, tid, lo, hi);
    for (int m = lo; m < hi; ++m) quant(D, D.act + (size_t)m * F, F, m);
    D.pool.barrier();
    split(d / 4, nt, tid, lo, hi);
    matmul8(D.qx, M, Y.down, Y.down_s, F, 4 * lo, 4 * hi, D.x, d, true);
    D.pool.barrier();
  }
  // final norm + head for the logit rows
  for (int i = tid; i < D.nl; i += nt) {
    rmsnorm(D.x + (size_t)D.lrow[i] * d, D.nf, D.xn + (size_t)i * d, d, D.eps);
    quant(D, D.xn + (size_t)i * d, d, i);
  }
  D.pool.barrier();
  split(D.HV / 4, nt, tid, lo, hi);
  matmul8(D.qx, D.nl, D.head, D.head_s, d, 4 * lo, 4 * hi, D.lg, D.HV, false);
  D.pool.barrier();
}

// ----------------------------------------------------------------- sampling
// Warp the draft logits (head vocabulary) like the target sampler and either
// take the argmax (one-hot proposal) or sample from the warped q. Returns the
// token (vocab id) and its proposal probability; q's support goes to
// qtok/qprob (qn entries, at most qk) when sampling.
struct Warped {
  std::vector<std::pair<float, int>> sv;  // (score, head index)
  std::vector<float> p;
  std::vector<uint8_t> ban;
};

int draft_pick(Draft& D, DStream& S, const int32_t* extra, int nextra, const float* lg, const SampleParams& sp,
               bool stochastic, int qk, Warped& W, int32_t* qtok, float* qprob, int32_t* qn, float* pconf) {
  const int HV = D.HV;
  if (!stochastic) {
    int best = 0;
    for (int i = 1; i < HV; ++i)
      if (lg[i] > lg[best]) best = i;
    // confidence for adaptive k: softmax prob of the argmax at the live temperature
    *pconf = 1.0f;
    if (D.want_conf) {
      const float t = sp.temperature > 0 ? sp.temperature : 1.0f;
      double z = 0;
      for (int i = 0; i < HV; ++i) z += std::exp((lg[i] - lg[best]) / t);
      *pconf = (float)(1.0 / z);
    }
    if (qn) *qn = 0;
    return D.head_ids[best];
  }
  std::vector<float> buf(lg, lg + HV);
  // the token history the target will see at this position: hist + extra
  auto at = [&](int i) -> int32_t { return i < (int)S.hist.size() ? S.hist[i] : extra[i - (int)S.hist.size()]; };
  const int len = (int)S.hist.size() + nextra;
  // penalties over hist + extra
  const float rp = sp.repetition_penalty;
  auto pen = [&](int t, int c) {
    const int hi = D.inv[t];
    if (hi < 0) return;
    float& v = buf[hi];
    if (rp != 1.0f) v = v < 0 ? v * rp : v / rp;
    v -= (float)c * sp.frequency_penalty + sp.presence_penalty;
  };
  if (rp != 1.0f || sp.frequency_penalty != 0.0f || sp.presence_penalty != 0.0f) {
    for (int t : S.uniq) {
      int c = S.cnt[t];
      for (int j = 0; j < nextra; ++j) c += extra[j] == t;
      pen(t, c);
    }
    for (int j = 0; j < nextra; ++j) {
      const int t = extra[j];
      if (S.cnt[t]) continue;
      bool seen = false;
      for (int i = 0; i < j; ++i) seen |= extra[i] == t;
      if (seen) continue;
      int c = 0;
      for (int i = 0; i < nextra; ++i) c += extra[i] == t;
      pen(t, c);
    }
  }
  const int n = sp.no_repeat_ngram;
  if (n == 1) {
    for (int t : S.uniq) if (D.inv[t] >= 0) buf[D.inv[t]] = -INFINITY;
    for (int j = 0; j < nextra; ++j) if (D.inv[extra[j]] >= 0) buf[D.inv[extra[j]]] = -INFINITY;
  } else if (n > 1 && len >= n) {
    int32_t tail[16];
    const int tl = std::min(n - 1, 16);
    for (int j = 0; j < tl; ++j) tail[j] = at(len - tl + j);
    for (int i = 0; i + n <= len; ++i) {
      bool eq = true;
      for (int j = 0; j < tl && eq; ++j) eq = at(i + j) == tail[j];
      if (eq) {
        const int hi = D.inv[at(i + n - 1)];
        if (hi >= 0) buf[hi] = -INFINITY;
      }
    }
  }
  const float temp = sp.temperature > 0 ? sp.temperature : 1.0f;
  auto& sv = W.sv;
  sv.clear();
  for (int i = 0; i < HV; ++i)
    if (buf[i] != -INFINITY && !std::isnan(buf[i])) sv.emplace_back(buf[i] / temp, i);
  if (sv.empty()) {
    *qn = 0;
    *pconf = 0;
    return -1;
  }
  const int k = std::min<int>({sp.top_k > 0 ? sp.top_k : (int)sv.size(), qk, (int)sv.size()});
  std::partial_sort(sv.begin(), sv.begin() + k, sv.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
  sv.resize(k);
  auto& p = W.p;
  p.resize(k);
  double z = 0;
  for (int i = 0; i < k; ++i) {
    p[i] = std::exp(sv[i].first - sv[0].first);
    z += p[i];
  }
  int keep = k;
  if (sp.top_p < 1.0f) {  // smallest prefix (descending) whose mass reaches top_p
    double cum = 0;
    for (int i = 0; i < k; ++i) {
      cum += p[i] / z;
      if (cum >= sp.top_p) { keep = i + 1; break; }
    }
  }
  double zk = 0;
  for (int i = 0; i < keep; ++i) zk += p[i];
  double u = S.rng.uniform() * zk, acc = 0;
  int pick = keep - 1;
  for (int i = 0; i < keep; ++i) {
    acc += p[i];
    if (u < acc) { pick = i; break; }
  }
  for (int i = 0; i < keep; ++i) {
    qtok[i] = D.head_ids[sv[i].second];
    qprob[i] = (float)(p[i] / zk);
  }
  *qn = keep;
  *pconf = (float)(p[0] / zk);
  return D.head_ids[sv[pick].second];
}

// ------------------------------------------------------------------ a round
struct Round {
  Draft* D = nullptr;
  const int32_t* streams = nullptr;
  int n = 0, kmax = 0, qk = 0;
  SampleParams sp{};
  bool stochastic = false;
  float tau = 0;
  int32_t* drafts = nullptr;  // [ns][kmax]
  int32_t* nd = nullptr;      // [ns]
  int32_t* qtok = nullptr;    // [ns][kmax][qk]
  float* qprob = nullptr;
  int32_t* qn = nullptr;      // [ns][kmax]
  int kcap = 0;               // per-stream cap (remaining budget) -- see dr_draft
  const int32_t* caps = nullptr;
  std::vector<int> live;      // streams still drafting
  std::vector<float> conf;    // running product of proposal confidence
  std::vector<Warped> W;
};

// Rows for one forward: every live stream's pending rows. Step 0: the catch-up
// rows (hist[base + nvalid ..]); later steps: the last draft.
void plan_rows(Round& R, int step) {
  Draft& D = *R.D;
  D.rtok.clear();
  D.rsid.clear();
  D.rpos.clear();
  D.lrow.clear();
  for (int s : R.live) {
    DStream& S = D.st[s];
    if (step == 0) {
      const int end = (int)S.hist.size();
      for (int i = S.base + S.nvalid; i < end; ++i) {
        D.rtok.push_back(S.hist[i]);
        D.rsid.push_back(s);
        D.rpos.push_back(i - S.base);
      }
      S.nvalid = end - S.base;
      S.nvalid0 = S.nvalid;
      S.fed = 0;
    } else {
      const int t = R.drafts[(size_t)s * R.kmax + step - 1];
      D.rtok.push_back(t);
      D.rsid.push_back(s);
      D.rpos.push_back(S.nvalid0 + S.fed);
      S.fed++;
    }
    D.lrow.push_back((int)D.rtok.size() - 1);
  }
  D.M = (int)D.rtok.size();
  D.nl = (int)D.lrow.size();
}

void round_body(void* arg, int tid) {
  Round& R = *static_cast<Round*>(arg);
  Draft& D = *R.D;
  for (int step = 0; step < R.kmax; ++step) {
    if (tid == 0) plan_rows(R, step);
    D.pool.barrier();
    if (D.M == 0) break;
    forward(D, tid);
    // sample: stream i of live on thread i % nt
    for (int i = tid; i < (int)R.live.size(); i += D.nt) {
      const int s = R.live[i];
      DStream& S = D.st[s];
      int32_t* dr = R.drafts + (size_t)s * R.kmax;
      const size_t qo = ((size_t)s * R.kmax + step) * R.qk;
      float pc = 0;
      const int tok = draft_pick(D, S, dr, step, D.lg + (size_t)i * D.HV, R.sp, R.stochastic, R.qk, R.W[tid],
                                 R.qtok ? R.qtok + qo : nullptr, R.qprob ? R.qprob + qo : nullptr,
                                 R.qn ? R.qn + (size_t)s * R.kmax + step : nullptr, &pc);
      if (tok < 0) {
        R.conf[s] = -1;  // nothing proposable: stop this stream
        continue;
      }
      dr[step] = tok;
      R.nd[s] = step + 1;
      R.conf[s] *= pc;
    }
    D.pool.barrier();
    if (tid == 0) {
      std::vector<int> still;
      for (int s : R.live) {
        const bool stop = R.conf[s] < R.tau || R.nd[s] >= R.caps[s] || R.nd[s] < step + 1 ||
                          (R.sp.stop_at_eos && R.drafts[(size_t)s * R.kmax + step] == R.sp.eos_id) ||
                          D.st[s].nvalid0 + D.st[s].fed + 1 >= D.ctx;
        if (!stop) still.push_back(s);
      }
      R.live.swap(still);
    }
    D.pool.barrier();
    if (R.live.empty()) break;
  }
}

}  // namespace

extern "C" {

int dr_abi_version() { return BABBLE_DRAFT_ABI; }

// dims: d, layers, heads, ffn, vocab, head_vocab, ctx, keep
void* dr_create(int nthreads, const int32_t* dims, float eps, float rope_theta) {
  Draft* D = new Draft();
  D->d = dims[0];
  D->L = dims[1];
  D->H = dims[2];
  D->F = dims[3];
  D->V = dims[4];
  D->HV = dims[5];
  D->ctx = dims[6];
  D->keep = dims[7];
  D->eps = eps;
  if (D->d % 32 || D->H < 1 || D->d % D->H || (D->d / D->H) % 16 || D->F % 32 || D->HV % 4 || D->HV > D->V ||
      D->ctx < 16 || D->keep < 1 || D->keep >= D->ctx || D->L < 1) {
    delete D;
    return nullptr;
  }
  D->hd = D->d / D->H;
  D->nt = std::max(1, nthreads);
  D->ly.resize(D->L);
  D->inv.assign(D->V, -1);
  const int half = D->hd / 2;
  D->rc = amalloc<float>((size_t)D->ctx * half);
  D->rs = amalloc<float>((size_t)D->ctx * half);
  for (int p = 0; p < D->ctx; ++p)
    for (int i = 0; i < half; ++i) {
      const double inv = 1.0 / std::pow((double)rope_theta, (2.0 * i) / D->hd);
      D->rc[(size_t)p * half + i] = (float)std::cos(p * inv);
      D->rs[(size_t)p * half + i] = (float)std::sin(p * inv);
    }
  for (int t = 0; t < D->nt; ++t) D->sc.push_back(amalloc<float>(D->ctx + 16));
  D->ensure_rows(64);
  D->pool.start(D->nt);
  return D;
}

void dr_destroy(void* p) {
  Draft* D = static_cast<Draft*>(p);
  if (!D) return;
  D->pool.stop();
  delete D;  // (weights/scratch are freed with the process; engines live as long as it)
}

// kind: 0 emb [V][d] (+scale[V]), 1 head [HV][d] (+scale[HV]), 2 head_ids [HV] (int32),
// 3 qkv [3d][d], 4 o [d][d], 5 gu [2F][d] (interleaved g/u rows), 6 down [d][F],
// 7 n1 [d], 8 n2 [d], 9 final norm [d]. Data is copied.
int dr_set(void* p, int kind, int layer, const void* data, const float* scale) {
  Draft* D = static_cast<Draft*>(p);
  const int d = D->d, F = D->F;
  auto cp8 = [](const void* src, size_t n) {
    int8_t* m = amalloc<int8_t>(n);
    memcpy(m, src, n);
    return m;
  };
  auto cpf = [](const float* src, size_t n) {
    float* m = amalloc<float>(n);
    memcpy(m, src, n * sizeof(float));
    return m;
  };
  if (kind >= 3 && kind <= 8 && (layer < 0 || layer >= D->L)) return -1;
  Layer* Y = kind >= 3 && kind <= 8 ? &D->ly[layer] : nullptr;
  switch (kind) {
    case 0: D->emb = cp8(data, (size_t)D->V * d); D->emb_s = cpf(scale, D->V); break;
    case 1: D->head = cp8(data, (size_t)D->HV * d); D->head_s = cpf(scale, D->HV); break;
    case 2: {
      D->head_ids = amalloc<int32_t>(D->HV);
      memcpy(D->head_ids, data, D->HV * sizeof(int32_t));
      for (int i = 0; i < D->HV; ++i) {
        if (D->head_ids[i] < 0 || D->head_ids[i] >= D->V) return -2;
        D->inv[D->head_ids[i]] = i;
      }
      break;
    }
    case 3: Y->qkv = cp8(data, (size_t)3 * d * d); Y->qkv_s = cpf(scale, 3 * d); break;
    case 4: Y->o = cp8(data, (size_t)d * d); Y->o_s = cpf(scale, d); break;
    case 5: Y->gu = cp8(data, (size_t)2 * F * d); Y->gu_s = cpf(scale, 2 * F); break;
    case 6: Y->down = cp8(data, (size_t)d * F); Y->down_s = cpf(scale, d); break;
    case 7: Y->n1 = cpf(static_cast<const float*>(data), d); break;
    case 8: Y->n2 = cpf(static_cast<const float*>(data), d); break;
    case 9: D->nf = cpf(static_cast<const float*>(data), d); break;
    default: return -1;
  }
  return 0;
}

// Start a reply: ns streams, each with history = prompt. Nothing is computed
// yet: the first dr_draft prefills the last `window` prompt tokens (<= 0:
// `keep`). A short window trades a little early acceptance for a cheaper
// first round.
int dr_begin(void* p, int ns, const int32_t* prompt, int T, uint64_t seed, int window) {
  Draft* D = static_cast<Draft*>(p);
  if (ns < 1 || T < 1) return -1;
  if (window <= 0 || window > D->keep) window = D->keep;
  for (int i = 0; i < T; ++i)
    if (prompt[i] < 0 || prompt[i] >= D->V) return -2;
  D->ensure_streams(ns);
  for (int s = 0; s < ns; ++s) {
    DStream& S = D->st[s];
    S.hist.clear();
    S.uniq.clear();
    S.cnt.assign(D->V, 0);
    for (int i = 0; i < T; ++i) S.push(prompt[i]);
    S.base = std::max(0, T - window);
    S.nvalid = 0;
    S.fed = 0;
    S.nvalid0 = 0;
    S.last.clear();
    S.rng.s = seed * 0x2545F4914F6CDD1Dull + (uint64_t)s * 0x9E3779B97F4A7C15ull + 7;
  }
  return 0;
}

// Commit tokens emitted by the target for stream s. KV stays valid for the
// fed drafts that match the emitted prefix.
int dr_push(void* p, int s, const int32_t* toks, int n) {
  Draft* D = static_cast<Draft*>(p);
  if (s < 0 || s >= (int)D->st.size()) return -1;
  DStream& S = D->st[s];
  int match = 0;
  const int fed = S.fed;
  while (match < fed && match < n && match < (int)S.last.size() && S.last[match] == toks[match]) ++match;
  if (S.base + S.nvalid == (int)S.hist.size()) S.nvalid += match;
  for (int i = 0; i < n; ++i) {
    if (toks[i] < 0 || toks[i] >= D->V) return -2;
    S.push(toks[i]);
  }
  S.fed = 0;
  S.last.clear();
  return 0;
}

// Draft up to kmax tokens for each listed stream (caps[s]: per-stream limit,
// e.g. the remaining token budget). drafts [ns][kmax], nd [ns]; with
// stochastic != 0 (and !sp->greedy) also q: qtok/qprob [ns][kmax][qk], qn [ns][kmax].
int dr_draft(void* p, const int32_t* streams, int n, const int32_t* caps, int kmax, const SampleParams* sp, int stochastic,
             float tau, int qk, int32_t* drafts, int32_t* nd, int32_t* qtok, float* qprob, int32_t* qn) {
  Draft* D = static_cast<Draft*>(p);
  if (n < 0 || kmax < 1 || kmax > 64) return -1;
  Round R;
  R.D = D;
  R.kmax = kmax;
  R.qk = std::max(1, qk);
  R.sp = *sp;
  R.stochastic = stochastic && !sp->greedy && qtok && qprob && qn;
  R.tau = tau;
  R.drafts = drafts;
  R.nd = nd;
  R.qtok = R.stochastic ? qtok : nullptr;
  R.qprob = R.stochastic ? qprob : nullptr;
  R.qn = R.stochastic ? qn : nullptr;
  R.caps = caps;
  R.conf.assign(D->st.size(), 1.0f);
  R.W.resize(D->nt);
  D->want_conf = tau > 0;
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    const int s = streams[i];
    if (s < 0 || s >= (int)D->st.size()) return -2;
    nd[s] = 0;
    if (R.stochastic)
      for (int j = 0; j < kmax; ++j) qn[(size_t)s * kmax + j] = 0;
    if (caps[s] < 1) continue;
    DStream& S = D->st[s];
    // slide the window when this round could run past the KV capacity
    const int end = (int)S.hist.size();
    if (end - S.base + kmax + 1 > D->ctx) {
      S.base = std::max(0, end - D->keep);
      S.nvalid = 0;
    }
    rows += end - S.base - S.nvalid;
    R.live.push_back(s);
  }
  if (R.live.empty()) return 0;
  D->ensure_rows(std::max(rows, (int)R.live.size()));
  D->ensure_streams((int)D->st.size());
  D->pool.run(round_body, &R);
  for (int i = 0; i < n; ++i) {
    DStream& S = D->st[streams[i]];
    S.last.assign(drafts + (size_t)streams[i] * kmax, drafts + (size_t)streams[i] * kmax + nd[streams[i]]);
  }
  return 0;
}

// Test probe: logits (head vocabulary, [T][HV]) of a plain forward over ids
// at positions 0..T-1 (stream 0's cache is used and left dirty).
int dr_forward(void* p, const int32_t* ids, int T, float* out) {
  Draft* D = static_cast<Draft*>(p);
  if (T < 1 || T > D->ctx) return -1;
  D->ensure_streams(std::max<int>(1, D->st.size()));
  D->ensure_rows(T);
  if (D->ns_cap < T) {
    free(D->lg);
    D->ns_cap = T;
    D->lg = amalloc<float>((size_t)T * D->HV);
  }
  D->rtok.assign(ids, ids + T);
  D->rsid.assign(T, 0);
  D->rpos.resize(T);
  D->lrow.resize(T);
  for (int i = 0; i < T; ++i) D->rpos[i] = D->lrow[i] = i;
  D->M = D->nl = T;
  struct A { Draft* D; } a{D};
  D->pool.run([](void* x, int tid) { forward(*static_cast<A*>(x)->D, tid); }, &a);
  memcpy(out, D->lg, (size_t)T * D->HV * sizeof(float));
  return 0;
}

}  // extern "C"
