// sslcore: C++17 / OpenMP numerical kernels behind a plain C ABI (loaded with ctypes).
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#define API extern "C" __declspec(dllexport)

// ---------------------------------------------------------------------------
// 0D closed-loop circulation. Units: mmHg, mL, s. Compartments:
// 0 RA, 1 LA, 2 subpulmonary ventricle, 3 subaortic ventricle,
// 4 systemic arteries, 5 systemic veins, 6 pulmonary arteries, 7 pulmonary veins
// ---------------------------------------------------------------------------
enum Par { HR, SBV, E1, V01, A1, B1, E2, V02, A2, B2, EAMAX, EAMIN, VA0, RS, CSA, CSV, RSV,
           RP, CPA, CPV, RPV, RAV, ROUT, PVAREA, AOAREA, ASD, VSD, XTALK, SINGLE, NPAR };
enum { NC = 8, NQ = 10, NSER = 1 + 8 + 8 + NQ, NSUM = 34 };
static const double PI = 3.14159265358979323846;

static double activation(double t, double tc) {
    if (t < tc) return 0.5 * (1 - std::cos(PI * t / tc));
    if (t < 1.5 * tc) return 0.5 * (1 + std::cos(2 * PI * (t - tc) / tc));
    return 0;
}
// dP = R Q + B Q^2 with Bernoulli loss B = 4e-4 / area^2 (area in cm^2).
static double orifice(double dp, double r, double area) {
    if (area <= 0) return 0;
    double b = 4e-4 / (area * area), a = std::fabs(dp);
    double q = 2 * a / (r + std::sqrt(r * r + 4 * b * a));
    return dp < 0 ? -q : q;
}

static void circ_eval(const double* p, double t, const double* V, double* P, double* Q) {
    double T = 60 / p[HR], ev = activation(t, 0.3 * std::sqrt(T));
    double ta = t + 0.15 * T; if (ta >= T) ta -= T;
    double ea = p[EAMIN] + (p[EAMAX] - p[EAMIN]) * activation(ta, 0.1 * T);
    P[0] = ea * (V[0] - p[VA0]);
    P[1] = ea * (V[1] - p[VA0]);
    auto vent = [&](double v, int o) {
        double x = v - p[o + 1];
        return ev * p[o] * x + (1 - ev) * p[o + 2] * (std::exp(p[o + 3] * x) - 1);
    };
    double f2 = vent(V[3], E2);
    bool single = p[SINGLE] > 0.5;
    if (single) { P[2] = P[3] = f2; }
    else {
        double f1 = vent(V[2], E1);
        P[2] = f1 + p[XTALK] * f2;   // linear pressure cross-talk across the septum
        P[3] = f2 + p[XTALK] * f1;
    }
    P[4] = V[4] / p[CSA]; P[5] = V[5] / p[CSV]; P[6] = V[6] / p[CPA]; P[7] = V[7] / p[CPV];
    auto pos = [](double x) { return x > 0 ? x : 0.0; };
    Q[0] = (P[5] - P[0]) / p[RSV];
    Q[1] = pos(P[0] - P[2]) / p[RAV];
    Q[2] = orifice(pos(P[2] - P[6]), p[ROUT], p[PVAREA]);
    Q[3] = (P[6] - P[7]) / p[RP];
    Q[4] = (P[7] - P[1]) / p[RPV];
    Q[5] = pos(P[1] - P[3]) / p[RAV];
    Q[6] = orifice(pos(P[3] - P[4]), p[ROUT], p[AOAREA]);
    Q[7] = (P[4] - P[5]) / p[RS];
    Q[8] = orifice(P[1] - P[0], 0.01, p[ASD]);                 // LA -> RA
    Q[9] = single ? 0 : orifice(P[3] - P[2], 0.01, p[VSD]);    // V2 -> V1
}
static void circ_rhs(const double* p, double t, const double* V, double* d) {
    double P[NC], Q[NQ];
    circ_eval(p, t, V, P, Q);
    d[0] = Q[0] - Q[1] + Q[8];
    d[1] = Q[4] - Q[5] - Q[8];
    if (p[SINGLE] > 0.5) { d[2] = 0; d[3] = Q[1] + Q[5] - Q[2] - Q[6]; }
    else { d[2] = Q[1] - Q[2] + Q[9]; d[3] = Q[5] - Q[6] - Q[9]; }
    d[4] = Q[6] - Q[7]; d[5] = Q[7] - Q[0]; d[6] = Q[2] - Q[3]; d[7] = Q[3] - Q[4];
}

// Integrates to a periodic state (or maxbeats). series: steps x NSER or null. sum: NSUM.
API int circ_run(const double* p, int maxbeats, int steps, double* series, double* sum) {
    double T = 60 / p[HR], h = T / steps, V[NC], V0[NC];
    bool single = p[SINGLE] > 0.5;
    const double frac[NC] = {0, 0, 0, 0, 0.18, 0.62, 0.06, 0.14};
    V[0] = V[1] = p[VA0] + 15; V[2] = single ? 0 : p[V01] + 60; V[3] = p[V02] + 60;
    double rest = p[SBV] - V[0] - V[1] - V[2] - V[3];
    for (int i = 4; i < NC; ++i) V[i] = rest * frac[i];
    double total0 = 0; for (double v : V) total0 += v;
    auto step = [&](double t) {
        double k1[NC], k2[NC], k3[NC], k4[NC], W[NC];
        circ_rhs(p, t, V, k1);
        for (int i = 0; i < NC; ++i) W[i] = V[i] + 0.5 * h * k1[i];
        circ_rhs(p, t + 0.5 * h, W, k2);
        for (int i = 0; i < NC; ++i) W[i] = V[i] + 0.5 * h * k2[i];
        circ_rhs(p, t + 0.5 * h, W, k3);
        for (int i = 0; i < NC; ++i) W[i] = V[i] + h * k3[i];
        circ_rhs(p, t + h >= T ? 0.0 : t + h, W, k4);
        for (int i = 0; i < NC; ++i) V[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    };
    double per = 1e9; int beat = 0;
    for (; beat < maxbeats && per > 1e-3; ++beat) {
        std::memcpy(V0, V, sizeof V);
        for (int s = 0; s < steps; ++s) step(s * h);
        per = 0; for (int i = 0; i < NC; ++i) per = std::fmax(per, std::fabs(V[i] - V0[i]));
        if (!(per < 1e8)) return 1; // diverged
    }
    double* m = sum;
    for (int i = 0; i < NSUM; ++i) m[i] = 0;
    double hi[NC], lo[NC], vhi[NC], vlo[NC], gradT = 0;
    for (int i = 0; i < NC; ++i) { hi[i] = vhi[i] = -1e30; lo[i] = vlo[i] = 1e30; }
    for (int s = 0; s < steps; ++s) {
        double P[NC], Q[NQ];
        circ_eval(p, s * h, V, P, Q);
        for (int i = 0; i < NQ; ++i) m[i] += Q[i] / steps;
        m[10] += std::fmax(Q[8], 0) / steps; m[11] += std::fmax(-Q[8], 0) / steps;
        m[12] += std::fmax(Q[9], 0) / steps; m[13] += std::fmax(-Q[9], 0) / steps;
        for (int i = 0; i < NC; ++i) {
            hi[i] = std::fmax(hi[i], P[i]); lo[i] = std::fmin(lo[i], P[i]);
            vhi[i] = std::fmax(vhi[i], V[i]); vlo[i] = std::fmin(vlo[i], V[i]);
        }
        m[16] += P[4] / steps; m[19] += P[6] / steps; m[26] += P[0] / steps; m[27] += P[1] / steps;
        if (Q[2] > 0) { m[28] = std::fmax(m[28], P[2] - P[6]); m[29] += P[2] - P[6]; gradT += 1; }
        if (series) {
            double* r = series + size_t(s) * NSER;
            *r++ = s * h;
            for (double x : P) *r++ = x;
            for (double x : V) *r++ = x;
            for (double x : Q) *r++ = x;
        }
        step(s * h);
    }
    m[14] = hi[4]; m[15] = lo[4]; m[17] = hi[6]; m[18] = lo[6]; m[20] = hi[2]; m[21] = hi[3];
    m[22] = vhi[2]; m[23] = vlo[2]; m[24] = vhi[3]; m[25] = vlo[3];
    if (gradT > 0) m[29] /= gradT;
    double total = 0; for (double v : V) total += v;
    m[30] = std::fabs(total - total0) / total0; m[31] = per; m[32] = beat;
    return 0;
}

API int circ_ensemble(int n, const double* P, int maxbeats, int steps, double* out, int threads) {
    int bad = 0;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(+ : bad)
    for (int i = 0; i < n; ++i)
        if (circ_run(P + size_t(i) * NPAR, maxbeats, steps, nullptr, out + size_t(i) * NSUM)) {
            for (int k = 0; k < NSUM; ++k) out[size_t(i) * NSUM + k] = NAN;
            ++bad;
        }
    return bad;
}

// ---------------------------------------------------------------------------
// Jacobi-preconditioned conjugate gradient on a CSR matrix. Returns iterations.
// ---------------------------------------------------------------------------
API int cg_csr(int n, const int* ptr, const int* col, const double* val, const double* b, double* x,
               double tol, int maxit, int threads, double* relres) {
    std::vector<double> r(n), z(n), p(n), q(n), d(n);
    double rz = 0, bb = 0, rr = 0; int it = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : rz, bb, rr)
    for (int i = 0; i < n; ++i) {
        double s = 0, dg = 1;
        for (int k = ptr[i]; k < ptr[i + 1]; ++k) { s += val[k] * x[col[k]]; if (col[k] == i) dg = val[k]; }
        r[i] = b[i] - s; d[i] = 1 / dg; z[i] = d[i] * r[i]; p[i] = z[i];
        rz += r[i] * z[i]; bb += b[i] * b[i]; rr += r[i] * r[i];
    }
    if (bb == 0) bb = 1;
    while (it < maxit && rr > tol * tol * bb) {
        double pq = 0, rzn = 0; rr = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : pq)
        for (int i = 0; i < n; ++i) {
            double s = 0;
            for (int k = ptr[i]; k < ptr[i + 1]; ++k) s += val[k] * p[col[k]];
            q[i] = s; pq += p[i] * s;
        }
        double a = rz / pq;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : rzn, rr)
        for (int i = 0; i < n; ++i) {
            x[i] += a * p[i]; r[i] -= a * q[i]; z[i] = d[i] * r[i];
            rzn += r[i] * z[i]; rr += r[i] * r[i];
        }
        double be = rzn / rz; rz = rzn;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < n; ++i) p[i] = z[i] + be * p[i];
        ++it;
    }
    *relres = std::sqrt(rr / bb);
    return it;
}

// ---------------------------------------------------------------------------
// Monte Carlo: points inside the unit d-ball, Philox4x32-10 (counter based, so the
// OpenCL version draws exactly the same points).
// ---------------------------------------------------------------------------
static inline void philox(uint32_t c[4], uint32_t k0, uint32_t k1) {
    for (int r = 0; r < 10; ++r) {
        uint64_t a = uint64_t(0xD2511F53u) * c[0], b = uint64_t(0xCD9E8D57u) * c[2];
        uint32_t n0 = uint32_t(b >> 32) ^ c[1] ^ k0, n2 = uint32_t(a >> 32) ^ c[3] ^ k1;
        c[1] = uint32_t(b); c[3] = uint32_t(a); c[0] = n0; c[2] = n2;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
}
API int64_t mc_ball(int d, int64_t start, int64_t n, uint32_t seed, int threads) {
    int64_t hits = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : hits)
    for (int64_t i = start; i < start + n; ++i) {
        float s = 0;
        for (int j = 0; j < d; j += 4) {
            uint32_t c[4] = {uint32_t(i), uint32_t(uint64_t(i) >> 32), uint32_t(j), 0};
            philox(c, seed, 0);
            for (int k = 0; k < 4 && j + k < d; ++k) {
                float u = float(c[k] >> 8) * (1.0f / 16777216.0f);
                s += u * u;
            }
        }
        hits += s < 1.0f;
    }
    return hits;
}

// ---------------------------------------------------------------------------
// Lattice Boltzmann, two-relaxation-time collision (magic 3/16), incompressible
// equilibrium, distributions stored as f - w. Mask: 0 fluid, 1 wall, 2 moving wall.
// Periodic on every side that is not closed by walls. `steps` must be even.
// ---------------------------------------------------------------------------
static const int C9[9][3] = {{0,0,0},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{1,1,0},{-1,-1,0},{1,-1,0},{-1,1,0}};
static const double W9[9] = {4/9.,1/9.,1/9.,1/9.,1/9.,1/36.,1/36.,1/36.,1/36.};
static const int C19[19][3] = {{0,0,0},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1},
    {1,1,0},{-1,-1,0},{1,-1,0},{-1,1,0},{1,0,1},{-1,0,-1},{1,0,-1},{-1,0,1},{0,1,1},{0,-1,-1},{0,1,-1},{0,-1,1}};
static const double W19[19] = {1/3.,1/18.,1/18.,1/18.,1/18.,1/18.,1/18.,
    1/36.,1/36.,1/36.,1/36.,1/36.,1/36.,1/36.,1/36.,1/36.,1/36.,1/36.,1/36.};

// Work of one thread. A separate function because MSVC cannot vectorize loops that use variables
// shared by an enclosing OpenMP region (vectorizer message 501); this made the solver several times slower.
template <class T, int Q>
static void lbm_thread(const int nx, const int ny, const int nz, const uint8_t* m, T* f, T* g, const T wp, const T wm,
                       const T Fx, const T Fy, const T Fz, const double* Uw, const int steps, const uint8_t* solid, const uint8_t* pure) {
    const int(*C)[3] = Q == 9 ? C9 : C19;
    const double* W = Q == 9 ? W9 : W19;
    const int64_t N = int64_t(nx) * ny * nz;
    const int rows = ny * nz;
        std::vector<T> bufv(size_t(Q + 5) * nx);
        T* buf = bufv.data();
        T *__restrict rho = buf + size_t(Q) * nx, *__restrict ux = rho + nx, *__restrict uy = ux + nx,
          *__restrict uz = uy + nx, *__restrict usq = uz + nx;
        const T *src = f; T* dst = g;
        for (int st = 0; st < steps; ++st) {
#pragma omp for schedule(static)
            for (int r = 0; r < rows; ++r) {
                const int y = r % ny, z = r / ny;
                const int64_t base = int64_t(r) * nx;
                for (int q = 0; q < Q; ++q) {
                    const int cx = C[q][0], sy = (y - C[q][1] + ny) % ny, sz = (z - C[q][2] + nz) % nz;
                    const int64_t sb = (int64_t(sz) * ny + sy) * nx;
                    const T* s = src + q * N + sb;
                    T* b = buf + size_t(q) * nx;
                    if (cx == 0) std::memcpy(b, s, nx * sizeof(T));
                    else if (cx == 1) { std::memcpy(b + 1, s, (nx - 1) * sizeof(T)); b[0] = s[nx - 1]; }
                    else { std::memcpy(b, s + 1, (nx - 1) * sizeof(T)); b[nx - 1] = s[0]; }
                    if (!pure[r] && q) {
                        const int o = q & 1 ? q + 1 : q - 1;
                        const T* own = src + o * N + base;
                        const uint8_t* ms = m + sb;
                        const T lid = T(6 * W[q] * (cx * Uw[0] + C[q][1] * Uw[1] + C[q][2] * Uw[2]));
                        for (int x = 0; x < nx; ++x) {
                            int xs = x - cx; if (xs < 0) xs += nx; else if (xs >= nx) xs -= nx;
                            if (ms[xs]) b[x] = own[x] + (ms[xs] == 2 ? lid : T(0));
                        }
                    }
                }
#pragma loop(ivdep)
                for (int x = 0; x < nx; ++x) { rho[x] = buf[x]; ux[x] = uy[x] = uz[x] = 0; }
                for (int q = 1; q < Q; ++q) {
                    const T* __restrict b = buf + size_t(q) * nx;
                    const T a = T(C[q][0]), c = T(C[q][1]), e = T(C[q][2]);
#pragma loop(ivdep)
                    for (int x = 0; x < nx; ++x) { rho[x] += b[x]; ux[x] += a * b[x]; uy[x] += c * b[x]; uz[x] += e * b[x]; }
                }
#pragma loop(ivdep)
                for (int x = 0; x < nx; ++x) {
                    ux[x] += T(0.5) * Fx; uy[x] += T(0.5) * Fy; uz[x] += T(0.5) * Fz;
                    usq[x] = ux[x] * ux[x] + uy[x] * uy[x] + uz[x] * uz[x];
                }
                const T kp = 1 - T(0.5) * wp, km = 1 - T(0.5) * wm;
                {
                    T* __restrict d = dst + base; const T w = T(W[0]);
#pragma loop(ivdep)
                    for (int x = 0; x < nx; ++x)
                        d[x] = buf[x] - wp * (buf[x] - w * (rho[x] - T(1.5) * usq[x]))
                             - kp * w * 3 * (ux[x] * Fx + uy[x] * Fy + uz[x] * Fz);
                }
                for (int q = 1; q < Q; q += 2) {
                    const T *__restrict a = buf + size_t(q) * nx, *__restrict b = a + nx;
                    T *__restrict da = dst + q * N + base, *__restrict db = da + N;
                    const T w = T(W[q]), cx = T(C[q][0]), cy = T(C[q][1]), cz = T(C[q][2]);
                    const T cF = cx * Fx + cy * Fy + cz * Fz;
#pragma loop(ivdep)
                    for (int x = 0; x < nx; ++x) {
                        const T cu = cx * ux[x] + cy * uy[x] + cz * uz[x];
                        const T uF = ux[x] * Fx + uy[x] * Fy + uz[x] * Fz;
                        const T P = wp * (T(0.5) * (a[x] + b[x]) - w * (rho[x] + T(4.5) * cu * cu - T(1.5) * usq[x]))
                                  - kp * w * (9 * cu * cF - 3 * uF);
                        const T M = wm * (T(0.5) * (a[x] - b[x]) - w * 3 * cu) - km * w * 3 * cF;
                        da[x] = a[x] - P - M; db[x] = b[x] - P + M;
                    }
                }
                if (solid[r])
                    for (int x = 0; x < nx; ++x)
                        if (m[base + x]) for (int q = 0; q < Q; ++q) dst[q * N + base + x] = 0;
            }
            T* t = const_cast<T*>(src); src = dst; dst = t;
        }
}

template <class T, int Q>
static void lbm(int nx, int ny, int nz, const uint8_t* m, T* f, T* g, double tau,
                const double* Fd, const double* Uw, int steps, int threads) {
    const int rows = ny * nz;
    const double wpD = 1 / tau, wmD = 1 / (0.5 + (3.0 / 16) / (tau - 0.5));
    const T wp = T(wpD), wm = T(wmD), Fx = T(Fd[0]), Fy = T(Fd[1]), Fz = T(Fd[2]);
    std::vector<uint8_t> solid(rows), pure(rows);
    for (int r = 0; r < rows; ++r) for (int x = 0; x < nx; ++x) solid[r] |= m[int64_t(r) * nx + x];
    for (int r = 0; r < rows; ++r) {
        int s = 0;
        for (int a = -1; a <= 1; ++a) for (int b = -1; b <= 1; ++b)
            s |= solid[((r / ny + a + nz) % nz) * ny + (r % ny + b + ny) % ny];
        pure[r] = !s;
    }
#pragma omp parallel num_threads(threads)
    lbm_thread<T, Q>(nx, ny, nz, m, f, g, wp, wm, Fx, Fy, Fz, Uw, steps, solid.data(), pure.data());
}
#define LBM_ARGS(T) int nx, int ny, int nz, const uint8_t *m, T *f, T *g, double tau, const double *F, const double *Uw, int steps, int threads
API void lbm_d2q9_f64(LBM_ARGS(double)) { lbm<double, 9>(nx, ny, nz, m, f, g, tau, F, Uw, steps, threads); }
API void lbm_d2q9_f32(LBM_ARGS(float)) { lbm<float, 9>(nx, ny, nz, m, f, g, tau, F, Uw, steps, threads); }
API void lbm_d3q19_f64(LBM_ARGS(double)) { lbm<double, 19>(nx, ny, nz, m, f, g, tau, F, Uw, steps, threads); }
API void lbm_d3q19_f32(LBM_ARGS(float)) { lbm<float, 19>(nx, ny, nz, m, f, g, tau, F, Uw, steps, threads); }

// Benchmark kernels
API double fma_flops(double seconds, int threads) {
    double total = 0, sink = 0, t0 = omp_get_wtime();
#pragma omp parallel num_threads(threads) reduction(+ : total, sink)
    {
        __m256d a[10], m = _mm256_set1_pd(0.999999), c = _mm256_set1_pd(1e-6);
        for (int i = 0; i < 10; ++i) a[i] = _mm256_set1_pd(1.0 + i);
        __m256d a0=a[0],a1=a[1],a2=a[2],a3=a[3],a4=a[4],a5=a[5],a6=a[6],a7=a[7],a8=a[8],a9=a[9];
        while (omp_get_wtime() - t0 < seconds) {
            for (int k = 0; k < 1000000; ++k) {
                a0=_mm256_fmadd_pd(a0,m,c); a1=_mm256_fmadd_pd(a1,m,c); a2=_mm256_fmadd_pd(a2,m,c);
                a3=_mm256_fmadd_pd(a3,m,c); a4=_mm256_fmadd_pd(a4,m,c); a5=_mm256_fmadd_pd(a5,m,c);
                a6=_mm256_fmadd_pd(a6,m,c); a7=_mm256_fmadd_pd(a7,m,c); a8=_mm256_fmadd_pd(a8,m,c);
                a9=_mm256_fmadd_pd(a9,m,c);
            }
            total += 1000000.0 * 10 * 8;
        }
        __m256d s = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(a0,a1),_mm256_add_pd(a2,a3)),
                    _mm256_add_pd(_mm256_add_pd(a4,a5),_mm256_add_pd(_mm256_add_pd(a6,a7),_mm256_add_pd(a8,a9))));
        alignas(32) double t[4]; _mm256_store_pd(t, s); sink += t[0] + t[3];
    }
    double r = total / (omp_get_wtime() - t0);
    return sink == 12345.678 ? 0 : r;
}
API double triad_bytes(int threads) {
    const int64_t n = 16 << 20;
    std::vector<double> a(n), b(n, 1.0), c(n, 2.0);
    double *pa = a.data(), *pb = b.data(), *pc = c.data(), best = 1e30;
    for (int r = 0; r < 8; ++r) {
        double t = omp_get_wtime();
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t i = 0; i < n; ++i) pa[i] = pb[i] + 3.0 * pc[i];
        best = std::fmin(best, omp_get_wtime() - t);
    }
    return pa[n / 2] == 7.0 ? 24.0 * n / best : -1;
}
