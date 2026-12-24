// SSL phase-1 hardware benchmark. Every number printed is measured at run time.
// Build: bench\build.cmd   Run: bench\hwbench.exe [sustained_seconds]
#include <windows.h>
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static double now() { return omp_get_wtime(); }

#define REP10(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9)

// Returns flops executed; 10 independent FMA chains, 2 flops per lane.
static double fma256(int64_t n, double& sink) {
    __m256d m = _mm256_set1_pd(0.999999), c = _mm256_set1_pd(1e-6);
#define D(i) __m256d a##i = _mm256_set1_pd(1.0 + i);
    REP10(D)
#undef D
    for (int64_t k = 0; k < n; ++k) {
#define F(i) a##i = _mm256_fmadd_pd(a##i, m, c);
        REP10(F)
#undef F
    }
    __m256d s = _mm256_setzero_pd();
#define S(i) s = _mm256_add_pd(s, a##i);
    REP10(S)
#undef S
    alignas(32) double t[4]; _mm256_store_pd(t, s);
    sink += t[0] + t[3];
    return double(n) * 10 * 4 * 2;
}

static double fma512(int64_t n, double& sink) {
    __m512d m = _mm512_set1_pd(0.999999), c = _mm512_set1_pd(1e-6);
#define D(i) __m512d a##i = _mm512_set1_pd(1.0 + i);
    REP10(D)
#undef D
    for (int64_t k = 0; k < n; ++k) {
#define F(i) a##i = _mm512_fmadd_pd(a##i, m, c);
        REP10(F)
#undef F
    }
    __m512d s = _mm512_setzero_pd();
#define S(i) s = _mm512_add_pd(s, a##i);
    REP10(S)
#undef S
    sink += _mm512_reduce_add_pd(s);
    return double(n) * 10 * 8 * 2;
}

static double g_sink = 0;

template <class Fn> static double gflops(Fn fn, int threads, double seconds) {
    double total = 0, sink = 0, t0 = now();
#pragma omp parallel num_threads(threads) reduction(+ : total, sink)
    {
        while (now() - t0 < seconds) total += fn(2000000, sink);
    }
    double dt = now() - t0;
    g_sink += sink;
    return total / dt / 1e9;
}

static double triad(int threads) {
    const int64_t n = 16 * 1024 * 1024; // 3 x 128 MB, far above the 12 MB L3
    std::vector<double> a(n, 0.0), b(n, 1.0), c(n, 2.0);
    double *pa = a.data(), *pb = b.data(), *pc = c.data(), best = 1e30;
    for (int r = 0; r < 8; ++r) {
        double t = now();
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t i = 0; i < n; ++i) pa[i] = pb[i] + 3.0 * pc[i];
        best = std::min(best, now() - t);
    }
    if (pa[n / 2] != 7.0) { printf("TRIAD CHECK FAILED\n"); exit(1); }
    return 24.0 * n / best / 1e9;
}

// 3D 7-point Jacobi, the kernel class behind CFD pressure solves. MLUP/s.
static double jacobi(int N, int threads, std::vector<double>& out) {
    const int64_t s1 = N, s2 = int64_t(N) * N;
    std::vector<double> u(s2 * N), v;
    for (int64_t i = 0; i < s2 * N; ++i) u[i] = double((i * 7919) % 1000) / 1000.0;
    v = u;
    double *p = u.data(), *q = v.data(), best = 1e30;
    for (int it = 0; it < 10; ++it) {
        double t = now();
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int k = 1; k < N - 1; ++k)
            for (int j = 1; j < N - 1; ++j) {
                const double* c = p + k * s2 + j * s1;
                double* d = q + k * s2 + j * s1;
                for (int i = 1; i < N - 1; ++i)
                    d[i] = (c[i - 1] + c[i + 1] + c[i - s1] + c[i + s1] + c[i - s2] + c[i + s2]) * (1.0 / 6.0);
            }
        best = std::min(best, now() - t);
        std::swap(p, q);
    }
    out.assign(p, p + s2 * N);
    return std::pow(double(N - 2), 3) / best / 1e6;
}

// ---- OpenCL loaded at run time, so no SDK is needed ----
typedef void* H;
typedef int32_t cl_int;
#define CLF(ret, name, ...) typedef ret(__stdcall* name##_t)(__VA_ARGS__); static name##_t name;
CLF(cl_int, clGetPlatformIDs, uint32_t, H*, uint32_t*)
CLF(cl_int, clGetDeviceIDs, H, uint64_t, uint32_t, H*, uint32_t*)
CLF(cl_int, clGetDeviceInfo, H, uint32_t, size_t, void*, size_t*)
CLF(H, clCreateContext, const intptr_t*, uint32_t, const H*, void*, void*, cl_int*)
CLF(H, clCreateCommandQueue, H, H, uint64_t, cl_int*)
CLF(H, clCreateProgramWithSource, H, uint32_t, const char**, const size_t*, cl_int*)
CLF(cl_int, clBuildProgram, H, uint32_t, const H*, const char*, void*, void*)
CLF(H, clCreateKernel, H, const char*, cl_int*)
CLF(H, clCreateBuffer, H, uint64_t, size_t, void*, cl_int*)
CLF(cl_int, clSetKernelArg, H, uint32_t, size_t, const void*)
CLF(cl_int, clEnqueueNDRangeKernel, H, H, uint32_t, const size_t*, const size_t*, const size_t*, uint32_t, const H*, H*)
CLF(cl_int, clEnqueueReadBuffer, H, H, uint32_t, size_t, size_t, void*, uint32_t, const H*, H*)
CLF(cl_int, clFinish, H)

static const char* SRC =
"__kernel void peak(__global float* o, float y){ float4 a=(float4)(get_global_id(0)*1e-6f),b=a+1,c=a+2,d=a+3; float4 m=(float4)(y);\n"
" for(int i=0;i<256;i++){a=mad(a,m,b);b=mad(b,m,c);c=mad(c,m,d);d=mad(d,m,a);} o[get_global_id(0)]=dot(a+b+c+d,(float4)(1.0f)); }\n"
"__kernel void triad(__global float* a,__global const float* b,__global const float* c){ size_t i=get_global_id(0); vstore4(vload4(i,b)+3.0f*vload4(i,c),i,a);}\n"
"__kernel void fill(__global float* b,__global float* c){ size_t i=get_global_id(0); b[i]=1.0f; c[i]=2.0f; }\n";

static void ck(cl_int e, const char* w) { if (e) { printf("opencl_error=%s:%d\n", w, e); fflush(stdout); exit(2); } }

static void gpu() {
    HMODULE m = LoadLibraryA("OpenCL.dll");
    if (!m) { printf("opencl=unavailable\n"); return; }
#define L(n) n = (n##_t)GetProcAddress(m, #n);
    L(clGetPlatformIDs) L(clGetDeviceIDs) L(clGetDeviceInfo) L(clCreateContext) L(clCreateCommandQueue)
    L(clCreateProgramWithSource) L(clBuildProgram) L(clCreateKernel) L(clCreateBuffer) L(clSetKernelArg)
    L(clEnqueueNDRangeKernel) L(clEnqueueReadBuffer) L(clFinish)
    H pl[8]; uint32_t np = 0; H dev = nullptr;
    if (clGetPlatformIDs(8, pl, &np)) np = 0;
    for (uint32_t i = 0; i < std::min(np, 8u) && !dev; ++i) clGetDeviceIDs(pl[i], 4 /*GPU*/, 1, &dev, nullptr);
    if (!dev) { printf("opencl_gpu=none\n"); return; }
    auto str = [&](uint32_t k) { size_t n = 0; clGetDeviceInfo(dev, k, 0, nullptr, &n); std::string s(n, 0); clGetDeviceInfo(dev, k, n, &s[0], nullptr); return s; };
    uint64_t mem = 0, alloc = 0; uint32_t cu = 0, mhz = 0;
    clGetDeviceInfo(dev, 0x101F, 8, &mem, nullptr); clGetDeviceInfo(dev, 0x1010, 8, &alloc, nullptr);
    clGetDeviceInfo(dev, 0x1002, 4, &cu, nullptr); clGetDeviceInfo(dev, 0x100C, 4, &mhz, nullptr);
    std::string ext = str(0x1030);
    printf("gpu_name=%s\ngpu_cl=%s\ngpu_eu=%u\ngpu_mhz=%u\ngpu_shared_mem_mb=%llu\ngpu_max_alloc_mb=%llu\ngpu_fp64=%d\ngpu_fp16=%d\n",
        str(0x102B).c_str(), str(0x102F).c_str(), cu, mhz, mem >> 20, alloc >> 20,
        ext.find("cl_khr_fp64") != std::string::npos, ext.find("cl_khr_fp16") != std::string::npos);
    cl_int e = 0;
    H ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); ck(e, "ctx");
    H q = clCreateCommandQueue(ctx, dev, 0, &e); ck(e, "queue");
    H pr = clCreateProgramWithSource(ctx, 1, &SRC, nullptr, &e); ck(e, "src");
    ck(clBuildProgram(pr, 1, &dev, "", nullptr, nullptr), "build");
    const size_t n = 1u << 20, tn = 32u << 20, tn4 = tn / 4;
    H o = clCreateBuffer(ctx, 1, n * 4, nullptr, &e); ck(e, "buf");
    H kp = clCreateKernel(pr, "peak", &e); ck(e, "kernel");
    float y = 0.5f;
    ck(clSetKernelArg(kp, 0, sizeof(H), &o), "arg"); ck(clSetKernelArg(kp, 1, 4, &y), "arg");
    auto best = [&](H k, size_t g, int reps) { double b = 1e30; for (int r = 0; r < reps; ++r) { double t = now(); ck(clEnqueueNDRangeKernel(q, k, 1, nullptr, &g, nullptr, 0, nullptr, nullptr), "run"); ck(clFinish(q), "finish"); b = std::min(b, now() - t); } return b; };
    printf("gpu_peak_sp_gflops=%.1f\n", double(n) * 256 * 4 * 4 * 2 / best(kp, n, 30) / 1e9);
    H A = clCreateBuffer(ctx, 1, tn * 4, nullptr, &e); ck(e, "A");
    H B = clCreateBuffer(ctx, 1, tn * 4, nullptr, &e); ck(e, "B");
    H C = clCreateBuffer(ctx, 1, tn * 4, nullptr, &e); ck(e, "C");
    H kf = clCreateKernel(pr, "fill", &e); ck(e, "kernel");
    clSetKernelArg(kf, 0, sizeof(H), &B); clSetKernelArg(kf, 1, sizeof(H), &C); best(kf, tn, 1);
    H kt = clCreateKernel(pr, "triad", &e); ck(e, "kernel");
    clSetKernelArg(kt, 0, sizeof(H), &A); clSetKernelArg(kt, 1, sizeof(H), &B); clSetKernelArg(kt, 2, sizeof(H), &C);
    double tb = best(kt, tn4, 20);
    float v = 0; ck(clEnqueueReadBuffer(q, A, 1, (tn - 1) * 4, 4, &v, 0, nullptr, nullptr), "read");
    if (v != 7.0f) { printf("GPU TRIAD CHECK FAILED %f\n", v); exit(1); }
    printf("gpu_triad_gbs=%.1f\n", 12.0 * tn / tb / 1e9);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int sustain = argc > 1 ? atoi(argv[1]) : 60;
    printf("logical_cpus=%d\n", omp_get_num_procs());
    std::vector<double> ref, out;
    for (int t : {1, 2, 4, 8}) {
        printf("threads=%d avx2_dp_gflops=%.1f avx512_dp_gflops=%.1f triad_gbs=%.1f", t, gflops(fma256, t, 1.5), gflops(fma512, t, 1.5), triad(t));
        double mlups = jacobi(256, t, out);
        if (t == 1) ref = out;
        printf(" jacobi256_mlups=%.0f identical_to_serial=%d\n", mlups, int(out == ref));
    }
    gpu();
    printf("sustained_load threads=4 seconds=%d\n", sustain);
    for (int s = 0; s < sustain; s += 5) printf("t=%d avx2_dp_gflops=%.1f\n", s + 5, gflops(fma256, 4, 5.0));
    fprintf(stderr, "sink %g\n", g_sink);
}
