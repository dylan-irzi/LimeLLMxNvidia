// Kernels de LimeLLM para Pascal (sm_61). Se compilan a PTX con kernels/build.py y van dentro del
// ejecutable: en el equipo de destino solo hace falta el driver de NVIDIA.
//
// Pesos: filas en grupos de 32 (una por carril del warp) y columnas en trozos de 32. Un warp lee
// 512 bytes contiguos por trozo Q4. Los valores van con signo y alineados al bit alto del byte:
// así dp4a no necesita restar el punto cero.
#include <cuda_fp16.h>

typedef unsigned int uint;
typedef unsigned short ushort;
#define KERNEL extern "C" __global__ void
#define INL __device__ __forceinline__
#define UNROLL _Pragma("unroll")

// dp4a devuelve enteros; con esta base el resultado se lee como float sin convertir (cvt va a 1/4).
#define MAGIC 0x4B400000
#define MAGICF 12582912.0f

enum { Q4 = 0, Q4K = 1, Q5K = 2, Q6K = 3, Q8 = 4, F16 = 5 };

struct Mat {
    const uint4* a;      // datos: 4 bits (1 uint4 por trozo), 8 bits (2) o f16 (4)
    const ushort* b;     // escalas del trozo
    const void* d;       // escalas del superbloque de 256
    const void* e;       // bits altos de Q5K y Q6K
    int groups, chunks, rows, pad;
};

// Dentro del programa de un solo lanzamiento otro bloque puede haber escrito el dato hace un momento: la L1
// no es coherente, así que con CG se lee de la L2.
#define LD(T, TYPE, FMT, REGS, ...) \
    template <bool CG> INL T ld(const T* p) { if (!CG) return *p; T v; asm volatile("ld.global.cg" TYPE " " FMT ", [%" REGS "];" : __VA_ARGS__ : "l"(p)); return v; }
LD(int4, ".v4.s32", "{%0, %1, %2, %3}", "4", "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w))
LD(float4, ".v4.f32", "{%0, %1, %2, %3}", "4", "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w))
LD(float2, ".v2.f32", "{%0, %1}", "2", "=f"(v.x), "=f"(v.y))
LD(float, ".f32", "%0", "1", "=f"(v))

INL float h2f(ushort h) { return __half2float(*(const __half*)&h); }
INL float fromi(int i) { return __int_as_float(i) - MAGICF; }

// Un trozo de 32 pesos de la fila de este carril: primero se lee tal cual y luego se pasa a int8.
struct Raw { uint4 a, a2; uint2 e; uint d; ushort b; };
template <int TY> INL void fetch_raw(const Mat& m, int g, int c, int lane, Raw& r) {
    const int at = (g * m.chunks + c) * 32 + lane, sb = (g * ((m.chunks + 7) >> 3) + (c >> 3)) * 32 + lane;
    r.b = m.b[at];
    if (TY == Q8) { r.a = m.a[(g * m.chunks + c) * 64 + lane]; r.a2 = m.a[(g * m.chunks + c) * 64 + 32 + lane]; return; }
    r.a = m.a[at];
    if (TY == Q4K || TY == Q5K) r.d = ((const uint*)m.d)[sb];
    if (TY == Q5K) r.e.x = ((const uint*)m.e)[at];
    if (TY == Q6K) { r.e = ((const uint2*)m.e)[at]; r.d = ((const ushort*)m.d)[sb]; }
}
template <int TY> INL void unpack(const Raw& r, uint* w, float& s0, float& s1, float& mn) {
    mn = 0;
    const uint4 v = r.a;
    if (TY == Q8) {
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; w[4] = r.a2.x; w[5] = r.a2.y; w[6] = r.a2.z; w[7] = r.a2.w;
        s0 = s1 = h2f(r.b);
        return;
    }
    const uint p[4] = {v.x, v.y, v.z, v.w};
    if (TY == Q4) {
        UNROLL for (int i = 0; i < 4; ++i) { w[i] = (p[i] << 4) & 0xF0F0F0F0u; w[i + 4] = p[i] & 0xF0F0F0F0u; }
        s0 = s1 = h2f(r.b) * 0.0625f;
    } else if (TY == Q4K) {
        UNROLL for (int i = 0; i < 4; ++i) { w[i] = (p[i] << 4) & 0xF0F0F0F0u; w[i + 4] = p[i] & 0xF0F0F0F0u; }
        const float s = h2f((ushort)r.d) * (float)(r.b & 63);
        mn = 8.0f * s - h2f((ushort)(r.d >> 16)) * (float)((r.b >> 6) & 63);
        s0 = s1 = s * 0.0625f;
    } else if (TY == Q5K) {
        const uint hi = r.e.x;
        UNROLL for (int i = 0; i < 4; ++i) {
            w[i] = ((p[i] << 3) & 0x78787878u) | ((hi << (7 - i)) & 0x80808080u);
            w[i + 4] = ((p[i] >> 1) & 0x78787878u) | ((hi << (3 - i)) & 0x80808080u);
        }
        const float s = h2f((ushort)r.d) * (float)(r.b & 63);
        mn = 16.0f * s - h2f((ushort)(r.d >> 16)) * (float)((r.b >> 6) & 63);
        s0 = s1 = s * 0.125f;
    } else {
        UNROLL for (int i = 0; i < 4; ++i) {
            w[i] = ((p[i] << 2) & 0x3C3C3C3Cu) | ((r.e.x << (6 - 2 * i)) & 0xC0C0C0C0u);
            w[i + 4] = ((p[i] >> 2) & 0x3C3C3C3Cu) | ((r.e.y << (6 - 2 * i)) & 0xC0C0C0C0u);
        }
        const float d = h2f((ushort)r.d) * 0.25f;
        s0 = d * (float)(signed char)(r.b & 255);
        s1 = d * (float)(signed char)(r.b >> 8);
    }
}
template <int TY> INL void chunk(const Mat& m, int g, int c, int lane, uint* w, float& s0, float& s1, float& mn) {
    Raw r;
    fetch_raw<TY>(m, g, c, lane, r);
    unpack<TY>(r, w, s0, s1, mn);
}

INL int dot16(int t, const uint* w, const int4& x) {
    t = __dp4a((int)w[0], x.x, t);
    t = __dp4a((int)w[1], x.y, t);
    t = __dp4a((int)w[2], x.z, t);
    return __dp4a((int)w[3], x.w, t);
}
template <int TY> INL void accumulate(float& acc, const uint* w, const int4& lo, const int4& hi, float s0, float s1, float mn, const float2& z) {
    if (TY == Q6K) {
        acc = fmaf(fromi(dot16(MAGIC, w, lo)), s0 * z.x, acc);
        acc = fmaf(fromi(dot16(MAGIC, w + 4, hi)), s1 * z.x, acc);
    } else {
        acc = fmaf(fromi(dot16(dot16(MAGIC, w, lo), w + 4, hi)), s0 * z.x, acc);
        if (TY == Q4K || TY == Q5K) acc = fmaf(mn, z.y, acc);
    }
}

// Matriz por K vectores (escritura y comprobación del borrador). out = matriz * x. Con segs > 1 las columnas
// se reparten en varias sumas parciales, separadas segstep, que junta quien lea el resultado.
struct Mul {
    Mat m;
    const int4* x; const float2* side; const float* xf; float* out;
    int stride, segs, segstep, pad;
};
// 32 filas por las columnas [c0, c1), repartidas entre los 8 warps para tener muchas lecturas en vuelo.
template <int TY, int K, bool CG> INL void unit(const Mul& a, int g, int seg, float (*sh)[32]) {
    const Mat& m = a.m;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, C = m.chunks;
    const int part = (C + a.segs - 1) / a.segs, c0 = seg * part, c1 = min(C, c0 + part);
    float acc[K];
    UNROLL for (int k = 0; k < K; ++k) acc[k] = 0;
    if (TY == F16) for (int c = c0 + wp; c < c1; c += 8) {
        UNROLL for (int i = 0; i < 4; ++i) {
            const uint4 v = m.a[((g * C + c) * 4 + i) * 32 + lane];
            const uint p[4] = {v.x, v.y, v.z, v.w};
            float w[8];
            UNROLL for (int j = 0; j < 4; ++j) { w[j * 2] = h2f((ushort)p[j]); w[j * 2 + 1] = h2f((ushort)(p[j] >> 16)); }
            UNROLL for (int k = 0; k < K; ++k) UNROLL for (int j = 0; j < 2; ++j) {
                const float4 v = ld<CG>((const float4*)a.xf + (k * C + c) * 8 + i * 2 + j);
                acc[k] = fmaf(w[j * 4 + 3], v.w, fmaf(w[j * 4 + 2], v.z, fmaf(w[j * 4 + 1], v.y, fmaf(w[j * 4], v.x, acc[k]))));
            }
        }
    }
    if (TY != F16) for (int c = c0 + wp; c < c1; c += 8) {
        uint w[8];
        float s0, s1, mn;
        chunk<TY>(m, g, c, lane, w, s0, s1, mn);
        UNROLL for (int k = 0; k < K; ++k) {
            const int at = k * C + c;
            accumulate<TY>(acc[k], w, ld<CG>(a.x + at * 2), ld<CG>(a.x + at * 2 + 1), s0, s1, mn, ld<CG>(a.side + at));
        }
    }
    UNROLL for (int k = 0; k < K; ++k) sh[wp * K + k][lane] = acc[k];
    __syncthreads();
    const int row = g * 32 + lane;
    if (row < m.rows) for (int k = wp; k < K; k += 8) {
        float s = 0;
        UNROLL for (int i = 0; i < 8; ++i) s += sh[i * K + k][lane];
        a.out[(size_t)seg * a.segstep + k * a.stride + row] = s;
    }
}
#define MV(N, TY, K) KERNEL mv_##N##_##K(Mul a) { __shared__ float sh[8 * K][32]; unit<TY, K, false>(a, blockIdx.x, 0, sh); }
#define MVS(N, TY) MV(N, TY, 1) MV(N, TY, 2) MV(N, TY, 3) MV(N, TY, 4) MV(N, TY, 5) MV(N, TY, 6) MV(N, TY, 7) MV(N, TY, 8)
MVS(q4, Q4) MVS(q4k, Q4K) MVS(q5k, Q5K) MVS(q6k, Q6K) MVS(q8, Q8) MVS(f16, F16)

// Matriz por lote (lectura del texto). Bloque: R * 32 filas por 64 tokens. Los 8 warps cargan entre
// todos 2 trozos de columnas en memoria compartida; cada warp calcula sus 8 tokens para todas las filas.
// El límite es la memoria compartida: se lee empaquetada y con las escalas de 4 en 4.
template <int TY, int R> INL void mm(const Mat& m, const int4* x, const float2* side, float* out, int stride, int n) {
    constexpr bool packed = TY == Q4 || TY == Q4K, mins = TY == Q4K || TY == Q5K;
    constexpr int P = packed ? 1 : 2, N = R / 4;
    __shared__ uint4 sw[2][R][P][32];
    __shared__ float ss[2][R][32], s2[TY == Q6K ? 2 : 1][R][32], sm[mins ? 2 : 1][R][32];
    __shared__ int4 sx[2][2][64];
    __shared__ float4 sz[2][16], sy[mins ? 2 : 1][16];
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, C = m.chunks;
    const int first = blockIdx.y * 64, part = wp >> 2;      // trozo que carga este warp
    const int tok = tid & 63, half = (tid >> 6) & 1, xpart = tid >> 7;
    const bool used = first + tok < n;
    float acc[R][8];
    UNROLL for (int r = 0; r < R; ++r) UNROLL for (int t = 0; t < 8; ++t) acc[r][t] = 0;

    uint4 w0[N], w1[N];
    float s0[N], s1[N], mn[N];
    int4 xv;
    float2 zv;
    auto fetch = [&](int c0) {
        const int c = c0 + part, cx = c0 + xpart;
        UNROLL for (int j = 0; j < N; ++j) {
            const int g = blockIdx.x * R + (wp & 3) + j * 4;
            w0[j] = w1[j] = make_uint4(0, 0, 0, 0);
            s0[j] = s1[j] = mn[j] = 0;
            if (g >= m.groups || c >= C) continue;
            if (packed) {
                const int at = (g * C + c) * 32 + lane;
                w0[j] = m.a[at];
                const ushort b = m.b[at];
                if (TY == Q4) s0[j] = h2f(b) * 0.0625f;
                else {
                    const uint d = ((const uint*)m.d)[(g * ((C + 7) >> 3) + (c >> 3)) * 32 + lane];
                    const float s = h2f((ushort)d) * (float)(b & 63);
                    mn[j] = 8.0f * s - h2f((ushort)(d >> 16)) * (float)((b >> 6) & 63);
                    s0[j] = s * 0.0625f;
                }
            } else {
                uint w[8];
                chunk<TY>(m, g, c, lane, w, s0[j], s1[j], mn[j]);
                w0[j] = make_uint4(w[0], w[1], w[2], w[3]);
                w1[j] = make_uint4(w[4], w[5], w[6], w[7]);
            }
        }
        xv = make_int4(0, 0, 0, 0);
        zv = make_float2(0, 0);
        if (used && cx < C) {
            const int at = (first + tok) * C + cx;
            xv = x[at * 2 + half];
            if (!half) zv = side[at];
        }
    };
    fetch(0);
    for (int c = 0; c < C; c += 2) {
        UNROLL for (int j = 0; j < N; ++j) {
            const int r = (wp & 3) + j * 4;
            sw[part][r][0][lane] = w0[j];
            if (!packed) sw[part][r][P - 1][lane] = w1[j];
            ss[part][r][lane] = s0[j];
            if (TY == Q6K) s2[TY == Q6K ? part : 0][r][lane] = s1[j];
            if (mins) sm[mins ? part : 0][r][lane] = mn[j];
        }
        sx[xpart][half][tok] = xv;
        if (!half) { ((float*)sz[xpart])[tok] = zv.x; if (mins) ((float*)sy[mins ? xpart : 0])[tok] = zv.y; }
        __syncthreads();
        if (c + 2 < C) fetch(c + 2);                // en vuelo mientras se calcula este par
        UNROLL for (int p = 0; p < 2; ++p) {
            float2 z[8];
            UNROLL for (int t = 0; t < 2; ++t) {
                const float4 v = sz[p][wp * 2 + t], y = mins ? sy[mins ? p : 0][wp * 2 + t] : v;
                z[t * 4] = make_float2(v.x, y.x); z[t * 4 + 1] = make_float2(v.y, y.y); z[t * 4 + 2] = make_float2(v.z, y.z); z[t * 4 + 3] = make_float2(v.w, y.w);
            }
            // Con 4 grupos de filas se guardan los pesos en registros y con 8, las activaciones.
            uint w[4][8];
            float a[4], b[4], q[4];
            int4 lo[8], hi[8];
            auto load = [&](int r, uint* w, float& a, float& b, float& q) {
                const uint4 v = sw[p][r][0][lane];
                if (packed) {
                    const uint u[4] = {v.x, v.y, v.z, v.w};
                    UNROLL for (int i = 0; i < 4; ++i) { w[i] = (u[i] << 4) & 0xF0F0F0F0u; w[i + 4] = u[i] & 0xF0F0F0F0u; }
                } else {
                    const uint4 h = sw[p][r][P - 1][lane];
                    w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; w[4] = h.x; w[5] = h.y; w[6] = h.z; w[7] = h.w;
                }
                a = ss[p][r][lane]; b = TY == Q6K ? s2[TY == Q6K ? p : 0][r][lane] : 0.0f; q = mins ? sm[mins ? p : 0][r][lane] : 0.0f;
            };
            if (R == 4) {
                UNROLL for (int r = 0; r < 4; ++r) load(r, w[r], a[r], b[r], q[r]);
                UNROLL for (int t = 0; t < 8; ++t) {
                    const int4 l = sx[p][0][wp * 8 + t], h = sx[p][1][wp * 8 + t];
                    UNROLL for (int r = 0; r < 4; ++r) accumulate<TY>(acc[r][t], w[r], l, h, a[r], b[r], q[r], z[t]);
                }
            } else {
                UNROLL for (int t = 0; t < 8; ++t) { lo[t] = sx[p][0][wp * 8 + t]; hi[t] = sx[p][1][wp * 8 + t]; }
                UNROLL for (int r = 0; r < R; ++r) {
                    load(r, w[0], a[0], b[0], q[0]);
                    UNROLL for (int t = 0; t < 8; ++t) accumulate<TY>(acc[r][t], w[0], lo[t], hi[t], a[0], b[0], q[0], z[t]);
                }
            }
        }
        __syncthreads();
    }
    UNROLL for (int r = 0; r < R; ++r) {
        const int row = (blockIdx.x * R + r) * 32 + lane;
        if (row < m.rows) UNROLL for (int t = 0; t < 8; ++t) {
            const int k = first + wp * 8 + t;
            if (k < n) out[k * stride + row] = acc[r][t];
        }
    }
}
// Lo mismo con pesos f16 y activaciones f32, de trozo en trozo.
INL void mm_float(const Mat& m, const float* xf, float* out, int stride, int n) {
    __shared__ float4 sw[4][8][32], sx[8][64];
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, C = m.chunks;
    const int g = blockIdx.x * 4 + (wp & 3), first = blockIdx.y * 64, tok = tid & 63;
    const bool real = g < m.groups, used = first + tok < n;
    float acc[4][8];
    UNROLL for (int r = 0; r < 4; ++r) UNROLL for (int t = 0; t < 8; ++t) acc[r][t] = 0;
    uint4 w[2];
    float4 x[2];
    auto fetch = [&](int c) {
        UNROLL for (int i = 0; i < 2; ++i) {
            w[i] = real ? m.a[((g * C + c) * 4 + (wp >> 2) * 2 + i) * 32 + lane] : make_uint4(0, 0, 0, 0);
            x[i] = used ? ((const float4*)xf)[((first + tok) * C + c) * 8 + (tid >> 6) * 2 + i] : make_float4(0, 0, 0, 0);
        }
    };
    fetch(0);
    for (int c = 0; c < C; ++c) {
        UNROLL for (int i = 0; i < 2; ++i) {
            const int at = ((wp >> 2) * 2 + i) * 2;
            sw[wp & 3][at][lane] = make_float4(h2f((ushort)w[i].x), h2f((ushort)(w[i].x >> 16)), h2f((ushort)w[i].y), h2f((ushort)(w[i].y >> 16)));
            sw[wp & 3][at + 1][lane] = make_float4(h2f((ushort)w[i].z), h2f((ushort)(w[i].z >> 16)), h2f((ushort)w[i].w), h2f((ushort)(w[i].w >> 16)));
            sx[(tid >> 6) * 2 + i][tok] = x[i];
        }
        __syncthreads();
        if (c + 1 < C) fetch(c + 1);
        UNROLL for (int i = 0; i < 8; ++i) {
            float4 v[4];
            UNROLL for (int r = 0; r < 4; ++r) v[r] = sw[r][i][lane];
            UNROLL for (int t = 0; t < 8; ++t) {
                const float4 y = sx[i][wp * 8 + t];
                UNROLL for (int r = 0; r < 4; ++r) acc[r][t] = fmaf(v[r].w, y.w, fmaf(v[r].z, y.z, fmaf(v[r].y, y.y, fmaf(v[r].x, y.x, acc[r][t]))));
            }
        }
        __syncthreads();
    }
    UNROLL for (int r = 0; r < 4; ++r) {
        const int row = (blockIdx.x * 4 + r) * 32 + lane;
        if (row < m.rows) UNROLL for (int t = 0; t < 8; ++t) {
            const int k = first + wp * 8 + t;
            if (k < n) out[k * stride + row] = acc[r][t];
        }
    }
}
KERNEL mm_f16(Mat m, const float* xf, float* out, int stride, int n) { mm_float(m, xf, out, stride, n); }
#ifndef MMR
#define MMR 8
#endif
#define MM(N, TY) KERNEL mm_##N(Mat m, const int4* x, const float2* side, float* out, int stride, int n) { mm<TY, MMR>(m, x, side, out, stride, n); }
MM(q4, Q4) MM(q4k, Q4K) MM(q5k, Q5K) MM(q6k, Q6K) MM(q8, Q8)

// ---------------------------------------------------------------- operaciones entre matrices

// Estas operaciones van con medio trozo (16 valores) por hilo: caben en pocos registros y se pueden pedir
// todas las lecturas a la vez. Los dos hilos de un trozo son vecinos en el warp y comparten la escala.

// 16 valores a int8 con una escala por trozo de 32, como ggml. side = {escala, escala * suma}.
// Los hilos sin trozo (in = false) también tienen que llamarla: el warp entero intercambia datos. Y en Pascal
// tienen que llegar sin haberse desviado: antes de un shfl no puede haber lecturas dentro de un if (in); se lee
// un trozo cualquiera y se descarta.
INL void store(bool in, const float* v, int chunk, int half, const int4* x_, const float2* side_, const float* xf_) {
    int4* x = (int4*)x_; float2* side = (float2*)side_; float* xf = (float*)xf_;
    if (xf && in) UNROLL for (int i = 0; i < 4; ++i) ((float4*)xf)[chunk * 8 + half * 4 + i] = make_float4(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]);
    if (!x) return;
    float top = 0;
    UNROLL for (int i = 0; i < 16; ++i) top = fmaxf(top, fabsf(v[i]));
    top = fmaxf(top, __shfl_xor_sync(~0u, top, 1));
    const float d = top * (1.0f / 127.0f), inv = top > 0 ? 127.0f / top : 0.0f;
    int sum = 0;
    uint w[4];
    UNROLL for (int i = 0; i < 4; ++i) {
        w[i] = 0;
        UNROLL for (int j = 0; j < 4; ++j) {
            const int q = __float_as_int(fmaf(v[i * 4 + j], inv, MAGICF)) - MAGIC;
            sum += q;
            w[i] |= (uint)(q & 255) << (8 * j);
        }
    }
    sum += __shfl_xor_sync(~0u, sum, 1);
    if (!in) return;
    x[chunk * 2 + half] = make_int4(w[0], w[1], w[2], w[3]);
    if (!half) side[chunk] = make_float2(d, d * (float)sum);
}
// 16 valores, sumando las sumas parciales si las hay.
template <bool CG> INL void load16(const float* p, float* v, int segs = 1, int step = 0) {
    UNROLL for (int i = 0; i < 4; ++i) {
        const float4 f = ld<CG>((const float4*)p + i);
        v[i * 4] = f.x; v[i * 4 + 1] = f.y; v[i * 4 + 2] = f.z; v[i * 4 + 3] = f.w;
    }
    for (int s = 1; s < segs; ++s) UNROLL for (int i = 0; i < 4; ++i) {
        const float4 f = ld<CG>((const float4*)(p + (size_t)s * step) + i);
        v[i * 4] += f.x; v[i * 4 + 1] += f.y; v[i * 4 + 2] += f.z; v[i * 4 + 3] += f.w;
    }
}
INL float block_sum(float s, float* sh, int warps) {       // suma en los primeros warps del bloque
    UNROLL for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(~0u, s, i);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0;
    for (int i = 0; i < warps; ++i) s += sh[i];
    __syncthreads();
    return s;
}

// X = (X + [rms(Y + sesgo) * post]) * scale;  Z = rms(X) * norm -> int8. Un bloque por token.
struct Resid {
    float* X; const float *Y, *bias, *post, *norm;
    int4* x; float2* side; float* xf;
    int ystride, E, chunks, segs, segstep;
    float scale, eps;
    int pad;
};
template <bool CG> INL void resid_body(const Resid& a, int n, float* sh) {
    const int t0 = threadIdx.x, t = t0 < a.chunks * 2 ? t0 : t0 & 1, c = t >> 1, warps = (a.chunks * 2 + 31) >> 5;
    const bool in = t0 < a.chunks * 2;
    float v[16], y[16], p[16], z[16];
    UNROLL for (int i = 0; i < 16; ++i) { v[i] = y[i] = 0; p[i] = z[i] = 1; }
    float* const X = a.X + (size_t)n * a.chunks * 32 + t * 16;
    {
        load16<CG>(X, v);
        if (a.post) load16<false>(a.post + t * 16, p);
        if (a.norm) load16<false>(a.norm + t * 16, z);
        if (a.Y) load16<CG>(a.Y + (size_t)n * a.ystride + t * 16, y, a.segs, a.segstep);
    }
    if (!in) UNROLL for (int i = 0; i < 16; ++i) v[i] = y[i] = 0;
    if (a.Y) {
        if (a.bias) { float b[16]; load16<false>(a.bias + t * 16, b); UNROLL for (int i = 0; i < 16; ++i) y[i] += b[i]; }
        float k = 1;
        if (a.post) {
            float s = 0;
            UNROLL for (int i = 0; i < 16; ++i) s = fmaf(y[i], y[i], s);
            k = rsqrtf(block_sum(s, sh, warps) / (float)a.E + a.eps);
        }
        UNROLL for (int i = 0; i < 16; ++i) v[i] = fmaf(y[i] * p[i], k, v[i]) * a.scale;
        if (in) UNROLL for (int i = 0; i < 4; ++i) ((float4*)X)[i] = make_float4(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]);
    }
    if (a.norm) {
        float s = 0;
        UNROLL for (int i = 0; i < 16; ++i) s = fmaf(v[i], v[i], s);
        const float k = rsqrtf(block_sum(s, sh, warps) / (float)a.E + a.eps);
        UNROLL for (int i = 0; i < 16; ++i) v[i] *= k * z[i];
    }
    if (a.x || a.xf) store(in, v, n * a.chunks + c, t & 1, a.x, a.side, a.xf);
}
KERNEL resid(Resid a) { __shared__ float sh[32]; resid_body<false>(a, blockIdx.x, sh); }

// Z = act(G) * U -> int8. kind: 0 GELU (tanh), 1 SiLU, 2 copia de G (cuantiza sin más).
struct Act {
    const float *G, *U; int4* x; float2* side; float* xf;
    int gs, us, kind, chunks, segs, segstep;      // segs: sumas parciales de G; usegs: las de U
    int usegs, pad;
};
template <bool CG> INL void act_body(const Act& a, int id, bool in) {
    const int from = in ? id : 0, tok = from / a.chunks, c = from % a.chunks, half = threadIdx.x & 1;
    float g[16], u[16];
    load16<CG>(a.G + (size_t)tok * a.gs + c * 32 + half * 16, g, a.segs, a.segstep);
    if (a.kind != 2) {
        load16<CG>(a.U + (size_t)tok * a.us + c * 32 + half * 16, u, a.usegs, a.segstep);
        UNROLL for (int i = 0; i < 16; ++i) {
            const float v = g[i], z = a.kind == 0 ? 2.0f * 0.79788456080286535588f * v * fmaf(0.044715f * v, v, 1.0f) : v;
            g[i] = v * u[i] / (1.0f + expf(-z));        // GELU: v (1 + tanh(z / 2)) / 2
        }
    }
    store(in, g, id, half, a.x, a.side, a.xf);
}
KERNEL act(Act a, int n) {
    const int id = blockIdx.x * (blockDim.x >> 1) + (threadIdx.x >> 1);
    act_body<false>(a, id, id < n * a.chunks);
}

// Entrada por capa de Gemma 4: (norma(proyección) + fila propia) / sqrt(2). Un warp por token y capa.
struct Ple { const float *proj, *rows, *norm; float* out; int stride, P, L, segs, segstep; float eps; };
template <bool CG> INL void ple_body(const Ple& a, int id) {
    const int lane = threadIdx.x & 31, tok = id / a.L, l = id % a.L, P = a.P;
    const float* p = a.proj + (size_t)tok * a.stride + l * P;
    auto at = [&](int i) { float v = ld<CG>(p + i); for (int s = 1; s < a.segs; ++s) v += ld<CG>(p + (size_t)s * a.segstep + i); return v; };
    float s = 0;
    for (int i = lane; i < P; i += 32) { const float v = at(i); s = fmaf(v, v, s); }
    for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(~0u, s, i);
    const float k = rsqrtf(s / (float)P + a.eps);
    for (int i = lane; i < P; i += 32) a.out[(size_t)id * P + i] = (at(i) * k * a.norm[i] + a.rows[(size_t)id * P + i]) * 0.70710678118654752440f;
}
KERNEL ple(Ple a, int n) {
    const int id = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (id < n * a.L) ple_body<false>(a, id);
}

// Q, K y V de cada cabeza: norma, giro por posición y, para K y V, guardado en la KV (f16).
struct Heads {
    float *q; const float *k, *v;           // k nulo: la capa lee la KV de otra
    const float *qnorm, *knorm, *freq, *qb, *kb, *vb;     // qb, kb, vb: sesgos opcionales
    ushort *kk, *vv;
    int qs, ks, vs, heads, kv, dim, n, p0, ring, vnorm, pairs, segs, segstep;
    float eps;
};
template <bool CG> INL void heads_body(const Heads& a, int id, int p0) {
    const int lane = threadIdx.x & 31, D = a.dim, H = D / 2;
    const int nq = a.n * a.heads, nk = a.k ? a.n * a.kv : 0;
    int kind = 0, r = id, per = a.heads;
    if (r >= nq) { r -= nq; kind = 1; per = a.kv; if (r >= nk) { r -= nk; kind = 2; if (r >= nk) return; } }
    const int tok = r / per, h = r % per, pos = p0 + tok;
    const float* in = kind == 0 ? a.q + (size_t)tok * a.qs + h * D : kind == 1 ? a.k + (size_t)tok * a.ks + h * D : a.v + (size_t)tok * a.vs + h * D;
    const float* bias = kind == 0 ? a.qb : kind == 1 ? a.kb : a.vb;
    auto at = [&](int i) {
        float v = ld<CG>(in + i);
        for (int s = 1; s < a.segs; ++s) v += ld<CG>(in + (size_t)s * a.segstep + i);
        return bias ? v + bias[h * D + i] : v;
    };
    const float* nw = kind == 0 ? a.qnorm : kind == 1 ? a.knorm : 0;
    float k = 1;
    if (nw || (kind == 2 && a.vnorm)) {
        float s = 0;
        for (int i = lane; i < D; i += 32) { const float v = at(i); s = fmaf(v, v, s); }
        for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(~0u, s, i);
        k = rsqrtf(s / (float)D + a.eps);
    }
    const size_t slot = ((size_t)(pos % a.ring) * a.kv + h) * D;
    for (int j = lane; j < H; j += 32) {
        // pairs: parejas contiguas (Llama) o separadas media cabeza (Gemma, Qwen).
        const int i0 = a.pairs ? 2 * j : j, i1 = a.pairs ? 2 * j + 1 : j + H;
        float x = at(i0) * k, y = at(i1) * k;
        if (nw) { x *= nw[i0]; y *= nw[i1]; }
        if (kind != 2) {
            float s, c;
            sincosf((float)pos * a.freq[j], &s, &c);
            const float u = x * c - y * s;
            y = x * s + y * c;
            x = u;
        }
        if (kind == 0) { a.q[(size_t)tok * a.qs + h * D + i0] = x; a.q[(size_t)tok * a.qs + h * D + i1] = y; }
        else {
            ushort* to = (kind == 1 ? a.kk : a.vv) + slot;
            const __half hx = __float2half(x), hy = __float2half(y);
            to[i0] = *(const ushort*)&hx;
            to[i1] = *(const ushort*)&hy;
        }
    }
}
KERNEL heads(Heads a) { heads_body<false>(a, blockIdx.x * 4 + (threadIdx.x >> 5), a.p0); }

// ---------------------------------------------------------------- atención

// Cada carril guarda en registros su porción de la cabeza (DS = dim / 32) para QR consultas y recorre
// las claves. El softmax se acumula sobre la marcha, así que no hay matriz de atención intermedia.
struct Attn {
    const float* q; float* out;
    const ushort *k, *v;
    float* part;                                       // sumas parciales de attn_part
    int4* x; float2* side; float* xf;                  // salida cuantizada de attn_join
    int qs, os, heads, kv, n, p0, ring, window, cap;   // cap: última posición escrita en la KV
    float scale;
};
// Suma entre L carriles; cada uno acaba con el total de un resultado.
template <int N, int BIT, int L> INL void fold(float* s, int lane) {
    const bool up = lane & BIT;
    UNROLL for (int i = 0; i < N; ++i) {
        const float a = s[i], b = s[i + N];
        s[i] = (up ? b : a) + __shfl_xor_sync(~0u, up ? a : b, BIT);
    }
    if constexpr (N > 1) fold<N / 2, BIT * 2, L>(s, lane);
    else for (int b = BIT * 2; b < L; b <<= 1) s[0] += __shfl_xor_sync(~0u, s[0], b);   // menos resultados que carriles
}
template <int DS, int QR> struct Run {
    float q[QR][DS], o[QR][DS], top[QR], sum[QR];
    int lo[QR], hi[QR];
    INL void begin(const Attn& a, int row, int kvh, int lane, int& from, int& to) {
        const int per = a.heads / a.kv, rows = a.n * per;
        from = 0x7fffffff; to = -1;
        UNROLL for (int i = 0; i < QR; ++i) {
            const int r = row + i;
            top[i] = -3e38f; sum[i] = 0;
            lo[i] = 1; hi[i] = 0;
            UNROLL for (int d = 0; d < DS; ++d) q[i][d] = o[i][d] = 0;
            if (r >= rows) continue;
            const int tok = r / per, h = kvh * per + r % per;
            hi[i] = min(a.p0 + tok, a.cap);
            lo[i] = a.window > 0 ? max(0, a.p0 + tok - a.window + 1) : 0;
            from = min(from, lo[i]); to = max(to, hi[i]);
            const float* src = a.q + (size_t)tok * a.qs + (h * 32 + lane) * DS;
            UNROLL for (int d = 0; d < DS; ++d) q[i][d] = src[d] * a.scale;
        }
    }
    // KB claves; QR * KB = 32 o 16: la suma entre carriles deja un resultado en cada uno con 31 intercambios.
    template <int KB> INL void step(const float (*k)[DS], const float (*v)[DS], const int* pos) {
        constexpr int S = QR * KB;
        static_assert(S == 32 || S == 16, "fold");
        float s[S];
        UNROLL for (int i = 0; i < QR; ++i) UNROLL for (int b = 0; b < KB; ++b) {
            float t = 0;
            UNROLL for (int d = 0; d < DS; ++d) t = fmaf(q[i][d], k[b][d], t);
            s[i * KB + b] = t;
        }
        const int lane = threadIdx.x & 31;
        fold<S / 2, 1, 32>(s, lane);
        const float own = s[0];
        UNROLL for (int i = 0; i < QR; ++i) {
            float e[KB], best = top[i];
            UNROLL for (int b = 0; b < KB; ++b) {
                // El carril que tiene el resultado j: sus bits, del bajo al alto, son los de j del alto al bajo.
                const int j = i * KB + b;
                int from = 0;
                UNROLL for (int bit = 1, h = S >> 1; h; bit <<= 1, h >>= 1) if (j & h) from |= bit;
                e[b] = __shfl_sync(~0u, own, from);
                if (pos[b] < lo[i] || pos[b] > hi[i]) e[b] = -3e38f;
                best = fmaxf(best, e[b]);
            }
            const float keep = expf(top[i] - best);
            sum[i] *= keep;
            UNROLL for (int d = 0; d < DS; ++d) o[i][d] *= keep;
            UNROLL for (int b = 0; b < KB; ++b) {
                const float p = e[b] < -2e38f ? 0.0f : expf(e[b] - best);
                sum[i] += p;
                UNROLL for (int d = 0; d < DS; ++d) o[i][d] = fmaf(p, v[b][d], o[i][d]);
            }
            top[i] = best;
        }
    }
};
template <int DS> INL void halves(const ushort* p, uint* w) {       // DS valores f16 en DS/2 palabras
    if (DS == 16) { const uint4 a = ((const uint4*)p)[0], b = ((const uint4*)p)[1]; w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4 % (DS / 2)] = b.x; w[5 % (DS / 2)] = b.y; w[6 % (DS / 2)] = b.z; w[7 % (DS / 2)] = b.w; }
    else if (DS == 8) { const uint4 a = ((const uint4*)p)[0]; w[0] = a.x; w[1 % (DS / 2)] = a.y; w[2 % (DS / 2)] = a.z; w[3 % (DS / 2)] = a.w; }
    else if (DS == 4) { const uint2 a = ((const uint2*)p)[0]; w[0] = a.x; w[1 % (DS / 2)] = a.y; }
    else w[0] = ((const uint*)p)[0];
}
template <int DS> INL void widen(const uint* w, float* f) {
    UNROLL for (int i = 0; i < DS / 2; ++i) { f[i * 2] = h2f((ushort)w[i]); f[i * 2 + 1] = h2f((ushort)(w[i] >> 16)); }
}

// Pocas consultas: los 8 warps del bloque se reparten las claves y al final juntan sus softmax.
template <int DS, int QR, int KB> INL void attn_few(const Attn& a) {
    __shared__ float st[8][QR][2], so[8][QR * DS][32];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, kvh = blockIdx.y, row = blockIdx.x * QR;
    Run<DS, QR> r;
    int from, to;
    r.begin(a, row, kvh, lane, from, to);
    for (int p = from + wp * KB; p <= to; p += 8 * KB) {
        uint wk[KB][DS / 2], wv[KB][DS / 2];
        int pos[KB];
        UNROLL for (int b = 0; b < KB; ++b) {
            pos[b] = p + b <= to ? p + b : 0x7ffffffe;
            const size_t at = (((size_t)(min(p + b, to) % a.ring) * a.kv + kvh) * 32 + lane) * DS;
            halves<DS>(a.k + at, wk[b]);
            halves<DS>(a.v + at, wv[b]);
        }
        float k[KB][DS], v[KB][DS];
        UNROLL for (int b = 0; b < KB; ++b) { widen<DS>(wk[b], k[b]); widen<DS>(wv[b], v[b]); }
        r.template step<KB>(k, v, pos);
    }
    if (lane == 0) UNROLL for (int i = 0; i < QR; ++i) { st[wp][i][0] = r.top[i]; st[wp][i][1] = r.sum[i]; }
    __syncthreads();
    float inv[QR];
    UNROLL for (int i = 0; i < QR; ++i) {
        float top = -3e38f, sum = 0;
        UNROLL for (int w = 0; w < 8; ++w) top = fmaxf(top, st[w][i][0]);
        UNROLL for (int w = 0; w < 8; ++w) sum += st[w][i][1] * expf(st[w][i][0] - top);
        inv[i] = sum > 0 ? 1.0f / sum : 0.0f;
        const float f = expf(r.top[i] - top);
        UNROLL for (int d = 0; d < DS; ++d) so[wp][i * DS + d][lane] = r.o[i][d] * f;
    }
    __syncthreads();
    const int per = a.heads / a.kv, rows = a.n * per;
    for (int e = wp; e < QR * DS; e += 8) {
        const int i = e / DS, d = e % DS, rr = row + i;
        if (rr >= rows) continue;
        float s = 0;
        UNROLL for (int w = 0; w < 8; ++w) s += so[w][e][lane];
        a.out[(size_t)(rr / per) * a.os + ((kvh * per + rr % per) * 32 + lane) * DS + d] = s * inv[i];
    }
}

// Muchas consultas (lectura del texto). L carriles (dim / 16) llevan QR consultas de una cabeza, cada uno
// 16 componentes: 4 float4 separados L, para que los carriles lean seguido y sin chocar en los bancos. Las claves se leen y convierten una vez para todo el bloque. Cada puntuación acaba en
// un solo carril, que calcula su exponencial y la deja en memoria compartida para los otros L - 1.
template <int D, int QR, int TILE> INL void attn_many(const Attn& a) {
    constexpr int L = D / 16, KB = L / QR, PER = 32 / L * QR;     // claves por paso y consultas por warp
    static_assert(KB >= 1, "attn");
    __shared__ float4 sk[TILE][D / 4], sv[TILE][D / 4];
    __shared__ float4 sp[8][32 / L][L / 4];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, kvh = blockIdx.y, per = a.heads / a.kv, rows = a.n * per;
    const int team = lane / L, me = lane % L;
    const int base = blockIdx.x * PER * 8, row = base + (wp * (32 / L) + team) * QR;
    const int last = min(a.p0 + (min(base + PER * 8, rows) - 1) / per, a.cap);
    const int start = a.window > 0 ? max(0, a.p0 + base / per - a.window + 1) : 0;
    float q[QR][16], o[QR][16];
    UNROLL for (int i = 0; i < QR; ++i) {
        const int r = row + i;
        UNROLL for (int d = 0; d < 16; ++d) q[i][d] = o[i][d] = 0;
        if (r >= rows) continue;
        const float4* src = (const float4*)(a.q + (size_t)(r / per) * a.qs + (kvh * per + r % per) * D) + me;
        UNROLL for (int d = 0; d < 4; ++d) { const float4 v = src[d * L]; q[i][d * 4] = v.x * a.scale; q[i][d * 4 + 1] = v.y * a.scale; q[i][d * 4 + 2] = v.z * a.scale; q[i][d * 4 + 3] = v.w * a.scale; }
    }
    // Tras la suma plegada, este carril tiene la puntuación de la consulta qi con la clave kb.
    int own = 0;
    UNROLL for (int bit = 1, h = L >> 1; h; bit <<= 1, h >>= 1) if (me & bit) own |= h;
    const int qi = own / KB, kb = own % KB, mine = row + qi;
    const int hi = mine < rows ? min(a.p0 + mine / per, a.cap) : -1;
    const int lo = a.window > 0 ? max(0, a.p0 + mine / per - a.window + 1) : 0;
    float ref = -3e38f, sum = 0;                                  // las exponenciales son respecto a ref
    float* const mail = (float*)sp[wp][team];
    // Cada carril lee D / 32 valores f16 de K y de V de cada clave que trae su warp.
    constexpr int DS = D / 32, MINE = TILE / 8;
    uint wk[MINE][DS / 2], wv[MINE][DS / 2];
    auto fetch = [&](int p) {
        UNROLL for (int j = 0; j < MINE; ++j) {
            const size_t at = (((size_t)(min(p + wp + j * 8, last) % a.ring) * a.kv + kvh) * 32 + lane) * DS;
            halves<DS>(a.k + at, wk[j]);
            halves<DS>(a.v + at, wv[j]);
        }
    };
    fetch(start);
    for (int p = start; p <= last; p += TILE) {
        UNROLL for (int j = 0; j < MINE; ++j) {
            float f[DS], g[DS];
            widen<DS>(wk[j], f);
            widen<DS>(wv[j], g);
            float* k = (float*)sk[wp + j * 8] + lane * DS; float* v = (float*)sv[wp + j * 8] + lane * DS;
            if (DS >= 4) UNROLL for (int d = 0; d < DS / 4; ++d) { ((float4*)k)[d] = make_float4(f[d * 4], f[(d * 4 + 1) % DS], f[(d * 4 + 2) % DS], f[(d * 4 + 3) % DS]); ((float4*)v)[d] = make_float4(g[d * 4], g[(d * 4 + 1) % DS], g[(d * 4 + 2) % DS], g[(d * 4 + 3) % DS]); }
            else UNROLL for (int d = 0; d < DS; ++d) { k[d] = f[d]; v[d] = g[d]; }
        }
        __syncthreads();
        if (p + TILE <= last) fetch(p + TILE);
        for (int b0 = 0; b0 < TILE; b0 += KB) {
            float s[L];
            UNROLL for (int b = 0; b < KB; ++b) {
                UNROLL for (int i = 0; i < QR; ++i) s[i * KB + b] = 0;
                UNROLL for (int d = 0; d < 4; ++d) {
                    const float4 k = sk[b0 + b][d * L + me];
                    UNROLL for (int i = 0; i < QR; ++i) s[i * KB + b] = fmaf(q[i][d * 4 + 3], k.w, fmaf(q[i][d * 4 + 2], k.z, fmaf(q[i][d * 4 + 1], k.y, fmaf(q[i][d * 4], k.x, s[i * KB + b]))));
                }
            }
            fold<L / 2, 1, L>(s, me);
            const int pos = p + b0 + kb;
            const bool valid = pos >= lo && pos <= hi;
            // ref solo cambia si una puntuación la supera mucho: casi nunca hay que reescalar lo acumulado.
            if (__any_sync(~0u, valid && s[0] > ref + 40.0f)) {
                mail[own] = valid ? s[0] : -3e38f;
                __syncwarp();
                float top = ref;
                UNROLL for (int b = 0; b < KB; ++b) top = fmaxf(top, mail[qi * KB + b]);
                const float f = expf(ref - top);
                ref = top;
                sum *= f;
                __syncwarp();
                mail[own] = f;
                __syncwarp();
                UNROLL for (int i = 0; i < QR; ++i) { const float g = mail[i * KB]; UNROLL for (int d = 0; d < 16; ++d) o[i][d] *= g; }
                __syncwarp();
            }
            const float e = valid ? expf(s[0] - ref) : 0.0f;
            sum += e;
            mail[own] = e;
            __syncwarp();
            float w[L];
            UNROLL for (int i = 0; i < L / 4; ++i) { const float4 v = sp[wp][team][i]; w[i * 4] = v.x; w[i * 4 + 1] = v.y; w[i * 4 + 2] = v.z; w[i * 4 + 3] = v.w; }
            __syncwarp();
            UNROLL for (int b = 0; b < KB; ++b) UNROLL for (int d = 0; d < 4; ++d) {
                const float4 v = sv[b0 + b][d * L + me];
                UNROLL for (int i = 0; i < QR; ++i) {
                    const float e = w[i * KB + b];
                    o[i][d * 4] = fmaf(e, v.x, o[i][d * 4]);
                    o[i][d * 4 + 1] = fmaf(e, v.y, o[i][d * 4 + 1]);
                    o[i][d * 4 + 2] = fmaf(e, v.z, o[i][d * 4 + 2]);
                    o[i][d * 4 + 3] = fmaf(e, v.w, o[i][d * 4 + 3]);
                }
            }
        }
        __syncthreads();
    }
    mail[own] = sum;
    __syncwarp();
    UNROLL for (int i = 0; i < QR; ++i) {
        float t = 0;
        UNROLL for (int b = 0; b < KB; ++b) t += mail[i * KB + b];
        const int r = row + i;
        if (r >= rows) continue;
        const float inv = t > 0 ? 1.0f / t : 0.0f;
        float4* to = (float4*)(a.out + (size_t)(r / per) * a.os + (kvh * per + r % per) * D) + me;
        UNROLL for (int d = 0; d < 4; ++d) to[d * L] = make_float4(o[i][d * 4] * inv, o[i][d * 4 + 1] * inv, o[i][d * 4 + 2] * inv, o[i][d * 4 + 3] * inv);
    }
}
#define ATTN(D, FQ, FK, MQ, TILE) \
    KERNEL attn_few_##D(Attn a) { attn_few<D / 32, FQ, FK>(a); } \
    KERNEL attn_many_##D(Attn a) { attn_many<D, MQ, TILE>(a); }
ATTN(64, 4, 8, 4, 16)
ATTN(128, 2, 16, 4, 16)
ATTN(256, 2, 8, 4, 16)
ATTN(512, 2, 8, 4, 8)

// Atención del programa de un solo lanzamiento: cada warp lleva una consulta y una parte de sus claves, y
// deja su suma parcial. attn_join junta las partes. Usa pocos registros para que quepan más bloques.
INL int attn_parts(const Attn& a, int n, int p0, int warps) {
    const int cap = a.cap < (1 << 29) ? p0 + a.cap : a.cap, last = min(p0 + n - 1, cap) + 1;
    return max(1, min((min(last, a.window > 0 ? a.window : last) + 15) >> 4, warps / (n * a.heads)));
}
template <int D> INL void attn_part(const Attn& a, int n, int p0, int W, int warps) {
    constexpr int DS = D / 32, KB = D == 512 ? 4 : 8;
    const int lane = threadIdx.x & 31, rows = n * a.heads, parts = attn_parts(a, n, p0, warps);
    if (W >= rows * parts) return;
    const int row = W % rows, part = W / rows, tok = row / a.heads, h = row % a.heads, kvh = h / (a.heads / a.kv);
    const int hi = min(p0 + tok, a.cap < (1 << 29) ? p0 + a.cap : a.cap), lo = a.window > 0 ? max(0, p0 + tok - a.window + 1) : 0;
    const int len = (hi - lo + parts) / parts, from = lo + part * len, to = min(hi, from + len - 1);
    float q[DS], o[DS], top = -3e38f, sum = 0;
    UNROLL for (int d = 0; d < DS; ++d) { q[d] = ld<true>(a.q + (size_t)tok * a.qs + (h * 32 + lane) * DS + d) * a.scale; o[d] = 0; }
    for (int p = from; p <= to; p += KB) {
        uint w[KB][DS / 2];
        float s[KB];
        auto at = [&](int b) { return (((size_t)(min(p + b, to) % a.ring) * a.kv + kvh) * 32 + lane) * DS; };
        UNROLL for (int b = 0; b < KB; ++b) halves<DS>(a.k + at(b), w[b]);
        UNROLL for (int b = 0; b < KB; ++b) {
            float k[DS];
            widen<DS>(w[b], k);
            s[b] = 0;
            UNROLL for (int d = 0; d < DS; ++d) s[b] = fmaf(q[d], k[d], s[b]);
        }
        UNROLL for (int b = 0; b < KB; ++b) halves<DS>(a.v + at(b), w[b]);
        fold<KB / 2, 1, 32>(s, lane);
        const float own = s[0];
        float e[KB], best = top;
        UNROLL for (int b = 0; b < KB; ++b) {
            int src = 0;
            UNROLL for (int bit = 1, h = KB >> 1; h; bit <<= 1, h >>= 1) if (b & h) src |= bit;
            e[b] = __shfl_sync(~0u, own, src);
            if (p + b > to) e[b] = -3e38f;
            best = fmaxf(best, e[b]);
        }
        const float keep = expf(top - best);
        sum *= keep;
        UNROLL for (int d = 0; d < DS; ++d) o[d] *= keep;
        UNROLL for (int b = 0; b < KB; ++b) {
            const float x = e[b] < -2e38f ? 0.0f : expf(e[b] - best);
            float v[DS];
            widen<DS>(w[b], v);
            sum += x;
            UNROLL for (int d = 0; d < DS; ++d) o[d] = fmaf(x, v[d], o[d]);
        }
        top = best;
    }
    float* to_ = a.part + (size_t)W * D + lane * DS;
    UNROLL for (int d = 0; d < DS; ++d) to_[d] = o[d];
    if (lane == 0) *(float2*)(a.part + (size_t)warps * D + W * 2) = make_float2(top, sum);
}
// Une las partes de 32 componentes de una cabeza y las deja en int8 para la matriz de salida.
INL void attn_join(const Attn& a, int n, int p0, int id, int warps, int D) {
    const int rows = n * a.heads, parts = attn_parts(a, n, p0, warps);
    const bool in = id < rows * (D / 32);
    const int from = in ? id : 0, row = from / (D / 32), c = from % (D / 32);
    const float2* st = (const float2*)(a.part + (size_t)warps * D);
    float top = -3e38f, sum = 0, v[16], p[16];
    const int half = threadIdx.x & 1;
    for (int i = 0; i < parts; ++i) top = fmaxf(top, ld<true>(st + i * rows + row).x);
    UNROLL for (int i = 0; i < 16; ++i) v[i] = 0;
    for (int i = 0; i < parts; ++i) {
        const float2 s = ld<true>(st + i * rows + row);
        const float f = expf(s.x - top);
        sum += s.y * f;
        load16<true>(a.part + (size_t)(i * rows + row) * D + c * 32 + half * 16, p);
        UNROLL for (int j = 0; j < 16; ++j) v[j] = fmaf(p[j], f, v[j]);
    }
    const float inv = sum > 0 ? 1.0f / sum : 0.0f;
    UNROLL for (int i = 0; i < 16; ++i) v[i] *= inv;
    store(in, v, id, half, a.x, a.side, a.xf);
}

// ---------------------------------------------------------------- salida

// El mayor logit de cada tramo del vocabulario y la suma de exp(l - mayor); la CPU junta los tramos.
struct Best { float p; int id; float sum; int pad; };
struct Argmax { const float* logits; Best* out; int stride, vocab, span, pad; };
template <bool CG> INL void argmax_body(const Argmax& a, int part, int row, int parts, Best* sh, float* total) {
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, from = part * a.span + threadIdx.x, end = min(a.vocab, (part + 1) * a.span);
    const float* l = a.logits + (size_t)row * a.stride;
    float p = -3e38f;
    int id = -1;
    for (int i = from; i < end; i += 256) { const float v = ld<CG>(l + i); if (v > p) { p = v; id = i; } }
    for (int b = 16; b; b >>= 1) {
        const float q = __shfl_xor_sync(~0u, p, b);
        const int j = __shfl_xor_sync(~0u, id, b);
        if (q > p || (q == p && (uint)j < (uint)id)) { p = q; id = j; }
    }
    if (!lane) { sh[wp].p = p; sh[wp].id = id; }
    __syncthreads();
    Best b = sh[0];
    for (int i = 1; i < 8; ++i) if (sh[i].p > b.p || (sh[i].p == b.p && (uint)sh[i].id < (uint)b.id)) { b.p = sh[i].p; b.id = sh[i].id; }
    float s = 0;
    for (int i = from; i < end; i += 256) s += expf(ld<CG>(l + i) - b.p);
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    if (!lane) total[wp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; ++i) s += total[i];
        b.sum = s;
        b.pad = 0;
        a.out[row * parts + part] = b;
    }
}
KERNEL argmax(Argmax a) {
    __shared__ Best sh[8];
    __shared__ float total[8];
    argmax_body<false>(a, blockIdx.x, blockIdx.y, gridDim.x, sh, total);
}

// ---------------------------------------------------------------- programa de un solo lanzamiento

// Todos los bloques siguen en la GPU de principio a fin y recorren juntos la lista de operaciones, con
// una barrera propia entre ellas. Cuesta mucho menos que lanzar un kernel por operación. Necesita
// lanzamiento cooperativo: el driver garantiza que los bloques están todos en marcha a la vez.
enum { OP_MUL = 0, OP_RESID, OP_ACT, OP_HEADS, OP_ATTN, OP_JOIN, OP_PLE, OP_ARGMAX };
struct Op {
    int kind, form, units, sync;            // form: formato de la matriz o tamaño de cabeza
    union { Mul mul; Resid resid; Act act; Heads heads; Attn attn; Ple ple; Argmax argmax; uint4 raw[11]; };
};
template <int K> INL void program(const Op* ops, int count, int p0, uint base, uint* bar, long long* times) {
    __shared__ float sh[8 * K < 16 ? 16 : 8 * K][32];
    __shared__ uint4 slots[2][sizeof(Op) / 16];
    const int G = gridDim.x, B = blockIdx.x, tid = threadIdx.x, wp = tid >> 5, warps = G * 8;
    auto fetch = [&](int i) { if (tid < (int)(sizeof(Op) / 16) && i < count) slots[i & 1][tid] = ((const uint4*)(ops + i))[tid]; };
    fetch(0);
    __syncthreads();
    for (int i = 0; i < count; ++i) {
        fetch(i + 1);                       // la siguiente operación llega mientras se hace esta
        const Op& op = *(const Op*)slots[i & 1];
        switch (op.kind) {
        case OP_MUL:
            for (int u = B; u < op.units; u += G) {
                const int g = u % op.mul.m.groups, seg = u / op.mul.m.groups;
                switch (op.form) {
                case Q4: unit<Q4, K, true>(op.mul, g, seg, sh); break;
                case Q4K: unit<Q4K, K, true>(op.mul, g, seg, sh); break;
                case Q5K: unit<Q5K, K, true>(op.mul, g, seg, sh); break;
                case Q6K: unit<Q6K, K, true>(op.mul, g, seg, sh); break;
                case Q8: unit<Q8, K, true>(op.mul, g, seg, sh); break;
                default: unit<F16, K, true>(op.mul, g, seg, sh); break;
                }
                __syncthreads();
            }
            break;
        case OP_RESID: if (B < K) resid_body<true>(op.resid, B, sh[0]); break;
        case OP_ACT: for (int at = 0, all = K * op.act.chunks; at < all; at += 128 * G) { const int id = at + (tid >> 1) * G + B; act_body<true>(op.act, id, id < all); } break;
        case OP_HEADS: for (int id = wp * G + B; id < op.units; id += warps) heads_body<true>(op.heads, id, p0); break;
        case OP_ATTN: {
            const int W = wp * G + B;
            switch (op.form) {
            case 64: attn_part<64>(op.attn, K, p0, W, warps); break;
            case 128: attn_part<128>(op.attn, K, p0, W, warps); break;
            case 256: attn_part<256>(op.attn, K, p0, W, warps); break;
            default: attn_part<512>(op.attn, K, p0, W, warps); break;
            }
            break;
        }
        case OP_JOIN: for (int at = 0, all = K * op.attn.heads * op.form / 32; at < all; at += 128 * G) attn_join(op.attn, K, p0, at + (tid >> 1) * G + B, warps, op.form); break;
        case OP_PLE: for (int id = wp * G + B; id < op.units; id += warps) ple_body<true>(op.ple, id); break;
        default:
            for (int u = B; u < op.units; u += G) {
                argmax_body<true>(op.argmax, u % (op.units / K), u / (op.units / K), op.units / K, (Best*)sh[0], sh[8]);
                __syncthreads();
            }
        }
        if (op.sync) __threadfence();
        __syncthreads();
        if (op.sync) {
            base += G;
            if (tid == 0) {
                atomicAdd(bar, 1);
                // Si algún bloque no llega en unos 10 s, error en vez de dejar la GPU colgada.
                for (const long long t = clock64(); (int)(*(volatile uint*)bar - base) < 0;) if (clock64() - t > 15000000000LL) __trap();
                if (times && B == 0) times[i] = clock64();
            }
            __syncthreads();
        }
    }
}
#define PROGRAM(K) KERNEL program_##K(const Op* ops, int count, int p0, uint base, uint* bar, long long* times) { program<K>(ops, count, p0, base, bar, times); }
PROGRAM(1) PROGRAM(2) PROGRAM(3) PROGRAM(4) PROGRAM(5) PROGRAM(6) PROGRAM(7) PROGRAM(8)
