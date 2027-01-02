// Kernels de Qwen4 MoE con pesos Strata. Se compilan a qwen4.ptx con kernels/build.py.
//
// Un peso Strata va en superbloques de 256 con una escala f16 y cuatro correcciones de 8 bits (una por cada 64). Aquí
// las filas van en grupos de 32, una por carril, y cada superbloque en planos: así un warp lee 512 bytes seguidos.
// Las matrices están guardadas con sus columnas giradas por Hadamard de 128, y por eso se gira también la activación.
//
// Pascal: antes de un shfl los carriles no pueden haberse separado, así que todos participan siempre.
#include <cuda_fp16.h>

typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
#define KERNEL extern "C" __global__ void
#define INL __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#define LANE (threadIdx.x & 31)
#define WARP (threadIdx.x >> 5)

enum { S15 = 1, S2 = 2, S3 = 3, S4 = 4, S5 = 5, S6 = 6, E8P = 7, S8 = 8 };
constexpr int D = 2048, HC = 4, TOP = 8, PAIRS = TOP + 1;

INL constexpr int quads(int c) { return c == S15 ? 3 : c == S2 || c == E8P ? 4 : c == S8 ? 16 : 2 * c; }
// Los códigos se guardan sin signo: peso = (q - mitad) * escala.
INL constexpr float middle(int c) { return c == S15 ? 1.0f : c == S2 ? 1.5f : c == S3 ? 3.5f : c == S4 ? 7.5f : c == S5 ? 15.5f : c == S6 ? 31.5f : c == E8P ? 8.0f : 0.0f; }

// dp4a devuelve enteros; con esta base el resultado se lee como float sin convertir (cvt va a 1/4 de velocidad).
#define MAGIC 0x4B400000
INL float fromi(int i) { return __int_as_float(i) - 12582912.0f; }
INL float h2f(ushort h) { return __half2float(*(const __half*)&h); }
INL ushort f2h(float f) { __half h = __float2half_rn(f); return *(ushort*)&h; }
INL float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
INL float silu(float x) { return x * sigmoid(x); }
INL float sum32(float v) { UNROLL for (int b = 16; b; b >>= 1) v += __shfl_xor_sync(~0u, v, b); return v; }
INL float max32(float v) { UNROLL for (int b = 16; b; b >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, b)); return v; }
INL float4 get4(const float* p, int i) { return ((const float4*)p)[i]; }

struct Mat {
    const uint4* a;     // [grupo][superbloque][plano][carril]
    const uint* u;      // correcciones de escala
    const uint* e;      // últimos 16 pesos de S1.5
    const ushort* d;    // escala
    int code, groups, sbs, pad;
};
INL Mat view(const char* p, int code, int groups, int sbs) {
    Mat m;
    const size_t n = (size_t)groups * sbs * 32;
    m.a = (const uint4*)p; p += n * 16 * quads(code);
    m.u = (const uint*)p; p += n * 4;
    m.e = (const uint*)p; if (code == S15) p += n * 4;
    m.d = (const ushort*)p;
    m.code = code; m.groups = groups; m.sbs = sbs;
    return m;
}

INL void nibbles(uint4 v, uint* w) {
    const uint p[4] = {v.x, v.y, v.z, v.w};
    UNROLL for (int i = 0; i < 4; ++i) { w[2 * i] = p[i] & 0x0F0F0F0Fu; w[2 * i + 1] = (p[i] >> 4) & 0x0F0F0F0Fu; }
}
// Los 64 pesos de la parte h de un superbloque, en 16 palabras de 4 bytes.
// `b`: los planos de bits altos (o de signos).
INL constexpr int high(int c) { return c == S5 || c == S6 ? 8 : c == S3 ? 4 : c == E8P ? 2 : 0; }
template <int C> INL void unpack(const uint4* a, const uint4* b, const uint4* t, uint e, int h, const uint2* tab, uint* w) {
    const int lane = LANE;
    if (C == S8) UNROLL for (int i = 0; i < 4; ++i) { const uint4 v = a[(4 * h + i) * 32 + lane]; w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w; }
    if (C == S4 || C == S5 || C == S6) { nibbles(a[2 * h * 32 + lane], w); nibbles(a[(2 * h + 1) * 32 + lane], w + 8); }
    if (C == S6) {
        const uint4 v = b[h * 32 + lane];
        const uint p[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int i = 0; i < 16; ++i) { const int k = 2 * (i & 3); w[i] |= k < 4 ? (p[i >> 2] << (4 - k)) & 0x30303030u : (p[i >> 2] >> (k - 4)) & 0x30303030u; }
    }
    if (C == S2 || C == S3) {
        const uint4 v = a[h * 32 + lane];
        const uint p[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int i = 0; i < 16; ++i) w[i] = (p[i >> 2] >> (2 * (i & 3))) & 0x03030303u;
    }
    if (C == S3 || C == S5) {
        const uint4 v = b[(h >> 1) * 32 + lane];
        const uint p[2] = {h & 1 ? v.z : v.x, h & 1 ? v.w : v.y};
        UNROLL for (int i = 0; i < 16; ++i) w[i] |= ((p[i >> 3] >> (i & 7)) & 0x01010101u) << (C == S3 ? 2 : 4);
    }
    if (C == S15) {
        // Cinco cifras en base 3 por byte, guardadas como fracción: multiplicar por 3 saca la siguiente por arriba.
        UNROLL for (int j = 0; j < 3; ++j) {
            const int i = 3 * h + j;
            const uint4 v = t[i >> 2];
            const uint p = (i & 3) == 0 ? v.x : (i & 3) == 1 ? v.y : (i & 3) == 2 ? v.z : v.w;
            uint lo = p & 0x00FF00FFu, hi = (p >> 8) & 0x00FF00FFu;
            UNROLL for (int k = 0; k < 5; ++k) {
                lo = (lo << 1) + lo; hi = (hi << 1) + hi;
                w[5 * j + k] = ((lo >> 8) & 0x00030003u) | (hi & 0x03000300u);
                lo &= 0x00FF00FFu; hi &= 0x00FF00FFu;
            }
        }
        w[15] = (e >> (2 * h)) & 0x03030303u;
    }
    if (C == E8P) {
        const uint4 v = a[(h >> 1) * 32 + lane], g = b[(h >> 1) * 32 + lane];
        const uint p[2] = {h & 1 ? v.z : v.x, h & 1 ? v.w : v.y}, s[2] = {h & 1 ? g.z : g.x, h & 1 ? g.w : g.y};
        UNROLL for (int i = 0; i < 8; ++i) {
            const uint2 m = tab[(p[i >> 2] >> (8 * (i & 3))) & 255];
            uint n0 = (s[i >> 2] >> (2 * (i & 3))) & 0x01010101u, n1 = (s[i >> 2] >> (2 * (i & 3) + 1)) & 0x01010101u;
            n0 = (n0 << 3) - n0; n1 = (n1 << 3) - n1;       // 7 en los negativos: (m ^ 7) + 8 - 7 = 8 - m
            w[2 * i] = (m.x ^ n0) + 0x08080808u - n0;
            w[2 * i + 1] = (m.y ^ n1) + 0x08080808u - n1;
        }
    }
}
// Producto de R grupos de filas desde el g (la fila de este carril en cada uno) con K vectores, en los superbloques [s0, s1).
// Con R > 1 cada activación se carga una vez para todos: al leer, son las cargas y no las cuentas lo que frena.
template <int C, int K, int R> INL void rows(const Mat& m, const int4* x, const float2* z, int g, int s0, int s1, const uint2* tab, float (*acc)[K], const int* which) {
    const int lane = LANE;
    for (int s = s0; s < s1; ++s) {
        const uint4* a[R];
        uint4 t[R][3];
        uint e[R], u[R];
        float d[R];
        UNROLL for (int r = 0; r < R; ++r) {
            const int at = (g + r) * m.sbs + s;
            a[r] = m.a + at * quads(C) * 32;
            e[r] = 0;
            if (C == S15) { UNROLL for (int i = 0; i < 3; ++i) t[r][i] = a[r][i * 32 + lane]; e[r] = m.e[at * 32 + lane]; }
            u[r] = m.u[at * 32 + lane];
            d[r] = h2f(m.d[at * 32 + lane]) * (1.0f / 255.0f);
        }
        UNROLL for (int h = 0; h < 4; ++h) {
            uint w[R][16];
            float scale[R];
            UNROLL for (int r = 0; r < R; ++r) { unpack<C>(a[r], a[r] + high(C) * 32, t[r], e[r], h, tab, w[r]); scale[r] = d[r] * (float)((u[r] >> (8 * h)) & 255); }
            UNROLL for (int k = 0; k < K; ++k) {
                int sum[R];
                UNROLL for (int r = 0; r < R; ++r) sum[r] = MAGIC;
                UNROLL for (int i = 0; i < 4; ++i) {
                    const int4 v = x[(which[k] * m.sbs + s) * 16 + h * 4 + i];
                    UNROLL for (int r = 0; r < R; ++r) {
                        sum[r] = __dp4a((int)w[r][4 * i], v.x, sum[r]); sum[r] = __dp4a((int)w[r][4 * i + 1], v.y, sum[r]);
                        sum[r] = __dp4a((int)w[r][4 * i + 2], v.z, sum[r]); sum[r] = __dp4a((int)w[r][4 * i + 3], v.w, sum[r]);
                    }
                }
                const float2 q = z[(which[k] * m.sbs + s) * 4 + h];
                UNROLL for (int r = 0; r < R; ++r) {
                    float f = fromi(sum[r]) * q.x;
                    if (C != S8) f -= middle(C) * q.y;
                    acc[r][k] += scale[r] * f;
                }
            }
        }
    }
}
INL void table(const uint4* from, uint2* tab) { if (threadIdx.x < 128) ((uint4*)tab)[threadIdx.x] = from[threadIdx.x]; __syncthreads(); }

struct Mul { Mat m; const int4* x; const float2* z; float* out; const uint4* e8p; int stride, segs; };
// Cada warp hace una parte de las columnas de un grupo de filas; las partes de un grupo caen en el mismo bloque.
template <int C, int K> INL void mv(const Mul& a) {
    __shared__ float sh[8][K][32];
    __shared__ __align__(16) uint2 tab[C == E8P ? 256 : 2];
    if (C == E8P) table(a.e8p, tab);
    const int lane = LANE, wp = WARP, u = blockIdx.x * 8 + wp, g = u / a.segs, seg = u % a.segs, k0 = blockIdx.y * K;
    float all[1][K], *acc = all[0];
    int at[K];
    UNROLL for (int k = 0; k < K; ++k) { acc[k] = 0; at[k] = k0 + k; }
    if (g < a.m.groups) rows<C, K, 1>(a.m, a.x, a.z, g, a.m.sbs * seg / a.segs, a.m.sbs * (seg + 1) / a.segs, tab, all, at);
    if (a.segs > 1) {
        UNROLL for (int k = 0; k < K; ++k) sh[wp][k][lane] = acc[k];
        __syncthreads();
        if (seg) return;
        UNROLL for (int k = 0; k < K; ++k) for (int s = 1; s < a.segs; ++s) acc[k] += sh[wp + s][k][lane];
    }
    if (g < a.m.groups) UNROLL for (int k = 0; k < K; ++k) a.out[(size_t)(k0 + k) * a.stride + g * 32 + lane] = acc[k];
}
#define MV(C, K) KERNEL mv_##C##_##K(Mul a) { mv<C, K>(a); }
#define MVS(C) MV(C, 1) MV(C, 2) MV(C, 3) MV(C, 4) MV(C, 5) MV(C, 6) MV(C, 7) MV(C, 8)
MVS(1) MVS(2) MVS(3) MVS(4) MVS(5) MVS(6) MVS(7) MVS(8)

// Lo mismo para muchos vectores: 8 grupos de filas por 64 vectores en cada bloque y cada warp, 8 vectores. Pesos y
// activaciones pasan por la memoria compartida de 64 en 64 pesos, y lo siguiente se pide antes de calcular lo actual.
struct Many { Mat m; const int4* x; const float2* z; float* out; const uint4* e8p; int stride, n; };
// Planos que hacen falta para los 64 pesos h: primero `low` y luego uno de los altos.
INL constexpr int lows(int c) { return c == S15 ? 3 : c == S8 ? 4 : c == S4 || c == S5 || c == S6 ? 2 : 1; }
INL constexpr int firsts(int c, int h) { return c == S15 ? 0 : c == S8 ? 4 * h : c == S4 || c == S5 || c == S6 ? 2 * h : c == E8P ? h >> 1 : h; }
INL constexpr int seconds(int c, int h) { return c == S6 ? 8 + h : c == S5 ? 8 + (h >> 1) : c == S3 ? 4 + (h >> 1) : c == E8P ? 2 + (h >> 1) : -1; }
template <int C> INL void mm(const Many& a) {
    constexpr int R = 8, K = 8, L = lows(C), P = L + (high(C) ? 1 : 0);
    __shared__ __align__(16) uint4 sw[R][P][32];
    __shared__ __align__(16) int4 sx[4][64];
    __shared__ __align__(16) uint2 tab[C == E8P ? 256 : 2];
    __shared__ float2 sz[64];
    __shared__ float ss[R][32];
    __shared__ uint se[C == S15 ? R : 1][32];
    if (C == E8P) table(a.e8p, tab);
    const int tid = threadIdx.x, lane = LANE, wp = WARP, g0 = blockIdx.x * R, k0 = blockIdx.y * 64;
    const Mat& m = a.m;
    const int n = min(a.n - k0, 64), steps = m.sbs * 4, g = g0 + wp;
    float acc[R][K];
    UNROLL for (int r = 0; r < R; ++r) UNROLL for (int k = 0; k < K; ++k) acc[r][k] = 0;
    uint4 w0[P];
    int4 x0;
    float2 z0;
    float s0;
    uint e0;
    auto fetch = [&](int i) {
        const int s = i >> 2, h = i & 3, at = g * m.sbs + s;
        const bool real = g < m.groups;
        UNROLL for (int p = 0; p < P; ++p) w0[p] = real ? m.a[(at * quads(C) + (p < L ? firsts(C, h) + p : seconds(C, h))) * 32 + lane] : make_uint4(0, 0, 0, 0);
        s0 = real ? h2f(m.d[at * 32 + lane]) * (1.0f / 255.0f) * (float)((m.u[at * 32 + lane] >> (8 * h)) & 255) : 0.0f;
        if (C == S15) e0 = real ? m.e[at * 32 + lane] : 0;
        const int k = tid & 63;
        x0 = make_int4(0, 0, 0, 0);
        z0 = make_float2(0, 0);
        if (k < n) {
            x0 = a.x[((size_t)(k0 + k) * m.sbs + s) * 16 + h * 4 + (tid >> 6)];
            if (tid < 64) z0 = a.z[((size_t)(k0 + k) * m.sbs + s) * 4 + h];
        }
    };
    fetch(0);
    for (int i = 0; i < steps; ++i) {
        const int h = i & 3;
        UNROLL for (int p = 0; p < P; ++p) sw[wp][p][lane] = w0[p];
        ss[wp][lane] = s0;
        if (C == S15) se[C == S15 ? wp : 0][lane] = e0;
        sx[tid >> 6][tid & 63] = x0;
        if (tid < 64) sz[tid] = z0;
        __syncthreads();
        if (i + 1 < steps) fetch(i + 1);
        float2 z[K];
        UNROLL for (int k = 0; k < K; ++k) z[k] = sz[wp * K + k];
        UNROLL for (int half = 0; half < 2; ++half) {
            int4 x[K][2];
            UNROLL for (int k = 0; k < K; ++k) UNROLL for (int q = 0; q < 2; ++q) x[k][q] = sx[half * 2 + q][wp * K + k];
            UNROLL for (int r = 0; r < R; ++r) {
                uint w[16];
                uint4 t[3];
                if (C == S15) UNROLL for (int q = 0; q < 3; ++q) t[q] = sw[r][q][lane];
                const uint4* p = (const uint4*)sw[r];
                // `unpack` cuenta los planos desde el principio del superbloque y aquí solo están los de h.
                if (C == S15) unpack<C>(p, p, t, se[C == S15 ? r : 0][lane], h, tab, w);
                else {
                    const int odd = C == S3 || C == S5 || C == E8P ? h & 1 : 0;
                    unpack<C>(C == S3 ? p - odd * 32 : C == S5 ? p - 2 * odd * 32 : p, p + L * 32, t, 0, odd, tab, w);
                }
                const float scale = ss[r][lane];
                UNROLL for (int k = 0; k < K; ++k) {
                    int sum = MAGIC;
                    UNROLL for (int q = 0; q < 2; ++q) {
                        const int at = half * 8 + q * 4;
                        sum = __dp4a((int)w[at], x[k][q].x, sum); sum = __dp4a((int)w[at + 1], x[k][q].y, sum);
                        sum = __dp4a((int)w[at + 2], x[k][q].z, sum); sum = __dp4a((int)w[at + 3], x[k][q].w, sum);
                    }
                    float f = fromi(sum) * z[k].x;
                    if (C != S8 && !half) f -= middle(C) * z[k].y;
                    acc[r][k] += scale * f;
                }
            }
        }
        __syncthreads();
    }
    UNROLL for (int r = 0; r < R; ++r) if (g0 + r < m.groups) UNROLL for (int k = 0; k < K; ++k)
        if (wp * K + k < n) a.out[(size_t)(k0 + wp * K + k) * a.stride + (g0 + r) * 32 + lane] = acc[r][k];
}
#define MM(C) KERNEL mm_##C(Many a) { mm<C>(a); }
MM(1) MM(2) MM(3) MM(4) MM(5) MM(6) MM(7) MM(8)

// Matriz f16 sin girar: 8 pesos por carril y plano.
struct Mulf { const uint4* a; const float* x; float* out; int groups, planes, stride, xstride; };
template <int K> INL void mf(const Mulf& a) {
    __shared__ float sh[8][K][32];
    const int lane = LANE, wp = WARP, g = blockIdx.x, n = a.planes >> 3, k0 = blockIdx.y * K;
    float acc[K];
    UNROLL for (int k = 0; k < K; ++k) acc[k] = 0;
    for (int c = wp * n; c < (wp + 1) * n; ++c) {
        const uint4 v = a.a[(g * a.planes + c) * 32 + lane];
        const float w0 = h2f((ushort)v.x), w1 = h2f((ushort)(v.x >> 16)), w2 = h2f((ushort)v.y), w3 = h2f((ushort)(v.y >> 16));
        const float w4 = h2f((ushort)v.z), w5 = h2f((ushort)(v.z >> 16)), w6 = h2f((ushort)v.w), w7 = h2f((ushort)(v.w >> 16));
        UNROLL for (int k = 0; k < K; ++k) {
            const float4* x = (const float4*)(a.x + (size_t)(k0 + k) * a.xstride);
            const float4 p = x[2 * c], q = x[2 * c + 1];
            acc[k] += w0 * p.x + w1 * p.y + w2 * p.z + w3 * p.w + w4 * q.x + w5 * q.y + w6 * q.z + w7 * q.w;
        }
    }
    UNROLL for (int k = 0; k < K; ++k) sh[wp][k][lane] = acc[k];
    __syncthreads();
    if (wp) return;
    UNROLL for (int k = 0; k < K; ++k) {
        UNROLL for (int i = 1; i < 8; ++i) acc[k] += sh[i][k][lane];
        a.out[(size_t)(k0 + k) * a.stride + g * 32 + lane] = acc[k];
    }
}
KERNEL mf_1(Mulf a) { mf<1>(a); }
KERNEL mf_8(Mulf a) { mf<8>(a); }

// Gira 128 valores (4 por carril) y los pasa a int8, con una escala cada 64 y la suma que pide el punto medio de los pesos.
INL void prepare(float4 f, uint* x, float2* z) {
    const int lane = LANE;
    float a = f.x + f.y, b = f.x - f.y, c = f.z + f.w, d = f.z - f.w;
    float v[4] = {a + c, b + d, a - c, b - d};
    UNROLL for (int bit = 1; bit < 32; bit <<= 1) UNROLL for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor_sync(~0u, v[i], bit);
        v[i] = lane & bit ? o - v[i] : o + v[i];
    }
    float top = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    UNROLL for (int bit = 8; bit; bit >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, bit));
    const float inv = top > 0 ? 127.0f / top : 0.0f, step = top * (0.08838834764831845f / 127.0f);
    int q[4], sum = 0;
    UNROLL for (int i = 0; i < 4; ++i) { q[i] = __float2int_rn(v[i] * inv); sum += q[i]; }
    UNROLL for (int bit = 8; bit; bit >>= 1) sum += __shfl_xor_sync(~0u, sum, bit);
    x[lane] = (q[0] & 255) | (q[1] & 255) << 8 | (q[2] & 255) << 16 | (uint)q[3] << 24;
    if (!(lane & 15)) z[lane >> 4] = make_float2(step, step * (float)sum);
}
INL float dot4(float4 a) { return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }
INL float4 mul4(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
INL float4 gain4(float4 a, float s, float4 w) { return make_float4(a.x * s * (1 + w.x), a.y * s * (1 + w.y), a.z * s * (1 + w.z), a.w * s * (1 + w.w)); }
// Suma sobre los `warps` primeros warps de cada tramo del bloque.
INL float across(float s, float* sh, int warps) {
    const int wp = WARP;
    s = sum32(s);
    if (!LANE) sh[wp] = s;
    __syncthreads();
    s = 0;
    for (int i = 0; i < warps; ++i) s += sh[wp / warps * warps + i];
    return s;
}

// Hiperconexiones: el residuo son 4 corrientes. Suma la salida del bloque anterior (en `parts` sumandos con peso) y
// normaliza cada corriente para la mezcla siguiente.
struct Mix { float* x; const float* y; const float* wy; const float* inject; const float* norm; float* xn; uint* q; float2* z; int parts, istride, pad0, pad1; };
KERNEL mix(Mix a) {
    __shared__ float sh[16];
    const int tid = threadIdx.x, s = blockIdx.x, t = blockIdx.y, at = (t * HC + s) * (D / 4) + tid;
    float4 v = ((float4*)a.x)[at];
    if (a.y) {
        float4 y = make_float4(0, 0, 0, 0);
        for (int p = 0; p < a.parts; ++p) {
            const float4 o = get4(a.y, (t * a.parts + p) * (D / 4) + tid);
            const float w = a.wy ? a.wy[t * a.parts + p] : 1.0f;
            y.x += o.x * w; y.y += o.y * w; y.z += o.z * w; y.w += o.w * w;
        }
        const float w = 2.0f * sigmoid(a.inject[t * a.istride + s] * 0.25f);
        v.x += y.x * w; v.y += y.y * w; v.z += y.z * w; v.w += y.w * w;
        ((float4*)a.x)[at] = v;
    }
    const float r = rsqrtf(across(dot4(v), sh, 16) * (1.0f / D) + 1e-6f);
    v = gain4(v, r, get4(a.norm, s * (D / 4) + tid));
    ((float4*)a.xn)[at] = v;
    prepare(v, a.q + (at & ~31), a.z + (at >> 5) * 2);
}
KERNEL low(const float* in, uint* q, float2* z, int stride) {
    const int tid = threadIdx.x, t = blockIdx.x;
    const float4 v = ((const float4*)(in + t * stride))[tid];
    prepare(make_float4(silu(v.x * 0.25f), silu(v.y * 0.25f), silu(v.z * 0.25f), silu(v.w * 0.25f)), q + t * 64 + (tid & ~31), z + t * 4 + WARP * 2);
}
KERNEL gate(const float* xn, const float* g, float* out, uint* q, float2* z) {
    const int at = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float4 m = make_float4(0, 0, 0, 0);
    UNROLL for (int s = 0; s < HC; ++s) {
        const int i = (t * HC + s) * (D / 4) + at;
        const float4 v = get4(xn, i), w = get4(g, i);
        m.x += v.x * sigmoid(w.x); m.y += v.y * sigmoid(w.y); m.z += v.z * sigmoid(w.z); m.w += v.w * sigmoid(w.w);
    }
    m = mul4(m, 0.25f);
    const int o = t * (D / 4) + at;
    ((float4*)out)[o] = m;
    prepare(m, q + (o & ~31), z + (o >> 5) * 2);
}

// --- Atención lineal (gated delta net)
// Convolución causal de 4 pasos; q y k salen ya con norma 1.
struct Conv { const float* in; const float* old; float* next; const float4* w; float* out; int stride, n; };
KERNEL conv(Conv a) {
    const int at = blockIdx.x * 1024 + threadIdx.x * 4, t = blockIdx.y;
    auto row = [&](int r) { return r >= 0 ? a.in + (size_t)r * a.stride : a.old + (r + 3) * 8192; };
    float v[4] = {0, 0, 0, 0};
    UNROLL for (int i = 0; i < 4; ++i) {
        const float4 x = get4(row(t - 3 + i) + at, 0);
        const float f[4] = {x.x, x.y, x.z, x.w};
        UNROLL for (int c = 0; c < 4; ++c) v[c] += f[c] * ((const float*)(a.w + at + c))[i];
    }
    if (!t) UNROLL for (int i = 0; i < 3; ++i) ((float4*)(a.next + i * 8192 + at))[0] = get4(row(a.n - 3 + i) + at, 0);
    float4 o = make_float4(silu(v[0]), silu(v[1]), silu(v[2]), silu(v[3]));
    const float s = sum32(dot4(o));
    if (at < 4096) o = mul4(o, rsqrtf(s + 1e-6f) * (at < 2048 ? 0.08838834764831845f : 1.0f));
    ((float4*)(a.out + (size_t)t * 8192 + at))[0] = o;
}
// Un bloque por cabeza; cada hilo lleva una columna del estado 128x128.
struct Delta { const float* c; const float* gates; const float* zin; const float* decay; const float* bias; const float* norm; const float* from; float* state; uint* q; float2* z; int gstride, zstride, n, pad; };
// Va de B en B tokens: el estado se lee una vez para todos (S0), los productos k·k y q·k dan lo que cada token añade a los
// siguientes, y al final se escribe el estado nuevo de una vez.
template <int B> INL void delta(const Delta& a) {
    __shared__ __align__(16) float o[128];
    __shared__ __align__(16) float k[B][128], q[B][128];
    __shared__ float kk[B][B], qk[B][B], sh[4];
    const int tid = threadIdx.x, h = blockIdx.x;
    const float* from = a.from + h * 16384 + tid;
    float* S = a.state + h * 16384 + tid;
    for (int t0 = 0; t0 < a.n; t0 += B) {
        float g[B], be[B], M[B], R[B], e[B], v[B];
        UNROLL for (int b = 0; b < B; ++b) {
            const int t = t0 + b;
            const bool in = t < a.n;
            const float* c = a.c + (size_t)(in ? t : t0) * 8192;
            q[b][tid] = in ? c[(h >> 1) * 128 + tid] : 0.0f;
            k[b][tid] = in ? c[2048 + (h >> 1) * 128 + tid] : 0.0f;
            v[b] = in ? c[4096 + h * 128 + tid] : 0.0f;
            g[b] = 1; be[b] = 0; M[b] = R[b] = e[b] = 0;
            if (in) {
                const float al = a.gates[t * a.gstride + h] + a.bias[h];
                be[b] = sigmoid(a.gates[t * a.gstride + 32 + h]);
                g[b] = __expf(a.decay[h] * (al > 20 ? al : log1pf(__expf(al))));
            }
        }
        __syncthreads();
        if (tid < 2 * B * B) {
            const int x = tid / B % B, y = tid % B;
            const float* f = tid < B * B ? k[x] : q[x];
            float s = 0;
            for (int i = 0; i < 32; ++i) { const float4 v = get4(f, i), w = get4(k[y], i); s += v.x * w.x + v.y * w.y + v.z * w.z + v.w * w.w; }
            (tid < B * B ? kk : qk)[x][y] = s;
        }
        // De 16 en 16 filas: con menos lecturas en vuelo, el hilo pasa el tiempo esperando a la memoria.
        for (int i = 0; i < 128; i += 16) {
            float r[16];
            UNROLL for (int j = 0; j < 16; ++j) r[j] = from[(i + j) * 128];
            UNROLL for (int j = 0; j < 16; j += 4) UNROLL for (int b = 0; b < B; ++b) {
                const float4 x = get4(k[b], (i + j) >> 2), y = get4(q[b], (i + j) >> 2);
                M[b] += r[j] * x.x + r[j + 1] * x.y + r[j + 2] * x.z + r[j + 3] * x.w; R[b] += r[j] * y.x + r[j + 1] * y.y + r[j + 2] * y.z + r[j + 3] * y.w;
            }
        }
        __syncthreads();
        float P = 1;
        UNROLL for (int b = 0; b < B; ++b) {
            float m = P * M[b];
            UNROLL for (int j = 0; j < b; ++j) m += kk[b][j] * e[j];
            const float d = (v[b] - g[b] * m) * be[b];
            UNROLL for (int j = 0; j < b; ++j) e[j] *= g[b];
            e[b] = d;
            P *= g[b];
            float r = P * R[b];
            UNROLL for (int j = 0; j <= b; ++j) r += qk[b][j] * e[j];
            v[b] = r;
        }
        for (int i = 0; i < 128; i += 16) {
            float r[16];
            UNROLL for (int j = 0; j < 16; ++j) r[j] = from[(i + j) * 128];
            UNROLL for (int j = 0; j < 16; j += 4) {
                float s0 = P * r[j], s1 = P * r[j + 1], s2 = P * r[j + 2], s3 = P * r[j + 3];
                UNROLL for (int b = 0; b < B; ++b) { const float4 x = get4(k[b], (i + j) >> 2); s0 += x.x * e[b]; s1 += x.y * e[b]; s2 += x.z * e[b]; s3 += x.w * e[b]; }
                S[(i + j) * 128] = s0; S[(i + j + 1) * 128] = s1; S[(i + j + 2) * 128] = s2; S[(i + j + 3) * 128] = s3;
            }
        }
        from = S;
        UNROLL for (int b = 0; b < B; ++b) {
            const int t = t0 + b;
            if (t >= a.n) break;
            o[tid] = v[b] * rsqrtf(across(v[b] * v[b], sh, 4) * (1.0f / 128) + 1e-6f) * a.norm[tid] * sigmoid(a.zin[(size_t)t * a.zstride + h * 128 + tid]);
            __syncthreads();
            if (tid < 32) prepare(((float4*)o)[tid], a.q + (t * 32 + h) * 32, a.z + (t * 32 + h) * 2);
            __syncthreads();
        }
    }
}
KERNEL delta_1(Delta a) { delta<1>(a); }
KERNEL delta_8(Delta a) { delta<8>(a); }

// --- Atención completa con selección de grupos
// Norma y giro rotatorio de 128 valores seguidos: solo giran los 64 primeros, en parejas i, i + 32.
INL float4 rope(float4 v, const float2* table, bool on) {
    const int lane = LANE;
    const float2* p = table + ((lane & 7) << 2);
    const float4 o = make_float4(__shfl_xor_sync(~0u, v.x, 8), __shfl_xor_sync(~0u, v.y, 8), __shfl_xor_sync(~0u, v.z, 8), __shfl_xor_sync(~0u, v.w, 8));
    if (!on || lane >= 16) return v;
    const float s = lane & 8 ? 1.0f : -1.0f;
    return make_float4(v.x * p[0].x + s * o.x * p[0].y, v.y * p[1].x + s * o.y * p[1].y, v.z * p[2].x + s * o.z * p[2].y, v.w * p[3].x + s * o.w * p[3].y);
}
INL uint2 pack4(float4 v) { return make_uint2(f2h(v.x) | (uint)f2h(v.y) << 16, f2h(v.z) | (uint)f2h(v.w) << 16); }
struct Store { const float *in, *knorm, *qnorm, *iqnorm; const float2* table; ushort *k, *v; float *raw, *q, *iq; int stride, p0; };
// Filas de entrada por token: q y su puerta (8192), k (512), v (512), índice q (512) e índice k (128).
KERNEL keep(Store a) {
    __shared__ float sh[4];
    const int tid = threadIdx.x, t = blockIdx.x, pos = a.p0 + t;
    const float4* in = (const float4*)(a.in + (size_t)t * a.stride + 8192);
    const float2* table = a.table + (size_t)pos * 32;
    float4 k = in[tid];
    k = gain4(k, rsqrtf(across(dot4(k), sh, 2) * (1.0f / 256) + 1e-6f), get4(a.knorm, tid & 63));
    k = rope(k, table, !(WARP & 1));
    ((uint2*)(a.k + (size_t)pos * 512))[tid] = pack4(k);
    ((uint2*)(a.v + (size_t)pos * 512))[tid] = pack4(in[128 + tid]);
    float4 q = in[256 + tid];
    q = gain4(q, rsqrtf(sum32(dot4(q)) * (1.0f / 128) + 1e-6f), get4(a.iqnorm, LANE));
    ((float4*)a.iq)[t * 128 + tid] = rope(q, table, true);
    if (tid < 32) ((float4*)a.raw)[(size_t)pos * 32 + tid] = in[384 + tid];
}
KERNEL pool(const float* raw, const float* norm, const float2* table, float* out, int g0) {
    const int g = g0 + blockIdx.x, lane = LANE;
    float4 m = make_float4(0, 0, 0, 0);
    UNROLL for (int i = 0; i < 4; ++i) { const float4 v = get4(raw, (g * 4 + i) * 32 + lane); m.x += v.x; m.y += v.y; m.z += v.z; m.w += v.w; }
    m = mul4(m, 0.25f);
    m = gain4(m, rsqrtf(sum32(dot4(m)) * (1.0f / 128) + 1e-6f), get4(norm, lane));
    ((float4*)out)[g * 32 + lane] = rope(m, table + (size_t)g * 4 * 32, true);
}
KERNEL query(Store a) {
    __shared__ float sh[8];
    const int tid = threadIdx.x, t = blockIdx.y, h = blockIdx.x * 4 + (tid >> 6);
    float4 q = get4(a.in + (size_t)t * a.stride + h * 512, tid & 63);
    q = gain4(q, rsqrtf(across(dot4(q), sh, 2) * (1.0f / 256) + 1e-6f), get4(a.qnorm, tid & 63));
    ((float4*)a.q)[(t * 16 + h) * 64 + (tid & 63)] = rope(q, a.table + (size_t)(a.p0 + t) * 32, !(WARP & 1));
}
// Puntuación de los grupos de 4 tokens: suma de las 4 cabezas del índice, sin los negativos.
KERNEL rate(const float* iq, const float* keys, float* out, int stride, int p0) {
    const int lane = LANE, t = blockIdx.y, n = (p0 + t + 1) >> 2;
    float4 q[4];
    UNROLL for (int h = 0; h < 4; ++h) q[h] = get4(iq, (t * 4 + h) * 32 + lane);
    for (int i = 0; i < 16; ++i) {
        const int g = (blockIdx.x * 8 + WARP) * 16 + i;
        if (g >= n) return;
        const float4 k = get4(keys, g * 32 + lane);
        float s = 0;
        UNROLL for (int h = 0; h < 4; ++h) s += fmaxf(sum32(q[h].x * k.x + q[h].y * k.y + q[h].z * k.z + q[h].w * k.w), 0.0f);
        if (!lane) out[(size_t)t * stride + g] = s;
    }
}
// Los 512 grupos con más puntuación, en orden de posición; en los empates gana el primero. Después, los tokens sueltos del final.
KERNEL choose(const float* rates, int* list, int stride, int lstride, int p0, int keepn) {
    __shared__ uint hist[256];
    const int tid = threadIdx.x, t = blockIdx.x, n = (p0 + t + 1) >> 2;
    const uint* r = (const uint*)(rates + (size_t)t * stride);
    uint base = 0, left = keepn;                // r >= 0: sus bits se ordenan como enteros
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += 256) if (shift == 24 || (r[i] >> (shift + 8)) == (base >> (shift + 8))) atomicAdd(&hist[(r[i] >> shift) & 255], 1u);
        __syncthreads();
        uint digit = 255;
        while (digit > 0 && hist[digit] < left) { left -= hist[digit]; --digit; }
        base |= digit << shift;
        __syncthreads();
    }
    // Entran todos los mayores que `base` y los `left` primeros iguales.
    const int span = (n + 255) / 256, from = min(tid * span, n), to = min(from + span, n);
    uint more = 0, same = 0;
    for (int i = from; i < to; ++i) { more += r[i] > base; same += r[i] == base; }
    __shared__ uint m[256], e[256];
    m[tid] = more; e[tid] = same;
    __syncthreads();
    uint a = 0, b = 0;
    for (int i = 0; i < tid; ++i) { a += m[i]; b += e[i]; }
    int* out = list + (size_t)t * lstride;
    for (int i = from; i < to; ++i) {
        if (r[i] > base) out[a++ + min(b, left)] = i;
        else if (r[i] == base) { if (b < left) out[a + b] = i; ++b; }
    }
}
struct Attn { const float *q, *in; const ushort *k, *v; const int* list; float* part; float2* meta; uint* qout; float2* z; int p0, lstride, tiles, stride, keepn, pad; };
INL int visible(const Attn& a, int t) { const int n = a.p0 + t + 1; return a.list && (n >> 2) > a.keepn ? a.keepn * 4 + (n & 3) : n; }
// Una cabeza de claves (8 de consulta) por 128 tokens.
KERNEL attend(Attn a) {
    __shared__ __align__(16) float s[8][128];
    __shared__ float sum[8][256];
    const int tid = threadIdx.x, lane = LANE, wp = WARP, t = blockIdx.y, j = blockIdx.x & 1, tile = blockIdx.x >> 1;
    const int count = visible(a, t), now = a.p0 + t + 1;
    const bool picked = a.list && (now >> 2) > a.keepn;
    if (tile * 128 >= count) return;
    auto place = [&](int i) {
        if (!picked) return i;
        return i < a.keepn * 4 ? a.list[(size_t)t * a.lstride + (i >> 2)] * 4 + (i & 3) : (now & ~3) + i - a.keepn * 4;
    };
    float q[8][8];
    UNROLL for (int h = 0; h < 8; ++h) {
        const float4* p = (const float4*)a.q + (t * 16 + j * 8 + h) * 64 + lane * 2;
        const float4 x = p[0], y = p[1];
        q[h][0] = x.x; q[h][1] = x.y; q[h][2] = x.z; q[h][3] = x.w; q[h][4] = y.x; q[h][5] = y.y; q[h][6] = y.z; q[h][7] = y.w;
    }
    auto wide = [&](const ushort* p, float* f) {
        const uint4 v = ((const uint4*)p)[lane];
        const uint w[4] = {v.x, v.y, v.z, v.w};
        UNROLL for (int i = 0; i < 4; ++i) { f[2 * i] = h2f((ushort)w[i]); f[2 * i + 1] = h2f((ushort)(w[i] >> 16)); }
    };
    for (int i = 0; i < 16; ++i) {
        const int c = wp * 16 + i, at = tile * 128 + c;
        float r[8];
        float f[8];
        wide(a.k + (size_t)place(min(at, count - 1)) * 512 + j * 256, f);
        UNROLL for (int h = 0; h < 8; ++h) { r[h] = 0; UNROLL for (int d = 0; d < 8; ++d) r[h] += q[h][d] * f[d]; }
        UNROLL for (int l = 0; l < 3; ++l) UNROLL for (int h = 0; h < (4 >> l); ++h) {
            const bool odd = lane >> l & 1;
            const float mine = odd ? r[2 * h + 1] : r[2 * h], other = odd ? r[2 * h] : r[2 * h + 1];
            r[h] = mine + __shfl_xor_sync(~0u, other, 1 << l);
        }
        r[0] += __shfl_xor_sync(~0u, r[0], 8);
        r[0] += __shfl_xor_sync(~0u, r[0], 16);
        if (lane < 8) s[lane][c] = at < count ? r[0] * (1.0f / 16) : -1e30f;
    }
    __syncthreads();
    {
        float4 v = ((float4*)s[wp])[lane];
        const float top = max32(fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        v = make_float4(__expf(v.x - top), __expf(v.y - top), __expf(v.z - top), __expf(v.w - top));
        const float total = sum32(v.x + v.y + v.z + v.w);
        ((float4*)s[wp])[lane] = v;
        if (!lane) a.meta[(t * a.tiles + tile) * 16 + j * 8 + wp] = make_float2(top, total);
    }
    __syncthreads();
    float o[8][8];
    UNROLL for (int h = 0; h < 8; ++h) UNROLL for (int d = 0; d < 8; ++d) o[h][d] = 0;
    for (int i = 0; i < 16; ++i) {
        const int c = wp * 16 + i, at = tile * 128 + c;
        if (at >= count) break;
        float f[8];
        wide(a.v + (size_t)place(at) * 512 + j * 256, f);
        UNROLL for (int h = 0; h < 8; ++h) { const float w = s[h][c]; UNROLL for (int d = 0; d < 8; ++d) o[h][d] += w * f[d]; }
    }
    UNROLL for (int h = 0; h < 8; ++h) {
        UNROLL for (int d = 0; d < 8; ++d) sum[wp][lane * 8 + d] = o[h][d];
        __syncthreads();
        float v = 0;
        UNROLL for (int w = 0; w < 8; ++w) v += sum[w][tid];
        a.part[((size_t)(t * a.tiles + tile) * 16 + j * 8 + h) * 256 + tid] = v;
        __syncthreads();
    }
}
KERNEL join(Attn a) {
    const int tid = threadIdx.x, t = blockIdx.y, h = blockIdx.x * 4 + (tid >> 6), n = (visible(a, t) + 127) >> 7;
    float top = -1e30f, total = 0;
    for (int i = 0; i < n; ++i) top = fmaxf(top, a.meta[(t * a.tiles + i) * 16 + h].x);
    float4 o = make_float4(0, 0, 0, 0);
    for (int i = 0; i < n; ++i) {
        const float2 m = a.meta[(t * a.tiles + i) * 16 + h];
        const float w = __expf(m.x - top);
        const float4 v = get4(a.part, ((t * a.tiles + i) * 16 + h) * 64 + (tid & 63));
        total += w * m.y;
        o.x += w * v.x; o.y += w * v.y; o.z += w * v.z; o.w += w * v.w;
    }
    const float4 g = get4(a.in + (size_t)t * a.stride + h * 512 + 256, tid & 63);
    total = 1.0f / total;
    o = make_float4(o.x * total * sigmoid(g.x), o.y * total * sigmoid(g.y), o.z * total * sigmoid(g.z), o.w * total * sigmoid(g.w));
    const int b = (t * 16 + h) * 2 + (WARP & 1);
    prepare(o, a.qout + b * 32, a.z + b * 2);
}

// --- Expertos
// Los 8 expertos de cada token y su peso. El experto compartido va como noveno, con su propia puerta.
KERNEL route(const float* in, int* ids, float* w, int stride) {
    const int lane = LANE, t = blockIdx.x;
    const float* p = in + t * stride;
    float v[8];
    UNROLL for (int i = 0; i < 8; ++i) v[i] = p[lane * 8 + i];
    float got[TOP], total = 0;
    int id[TOP];
    UNROLL for (int k = 0; k < TOP; ++k) {
        float best = v[0];
        int at = 0;
        UNROLL for (int i = 1; i < 8; ++i) if (v[i] > best) { best = v[i]; at = i; }
        at += lane * 8;
        UNROLL for (int b = 16; b; b >>= 1) {
            const float o = __shfl_xor_sync(~0u, best, b);
            const int oa = __shfl_xor_sync(~0u, at, b);
            if (o > best || (o == best && oa < at)) { best = o; at = oa; }
        }
        got[k] = best; id[k] = at;
        UNROLL for (int i = 0; i < 8; ++i) if (lane * 8 + i == at) v[i] = -1e30f;
    }
    const float top = got[0];
    UNROLL for (int k = 0; k < TOP; ++k) { got[k] = __expf(got[k] - top); total += got[k]; }
    if (lane) return;
    UNROLL for (int k = 0; k < TOP; ++k) { ids[t * TOP + k] = id[k]; w[t * PAIRS + k] = got[k] / total; }
    w[t * PAIRS + TOP] = sigmoid(p[256]);
}
// Un experto: f16 de reescalado [512], puerta y subida [1024 x 2048] y bajada [2048 x 512].
// Un experto para K tokens; `out` es el sitio de cada uno en la mezcla (token * 9 + puesto).
struct Group { const char* body; uchar gu, dn; ushort pad[3]; ushort out[8]; };
struct Experts { const int4* x; const float2* z; float* out; const uint4* e8p; int count, k; Group p[120]; };
INL size_t up_bytes(int code) { return (size_t)256 * 32 * (16 * quads(code) + 6 + (code == S15 ? 4 : 0)); }
template <bool DOWN, int K, int R> INL void experts(const Experts& a) {
    __shared__ __align__(16) uint2 tab[256];
    table(a.e8p, tab);
    constexpr int groups = DOWN ? 64 : 32, sbs = DOWN ? 2 : 8, warps = groups / R;
    const int u = blockIdx.x * 8 + WARP, g = u % warps * R;
    if (u / warps >= a.count) return;
    const Group& p = a.p[u / warps];
    const int code = DOWN ? p.dn : p.gu;
    const Mat m = view(p.body + 1024 + (DOWN ? up_bytes(p.gu) : 0), code, groups, sbs);
    int at[K];
    float acc[R][K];
    UNROLL for (int k = 0; k < K; ++k) { at[k] = DOWN ? p.out[k] : p.out[k] / PAIRS; UNROLL for (int r = 0; r < R; ++r) acc[r][k] = 0; }
    switch (code) {
        case S15: rows<S15, K, R>(m, a.x, a.z, g, 0, sbs, tab, acc, at); break;
        case S2: rows<S2, K, R>(m, a.x, a.z, g, 0, sbs, tab, acc, at); break;
        case S3: rows<S3, K, R>(m, a.x, a.z, g, 0, sbs, tab, acc, at); break;
        case S4: rows<S4, K, R>(m, a.x, a.z, g, 0, sbs, tab, acc, at); break;
        case S5: rows<S5, K, R>(m, a.x, a.z, g, 0, sbs, tab, acc, at); break;
        case S6: rows<S6, K, R>(m, a.x, a.z, g, 0, sbs, tab, acc, at); break;
        case E8P: rows<E8P, K, R>(m, a.x, a.z, g, 0, sbs, tab, acc, at); break;
        default: rows<S8, K, R>(m, a.x, a.z, g, 0, sbs, tab, acc, at);
    }
    UNROLL for (int k = 0; k < K; ++k) UNROLL for (int r = 0; r < R; ++r) a.out[((size_t)p.out[k] * groups + g + r) * 32 + LANE] = acc[r][k];
}
#define EXPERT(K, R) KERNEL expert_up_##K(Experts a) { experts<false, K, R>(a); } KERNEL expert_down_##K(Experts a) { experts<true, K, R>(a); }
EXPERT(1, 1) EXPERT(2, 2) EXPERT(4, 4) EXPERT(8, 4)
INL void swiglu(const float* gu, const ushort* s, uint* q, float2* z) {
    const int tid = threadIdx.x;
    const float4 g = get4(gu, tid), u = get4(gu, 128 + tid);
    const ushort* d = s + tid * 4;
    prepare(make_float4(silu(g.x) * u.x / h2f(d[0]), silu(g.y) * u.y / h2f(d[1]), silu(g.z) * u.z / h2f(d[2]), silu(g.w) * u.w / h2f(d[3])), q + WARP * 32, z + WARP * 2);
}
KERNEL expert_act(Experts a, uint* q, float2* z) {
    const Group& p = a.p[blockIdx.x / a.k];
    const int o = p.out[blockIdx.x % a.k];
    swiglu(a.out + (size_t)o * 1024, (const ushort*)p.body, q + o * 128, z + o * 8);
}

// --- Tabla de n-gramas: una puerta por corriente y una convolución con pasos de 3
struct Ngram { float* x; const float *key, *value, *nkey, *nquery, *nconv; const float4* w; float *gated, *hist; };
KERNEL ngram_gate(Ngram a) {
    __shared__ float sh[16];
    const int tid = threadIdx.x, s = blockIdx.x, t = blockIdx.y, i = s * (D / 4) + tid, at = t * D + i;
    float4 k = get4(a.key, at), q = get4(a.x, at);
    const float rk = across(dot4(k), sh, 16);
    __syncthreads();
    const float rq = across(dot4(q), sh, 16);
    __syncthreads();
    k = gain4(k, rsqrtf(rk * (1.0f / D) + 1e-6f), get4(a.nkey, i));
    q = gain4(q, rsqrtf(rq * (1.0f / D) + 1e-6f), get4(a.nquery, i));
    float c = across(k.x * q.x + k.y * q.y + k.z * q.z + k.w * q.w, sh, 16) * 0.022097086912079608f;
    __syncthreads();
    c = sigmoid(copysignf(sqrtf(fmaxf(fabsf(c), 1e-6f)), c));
    float4 v = mul4(get4(a.value, t * (D / 4) + tid), c);
    ((float4*)a.gated)[at] = v;
    v = gain4(v, rsqrtf(across(dot4(v), sh, 16) * (1.0f / D) + 1e-6f), get4(a.nconv, i));
    ((float4*)a.hist)[9 * D + at] = v;
}
KERNEL ngram_add(Ngram a) {
    const int i = blockIdx.x * 1024 + threadIdx.x * 4, t = blockIdx.y;
    float v[4] = {0, 0, 0, 0};
    UNROLL for (int k = 0; k < 4; ++k) {
        const float4 x = get4(a.hist + (size_t)(t + 3 * k) * 8192 + i, 0);
        const float f[4] = {x.x, x.y, x.z, x.w};
        UNROLL for (int c = 0; c < 4; ++c) v[c] += f[c] * ((const float*)(a.w + i + c))[k];
    }
    float4* x = (float4*)(a.x + (size_t)t * 8192 + i);
    const float4 g = get4(a.gated + (size_t)t * 8192 + i, 0);
    x->x += g.x + silu(v[0]); x->y += g.y + silu(v[1]); x->z += g.z + silu(v[2]); x->w += g.w + silu(v[3]);
}
// Entrada del borrador: por cada corriente, el token y el residuo del modelo, normalizados y uno detrás de otro.
struct Enter { const float *embed, *resid, *nembed, *nresid; uint* q; float2* z; };
KERNEL enter(Enter a) {
    __shared__ float sh[16];
    const int tid = threadIdx.x, s = blockIdx.x, t = blockIdx.y, at = t * HC + s;
    const float4* r = (const float4*)a.resid + t * D;
    float4 e = get4(a.embed, t * (D / 4) + tid), h = r[s * (D / 4) + tid];
    const float re = across(dot4(e), sh, 16);
    __syncthreads();
    float sum = 0;
    UNROLL for (int i = 0; i < HC; ++i) sum += dot4(r[i * (D / 4) + tid]);
    const float rh = across(sum, sh, 16);
    e = gain4(e, rsqrtf(re * (1.0f / D) + 1e-6f), get4(a.nembed, tid));
    h = gain4(h, rsqrtf(rh * (1.0f / (HC * D)) + 1e-6f), get4(a.nresid, s * (D / 4) + tid));
    prepare(e, a.q + at * 1024 + WARP * 32, a.z + at * 64 + WARP * 2);
    prepare(h, a.q + at * 1024 + 512 + WARP * 32, a.z + at * 64 + 32 + WARP * 2);
}
KERNEL spread(const float* in, float* x) {       // las 4 corrientes empiezan iguales
    const int i = blockIdx.x * 1024 + threadIdx.x * 4;
    ((float4*)(x + (size_t)blockIdx.y * 8192 + i))[0] = get4(in + (size_t)blockIdx.y * D + (i & (D - 1)), 0);
}
KERNEL turn(const float* in, uint* q, float2* z) { const int w = blockIdx.x * 8 + WARP; prepare(get4(in, w * 32 + LANE), q + w * 32, z + w * 2); }

struct Best { float p; int id; float sum; int pad; };
// Máximo por tramo del vocabulario y suma de exponenciales respecto a él.
KERNEL argmax(const float* logits, Best* out, int stride, int vocab, int span) {
    __shared__ Best sh[8];
    const int lane = LANE, wp = WARP, from = blockIdx.x * span, to = min(from + span, vocab);
    const float* l = logits + (size_t)blockIdx.y * stride;
    float top = -1e30f, sum = 0;
    int id = -1;
    for (int i = from + threadIdx.x; i < to; i += 256) if (l[i] > top) { top = l[i]; id = i; }
    __syncthreads();
    UNROLL for (int b = 16; b; b >>= 1) {
        const float o = __shfl_xor_sync(~0u, top, b);
        const int oi = __shfl_xor_sync(~0u, id, b);
        if (o > top || (o == top && oi < id)) { top = o; id = oi; }
    }
    if (!lane) { sh[wp].p = top; sh[wp].id = id; }
    __syncthreads();
    UNROLL for (int w = 0; w < 8; ++w) if (sh[w].p > top || (sh[w].p == top && sh[w].id < id)) { top = sh[w].p; id = sh[w].id; }
    for (int i = from + threadIdx.x; i < to; i += 256) sum += __expf(l[i] - top);
    __syncthreads();
    sum = sum32(sum);
    if (!lane) sh[wp].sum = sum;
    __syncthreads();
    if (threadIdx.x) return;
    sum = 0;
    UNROLL for (int w = 0; w < 8; ++w) sum += sh[w].sum;
    Best b = {top, id, sum, 0};
    out[blockIdx.y * gridDim.x + blockIdx.x] = b;
}
