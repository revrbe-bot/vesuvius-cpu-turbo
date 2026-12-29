/*
 * orthnull_edgesnap.c — CT-anchored edge sharpening and 3D phase randomization.
 *
 * Implements Richardson-Lucy + bounded shock-filter sharpening anchored to a
 * structural guide, exact Hermitian 3D phase randomization (portable FFT),
 * and spatial statistics for chiral null testing.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "vct_fft.h"

#ifdef _WIN32
#define VCT_API __declspec(dllexport)
#else
#define VCT_API
#endif

static inline int clamp_i(int x, int lo, int hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline int reflect_i(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

static inline float clamp_f(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static float qselect_f32(float *a, int n, int k) {
    int l = 0, r = n - 1;
    while (l < r) {
        int mid = l + ((r - l) >> 1);
        float pivot = a[mid];
        int i = l, j = r;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (k <= j) r = j;
        else if (k >= i) l = i;
        else return a[k];
    }
    return a[k];
}

static float median_inplace(float *a, int n) {
    if (n <= 0) return 0.0f;
    if (n & 1) return qselect_f32(a, n, n >> 1);
    float hi = qselect_f32(a, n, n >> 1);
    float lo = a[0];
    for (int i = 1; i < (n >> 1); i++) if (a[i] > lo) lo = a[i];
    return 0.5f * (lo + hi);
}

/* Exact separable Gaussian for small sigma (<= 2.2) or O(1) Kovesi 3-pass box for large sigma */
static void gauss2d_f32(const float *in, float *out, float *tmp, int H, int W, float sigma) {
    const size_t HW = (size_t)H * (size_t)W;
    if (sigma <= 0.1f) { memcpy(out, in, HW * sizeof(float)); return; }
    if (sigma <= 2.2f) {
        int rad = (int)ceilf(3.0f * sigma);
        if (rad > 8) rad = 8;
        int kw = 2 * rad + 1;
        float ker[17]; float sum = 0.0f, inv2s2 = 0.5f / (sigma * sigma);
        for (int k = -rad; k <= rad; k++) { float w = expf(-((float)(k * k)) * inv2s2); ker[k + rad] = w; sum += w; }
        float invs = 1.0f / sum;
        for (int k = 0; k < kw; k++) ker[k] *= invs;
        #pragma omp parallel for schedule(static) if (HW >= 65536)
        for (int y = 0; y < H; y++) {
            const float *row = in + (size_t)y * W;
            float *drow = tmp + (size_t)y * W;
            for (int x = 0; x < W; x++) {
                float acc = 0.0f;
                if (x >= rad && x + rad < W) {
                    const float *p = row + x - rad;
                    for (int k = 0; k < kw; k++) acc += p[k] * ker[k];
                } else {
                    for (int k = -rad; k <= rad; k++) acc += row[reflect_i(x + k, W)] * ker[k + rad];
                }
                drow[x] = acc;
            }
        }
        #pragma omp parallel for schedule(static) if (HW >= 65536)
        for (int y = 0; y < H; y++) {
            float *drow = out + (size_t)y * W;
            const float *s0 = tmp + (size_t)reflect_i(y - rad, H) * W;
            float w0 = ker[0];
            for (int x = 0; x < W; x++) drow[x] = s0[x] * w0;
            for (int k = -rad + 1; k <= rad; k++) {
                float wk = ker[k + rad];
                const float *srow = tmp + (size_t)reflect_i(y + k, H) * W;
                for (int x = 0; x < W; x++) drow[x] += srow[x] * wk;
            }
        }
        return;
    }
    int r = (int)floorf(sqrtf((12.0f * sigma * sigma / 3.0f) + 1.0f) * 0.5f);
    if (r < 1) r = 1;
    if (r > (H < W ? H : W) / 3) r = (H < W ? H : W) / 3;
    const float inv = 1.0f / (float)(2 * r + 1);
    memcpy(out, in, HW * sizeof(float));
    for (int pass = 0; pass < 3; pass++) {
        #pragma omp parallel for schedule(static) if (HW >= 65536)
        for (int y = 0; y < H; y++) {
            const float *row = out + (size_t)y * W;
            float *drow = tmp + (size_t)y * W;
            float acc = 0.0f;
            for (int k = -r; k <= r; k++) acc += row[reflect_i(k, W)];
            drow[0] = acc * inv;
            for (int x = 1; x < W; x++) {
                acc += row[reflect_i(x + r, W)] - row[reflect_i(x - r - 1, W)];
                drow[x] = acc * inv;
            }
        }
        const int BW = 64;
        #pragma omp parallel for schedule(static) if (HW >= 65536)
        for (int x0 = 0; x0 < W; x0 += BW) {
            int bw = (x0 + BW < W) ? BW : (W - x0);
            float acc[64];
            for (int j = 0; j < bw; j++) acc[j] = 0.0f;
            for (int k = -r; k <= r; k++) {
                const float *row = tmp + (size_t)reflect_i(k, H) * W + x0;
                for (int j = 0; j < bw; j++) acc[j] += row[j];
            }
            float *o0 = out + x0;
            for (int j = 0; j < bw; j++) o0[j] = acc[j] * inv;
            for (int y = 1; y < H; y++) {
                const float *ra = tmp + (size_t)reflect_i(y + r, H) * W + x0;
                const float *rs = tmp + (size_t)reflect_i(y - r - 1, H) * W + x0;
                float *drow = out + (size_t)y * W + x0;
                for (int j = 0; j < bw; j++) { acc[j] += ra[j] - rs[j]; drow[j] = acc[j] * inv; }
            }
        }
    }
}

/* ============================================================================
 * 1. CT-anchored edge sharpening (Richardson-Lucy + edge-barrier shock TV)
 * ============================================================================ */
VCT_API int vct_ct_edgesnap_f32(
    const float *p_in,
    const float *ct_guide, /* may be NULL (NoCT mode) */
    int H, int W,
    float psf_sig,
    int n_rl,
    int n_shock,
    float tv_lam,
    float p_floor,
    float p_ceil,
    float snap_strength,
    float *out
) {
    if (!p_in || !out || H < 16 || W < 16) return -1;
    const size_t HW = (size_t)H * (size_t)W;
    float p_max = 0.0f;
    for (size_t i = 0; i < HW; i++) {
        float v = clamp_f(p_in[i], 0.0f, 1.0f);
        if (v > p_max) p_max = v;
    }
    /* Hard zero-hallucination early exit: bit-exact identity. */
    if (p_max < p_floor + 0.06f) {
        memcpy(out, p_in, HW * sizeof(float));
        return 0;
    }

    float *p = (float *)malloc(HW * sizeof(float));
    float *g_sup = (float *)malloc(HW * sizeof(float));
    float *u = (float *)malloc(HW * sizeof(float));
    float *tmp = (float *)malloc(HW * sizeof(float));
    float *buf = (float *)malloc(HW * sizeof(float));
    float *c_edge = (float *)malloc(HW * sizeof(float));
    float *E_map = (float *)malloc(HW * sizeof(float));
    float *fx = (float *)malloc(HW * sizeof(float));
    float *fy = (float *)malloc(HW * sizeof(float));
    if (!p || !g_sup || !u || !tmp || !buf || !c_edge || !E_map || !fx || !fy) {
        free(p); free(g_sup); free(u); free(tmp); free(buf); free(c_edge); free(E_map); free(fx); free(fy);
        return -2;
    }

    size_t n_act = 0;
    const float act_thr = p_floor + 0.10f;
    for (size_t i = 0; i < HW; i++) {
        p[i] = clamp_f(p_in[i], 0.0f, 1.0f);
        u[i] = p[i];
        if (p[i] > act_thr) n_act++;
    }
    if (n_act < 32) {
        memcpy(out, p_in, HW * sizeof(float));
        free(p); free(g_sup); free(u); free(tmp); free(buf); free(c_edge); free(E_map); free(fx); free(fy);
        return 0;
    }

    /* 5x5 max-dilated smoothstep support gate */
    const float inv_span = 1.0f / ((p_ceil - p_floor > 1e-4f) ? (p_ceil - p_floor) : 1e-4f);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            float mx = 0.0f;
            for (int dy = -2; dy <= 2; dy++) {
                int yy = clamp_i(y + dy, 0, H - 1);
                const float *row = p + (size_t)yy * W;
                for (int dx = -2; dx <= 2; dx++) {
                    float v = row[clamp_i(x + dx, 0, W - 1)];
                    if (v > mx) mx = v;
                }
            }
            float t = clamp_f((mx - p_floor) * inv_span, 0.0f, 1.0f);
            g_sup[(size_t)y * W + x] = t * t * (3.0f - 2.0f * t);
        }
    }

    /* Step 1: Damped PSF-matched Richardson-Lucy deconvolution */
    if (n_rl > 0 && psf_sig > 0.5f) {
        const float eps = 1e-4f;
        for (int it = 0; it < n_rl; it++) {
            gauss2d_f32(u, buf, tmp, H, W, psf_sig);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < HW; i++) {
                buf[i] = clamp_f((p[i] + eps) / (buf[i] + eps), 0.25f, 4.0f);
            }
            gauss2d_f32(buf, fx, tmp, H, W, psf_sig);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < HW; i++) {
                u[i] = clamp_f(u[i] * (1.0f + 0.85f * (fx[i] - 1.0f)), 0.0f, 1.0f);
            }
            if (tv_lam > 0.0f) {
                gauss2d_f32(u, buf, tmp, H, W, 0.8f);
                const float om = 1.0f - tv_lam;
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < HW; i++) u[i] = om * u[i] + tv_lam * buf[i];
            }
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < HW; i++) {
            float g = g_sup[i];
            u[i] = (g > 0.0f) ? ((1.0f - g) * p[i] + g * u[i]) : p[i];
        }
    }

    /* Step 2: CT edge-barrier conductance (ZERO interior speckle torque.) */
    if (ct_guide && snap_strength > 0.0f) {
        gauss2d_f32(ct_guide, buf, tmp, H, W, 1.2f);
        size_t step = (n_act > 16384) ? (n_act / 16384) : 1;
        float *samp = (float *)malloc((n_act / step + 16) * sizeof(float));
        size_t ns = 0, seen = 0;
        for (size_t i = 0; i < HW; i++) {
            if (p[i] > act_thr) {
                if ((seen % step) == 0) samp[ns++] = buf[i];
                seen++;
            }
        }
        float fmed = median_inplace(samp, (int)ns);
        for (size_t i = 0; i < ns; i++) samp[i] = fabsf(samp[i] - fmed);
        float fmad = median_inplace(samp, (int)ns) * 1.4826f + 1e-5f;
        float inv_2m = 0.5f / fmad;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < HW; i++) buf[i] = (buf[i] - fmed) * inv_2m;

        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; y++) {
            int ym = (y > 0) ? y - 1 : 0;
            int yp = (y + 1 < H) ? y + 1 : H - 1;
            float dy_s = (y == 0 || y == H - 1) ? 1.0f : 0.5f;
            for (int x = 0; x < W; x++) {
                int xm = (x > 0) ? x - 1 : 0;
                int xp = (x + 1 < W) ? x + 1 : W - 1;
                float dx_s = (x == 0 || x == W - 1) ? 1.0f : 0.5f;
                float gy = (buf[(size_t)yp * W + x] - buf[(size_t)ym * W + x]) * dy_s;
                float gx = (buf[(size_t)y * W + xp] - buf[(size_t)y * W + xm]) * dx_s;
                E_map[(size_t)y * W + x] = sqrtf(gx * gx + gy * gy);
            }
        }
        ns = 0; seen = 0;
        for (size_t i = 0; i < HW; i++) {
            if (p[i] > act_thr) {
                if ((seen % step) == 0) samp[ns++] = E_map[i];
                seen++;
            }
        }
        int k90 = (int)(0.90f * (float)(ns - 1));
        float gp90 = (ns > 4) ? (qselect_f32(samp, (int)ns, k90) + 1e-5f) : 1.0f;
        free(samp);
        float inv_g = 1.0f / gp90;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < HW; i++) {
            float e = clamp_f(E_map[i] * inv_g, 0.0f, 2.0f);
            E_map[i] = e;
            c_edge[i] = clamp_f(1.0f / (1.0f + 2.5f * e * e), 0.12f, 1.0f);
        }
    } else {
        for (size_t i = 0; i < HW; i++) { c_edge[i] = 1.0f; E_map[i] = 0.0f; }
    }

    /* Step 3: Edge-Barrier Anisotropic Shock-TV evolution */
    const float dt = 0.12f;
    for (int it = 0; it < n_shock; it++) {
        gauss2d_f32(u, buf, tmp, H, W, 1.0f);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; y++) {
            int ym = (y > 0) ? y - 1 : 0;
            int yp = (y + 1 < H) ? y + 1 : H - 1;
            for (int x = 0; x < W; x++) {
                int xm = (x > 0) ? x - 1 : 0;
                int xp = (x + 1 < W) ? x + 1 : W - 1;
                size_t idx = (size_t)y * W + x;
                float uc = u[idx];
                float gxc = 0.5f * (u[(size_t)y * W + xp] - u[(size_t)y * W + xm]);
                float gyc = 0.5f * (u[(size_t)yp * W + x] - u[(size_t)ym * W + x]);
                if (x == 0 || x == W - 1) gxc = 0.0f;
                if (y == 0 || y == H - 1) gyc = 0.0f;
                float inv_n = c_edge[idx] / sqrtf(gxc * gxc + gyc * gyc + 1e-4f);
                fx[idx] = gxc * inv_n;
                fy[idx] = gyc * inv_n;
                (void)uc;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; y++) {
            int ym = (y > 0) ? y - 1 : 0;
            int yp = (y + 1 < H) ? y + 1 : H - 1;
            for (int x = 0; x < W; x++) {
                int xm = (x > 0) ? x - 1 : 0;
                int xp = (x + 1 < W) ? x + 1 : W - 1;
                size_t idx = (size_t)y * W + x;
                float gs = g_sup[idx];
                if (gs <= 0.0f) { tmp[idx] = p[idx]; continue; }
                float lap = buf[(size_t)ym * W + x] + buf[(size_t)yp * W + x]
                          + buf[(size_t)y * W + xm] + buf[(size_t)y * W + xp] - 4.0f * buf[idx];
                float sgn = tanhf(lap * 14.0f);
                float uc = u[idx];
                float gxp = (x + 1 < W) ? (u[(size_t)y * W + (x + 1)] - uc) : 0.0f;
                float gxm = (x > 0) ? (uc - u[(size_t)y * W + (x - 1)]) : 0.0f;
                float gyp = (y + 1 < H) ? (u[(size_t)(y + 1) * W + x] - uc) : 0.0f;
                float gym = (y > 0) ? (uc - u[(size_t)(y - 1) * W + x]) : 0.0f;
                float gx2, gy2;
                if (sgn > 0.0f) {
                    float a = (gxm > 0.0f) ? gxm : 0.0f;
                    float b = (gxp < 0.0f) ? gxp : 0.0f;
                    float c = (gym > 0.0f) ? gym : 0.0f;
                    float d = (gyp < 0.0f) ? gyp : 0.0f;
                    gx2 = a * a + b * b; gy2 = c * c + d * d;
                } else {
                    float a = (gxm < 0.0f) ? gxm : 0.0f;
                    float b = (gxp > 0.0f) ? gxp : 0.0f;
                    float c = (gym < 0.0f) ? gym : 0.0f;
                    float d = (gyp > 0.0f) ? gyp : 0.0f;
                    gx2 = a * a + b * b; gy2 = c * c + d * d;
                }
                float g_up = sqrtf(gx2 + gy2);
                float div_tv = 0.5f * (fx[(size_t)y * W + xp] - fx[(size_t)y * W + xm])
                             + 0.5f * (fy[(size_t)yp * W + x] - fy[(size_t)ym * W + x]);
                float sw = 0.65f + (ct_guide ? (snap_strength * E_map[idx]) : 0.0f);
                float du = -sw * sgn * g_up + 0.08f * div_tv + 0.05f * (p[idx] - uc);
                tmp[idx] = clamp_f(uc + dt * gs * du, 0.0f, 1.0f);
            }
        }
        memcpy(u, tmp, HW * sizeof(float));
    }

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < HW; i++) out[i] = (g_sup[i] > 0.0f) ? u[i] : p_in[i];

    free(p); free(g_sup); free(u); free(tmp); free(buf); free(c_edge); free(E_map); free(fx); free(fy);
    return 0;
}

/* ============================================================================
 * 2. Fast 3D Fourier-Amplitude-Matched Phase-Randomized Knockoff
 * ============================================================================ */
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

VCT_API int vct_phase_rand_3d_f32(
    const float *vol, int D, int H, int W, uint64_t seed, float *out
) {
    if (!vol || !out || D < 4 || H < 8 || W < 8) return -1;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t DHW = (size_t)D * HW;
    const int Wc = W / 2 + 1;
    const size_t HWC = (size_t)H * (size_t)Wc;

    double sum = 0.0;
    for (size_t i = 0; i < DHW; i++) sum += (double)vol[i];
    const float mu = (float)(sum / (double)DHW);

    float *in_buf = (float *)malloc(DHW * sizeof(float));
    float *F_c = (float *)malloc((size_t)D * HWC * 2 * sizeof(float));
    if (!in_buf || !F_c) { free(in_buf); free(F_c); return -2; }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < DHW; i++) in_buf[i] = vol[i] - mu;

    int st = vct_fft_r2c_3d(in_buf, F_c, D, H, W);
    free(in_buf);
    if (st != 0) { free(F_c); return -3; }

    /* Save DC and randomize phases with EXACT Hermitian conjugate symmetry.
     * For interior 0 < kx < W/2 (strictly excluding Nyquist when W is even), all (z, y, kx)
     * are free complex modes. On kx == 0 (and kx == W/2 if W % 2 == 0), we MUST enforce
     * F((D-z)%D, (H-y)%H, kx) == conj(F(z, y, kx)), with self-conjugate corner modes real (+-mag)
     * and DC (0, 0, 0) preserved identically. */
    const float dc_re = F_c[0], dc_im = 0.0f;
    const float TWO_PI = 6.28318530718f;
    const int kx_end_free = (W % 2 == 0) ? (Wc - 1) : Wc;

    /* 1. Parallel randomize strictly interior free kx planes [1 . kx_end_free - 1] */
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        uint64_t rng = splitmix64(seed ^ ((uint64_t)(z + 1) * 0x9e3779b97f4a7c15ULL));
        float *fp = F_c + (size_t)z * HWC * 2;
        for (int y = 0; y < H; y++) {
            float *row = fp + (size_t)y * Wc * 2;
            for (int kx = 1; kx < kx_end_free; kx++) {
                float re = row[2 * kx], im = row[2 * kx + 1];
                float mag = sqrtf(re * re + im * im);
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                float u = (float)((rng >> 40) & 0xFFFFFF) * (1.0f / 16777216.0f);
                float ph = u * TWO_PI;
                row[2 * kx] = mag * cosf(ph);
                row[2 * kx + 1] = mag * sinf(ph);
            }
        }
    }

    /* 2. Exact Hermitian-symmetric randomization on kx == 0 and (if W even) kx == W/2 */
    const int n_sym = (W % 2 == 0) ? 2 : 1;
    for (int sp = 0; sp < n_sym; sp++) {
        const int kx = (sp == 0) ? 0 : (Wc - 1);
        uint64_t rng = splitmix64(seed ^ (0x517cc1b727220a95ULL + (uint64_t)sp * 0x9e3779b97f4a7c15ULL));
        for (int z = 0; z < D; z++) {
            const int cz = (z == 0) ? 0 : (D - z);
            for (int y = 0; y < H; y++) {
                const int cy = (y == 0) ? 0 : (H - y);
                float *p0 = F_c + ((size_t)z * HWC + (size_t)y * Wc + (size_t)kx) * 2;
                if (z == cz && y == cy) {
                    if (z == 0 && y == 0 && kx == 0) {
                        p0[0] = dc_re; p0[1] = dc_im;
                    } else {
                        float mag = sqrtf(p0[0] * p0[0] + p0[1] * p0[1]);
                        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                        p0[0] = ((rng >> 63) & 1ULL) ? mag : -mag;
                        p0[1] = 0.0f;
                    }
                } else if (z < cz || (z == cz && y < cy)) {
                    float *p1 = F_c + ((size_t)cz * HWC + (size_t)cy * Wc + (size_t)kx) * 2;
                    float mag = sqrtf(p0[0] * p0[0] + p0[1] * p0[1]);
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    float u = (float)((rng >> 40) & 0xFFFFFF) * (1.0f / 16777216.0f);
                    float ph = u * TWO_PI;
                    float cr = mag * cosf(ph), si = mag * sinf(ph);
                    p0[0] = cr; p0[1] = si;
                    p1[0] = cr; p1[1] = -si;
                }
            }
        }
    }
    F_c[0] = dc_re; F_c[1] = dc_im;

    st = vct_fft_c2r_3d(F_c, out, D, H, W, 1.0f / (float)DHW);
    free(F_c);
    if (st != 0) return -4;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < DHW; i++) out[i] += mu;
    return 0;
}

/* ============================================================================
 * 3. Stroke-scale and orientation statistics for chiral null testing
 *    out8 = [band_rat, iso_pa, h_ang, anti_grid, skew, kurt, clust_cv, bp_std]
 * ============================================================================ */
VCT_API int vct_chiral_map_stats_f32(
    const float *s, int H, int W, float um, float *bp_out, double *out8
) {
    if (!s || !out8 || H < 16 || W < 16) return -1;
    const size_t HW = (size_t)H * (size_t)W;
    float sig_lo = (0.14f * 1000.0f / um) * 0.25f; if (sig_lo < 0.5f) sig_lo = 0.5f;
    float sig_hi = (2.8f * 1000.0f / um) / 2.35f; if (sig_hi < sig_lo + 1.5f) sig_hi = sig_lo + 1.5f;
    float sw_sig = (7.0f * 1000.0f / um) / 2.35f; if (sw_sig < 4.0f) sw_sig = 4.0f;

    float *g1 = (float *)malloc(HW * sizeof(float));
    float *g2 = (float *)malloc(HW * sizeof(float));
    float *tmp = (float *)malloc(HW * sizeof(float));
    float *bp = bp_out ? bp_out : (float *)malloc(HW * sizeof(float));
    float *gm = (float *)malloc(HW * sizeof(float));
    float *samp = (float *)malloc(((HW + 3) / 4 + 16) * sizeof(float));
    if (!g1 || !g2 || !tmp || !bp || !gm || !samp) {
        free(g1); free(g2); free(tmp); if (!bp_out) free(bp); free(gm); free(samp);
        return -2;
    }

    gauss2d_f32(s, g1, tmp, H, W, sig_lo);
    gauss2d_f32(s, g2, tmp, H, W, sig_hi);
    double mbp = 0.0;
    for (size_t i = 0; i < HW; i++) { bp[i] = g1[i] - g2[i]; mbp += (double)bp[i]; }
    mbp /= (double)HW;
    double vbp = 0.0;
    for (size_t i = 0; i < HW; i++) { double d = (double)bp[i] - mbp; vbp += d * d; }
    vbp /= (double)HW;

    gauss2d_f32(s, g1, tmp, H, W, sw_sig);
    double msw = 0.0;
    for (size_t i = 0; i < HW; i++) msw += (double)g1[i];
    msw /= (double)HW;
    double vsw = 0.0;
    for (size_t i = 0; i < HW; i++) { double d = (double)g1[i] - msw; vsw += d * d; }
    vsw /= (double)HW;
    double band_rat = vbp / (vsw + vbp + 1e-8);

    /* p85 perimeter-to-sqrt(area) */
    size_t ns = 0;
    for (size_t i = 0; i < HW; i += 4) samp[ns++] = s[i];
    float thr85 = qselect_f32(samp, (int)ns, (int)(0.85f * (float)(ns - 1)));
    double area = 0.0, per = 0.0;
    for (int y = 0; y < H; y++) {
        const float *row = s + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            int b = (row[x] >= thr85);
            area += (double)b;
            if (x + 1 < W && b != (row[x + 1] >= thr85)) per += 1.0;
            if (y + 1 < H && b != (s[(size_t)(y + 1) * W + x] >= thr85)) per += 1.0;
        }
    }
    double iso_pa = (per / sqrt(area + 1.0)) * ((double)um / 1000.0) / 10.0;

    /* 16-bin gradient orientation entropy + anti-grid */
    double hist[16]; for (int k = 0; k < 16; k++) hist[k] = 1e-6;
    for (int y = 0; y < H; y++) {
        int ym = (y > 0) ? y - 1 : 0, yp = (y + 1 < H) ? y + 1 : H - 1;
        float sy = (y == 0 || y == H - 1) ? 1.0f : 0.5f;
        for (int x = 0; x < W; x++) {
            int xm = (x > 0) ? x - 1 : 0, xp = (x + 1 < W) ? x + 1 : W - 1;
            float sx = (x == 0 || x == W - 1) ? 1.0f : 0.5f;
            float gy = (bp[(size_t)yp * W + x] - bp[(size_t)ym * W + x]) * sy;
            float gx = (bp[(size_t)y * W + xp] - bp[(size_t)y * W + xm]) * sx;
            gm[(size_t)y * W + x] = sqrtf(gx * gx + gy * gy);
        }
    }
    ns = 0;
    for (size_t i = 0; i < HW; i += 4) samp[ns++] = gm[i];
    float gthr = qselect_f32(samp, (int)ns, (int)(0.75f * (float)(ns - 1)));
    const double INV_PI_16 = 16.0 / 3.14159265358979323846;
    double gsum = 16e-6;
    int ng = 0;
    for (int y = 0; y < H; y++) {
        int ym = (y > 0) ? y - 1 : 0, yp = (y + 1 < H) ? y + 1 : H - 1;
        float sy = (y == 0 || y == H - 1) ? 1.0f : 0.5f;
        for (int x = 0; x < W; x++) {
            float m = gm[(size_t)y * W + x];
            if (m < gthr) continue;
            ng++;
            int xm = (x > 0) ? x - 1 : 0, xp = (x + 1 < W) ? x + 1 : W - 1;
            float sx = (x == 0 || x == W - 1) ? 1.0f : 0.5f;
            float gy = (bp[(size_t)yp * W + x] - bp[(size_t)ym * W + x]) * sy;
            float gx = (bp[(size_t)y * W + xp] - bp[(size_t)y * W + xm]) * sx;
            double a = atan2((double)gy, (double)gx);
            if (a < 0.0) a += 3.14159265358979323846;
            int bin = (int)(a * INV_PI_16);
            if (bin < 0) bin = 0; else if (bin >= 16) bin = 15;
            hist[bin] += (double)m;
            gsum += (double)m;
        }
    }
    double h_ang = 0.0, anti_grid = 0.0;
    if (ng > 20) {
        double p[16];
        for (int k = 0; k < 16; k++) {
            p[k] = hist[k] / gsum;
            h_ang -= p[k] * log(p[k]);
        }
        h_ang /= log(16.0);
        for (int i = 0; i < 15; i++)
            for (int j = i + 1; j < 16; j++)
                if (p[j] > p[i]) { double t = p[i]; p[i] = p[j]; p[j] = t; }
        double s2 = p[0] + p[1], s4 = s2 + p[2] + p[3];
        double a1 = (0.78 - s4) / 0.35; if (a1 < 0.0) a1 = 0.0; else if (a1 > 1.0) a1 = 1.0;
        double a2 = (0.44 - s2) / 0.22; if (a2 < 0.0) a2 = 0.0; else if (a2 > 1.0) a2 = 1.0;
        anti_grid = a1 * a2;
    }

    /* Median-centered skewness, kurtosis & spatial clustering CV of bz > 1.8. */
    ns = 0;
    for (size_t i = 0; i < HW; i += 4) samp[ns++] = bp[i];
    float bmed = median_inplace(samp, (int)ns);
    double bstd = sqrt(vbp) + 1e-6;
    double sk = 0.0, ku = 0.0;
    for (size_t i = 0; i < HW; i++) {
        double z = ((double)bp[i] - (double)bmed) / bstd;
        double z2 = z * z;
        sk += z2 * z;
        ku += z2 * z2;
        g2[i] = (z > 1.8) ? 1.0f : 0.0f;
    }
    sk /= (double)HW;
    ku = ku / (double)HW - 3.0;
    float sig_cl = (1.8f * 1000.0f / um); if (sig_cl < 3.0f) sig_cl = 3.0f;
    gauss2d_f32(g2, g1, tmp, H, W, sig_cl);
    double mc = 0.0;
    for (size_t i = 0; i < HW; i++) mc += (double)g1[i];
    mc /= (double)HW;
    double vc = 0.0;
    for (size_t i = 0; i < HW; i++) { double d = (double)g1[i] - mc; vc += d * d; }
    double clust_cv = sqrt(vc / (double)HW) / (mc + 1e-4);

    out8[0] = band_rat;
    out8[1] = iso_pa;
    out8[2] = h_ang;
    out8[3] = anti_grid;
    out8[4] = sk;
    out8[5] = ku;
    out8[6] = clust_cv;
    out8[7] = bstd;

    free(g1); free(g2); free(tmp); if (!bp_out) free(bp); free(gm); free(samp);
    return 0;
}
