/*
 * fresnel_lock.c — Fresnel surface-lock and 3D cubic reslicing kernels.
 *
 * Estimates a continuous sheet depth map via chiral inflection locking with
 * geodesic smoothing, performs cubic B-spline reslicing, and equalizes
 * low-frequency seam gain variations.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#ifdef _WIN32
#define VCT_API __declspec(dllexport)
#else
#define VCT_API
#endif

static inline int clamp_i(int x, int lo, int hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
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

static float median_f32_inplace(float *a, int n) {
    if (n <= 0) return 0.0f;
    if (n & 1) return qselect_f32(a, n, n >> 1);
    float hi = qselect_f32(a, n, n >> 1);
    float lo = a[0];
    for (int i = 1; i < (n >> 1); i++) if (a[i] > lo) lo = a[i];
    return 0.5f * (lo + hi);
}

/* Fast O(1) Kovesi 3-pass box approximation to Gaussian (sigma >= 0.8) or exact small kernel */
static void box_h_f32(const float *src, float *dst, int H, int W, int r) {
    float inv = 1.0f / (float)(2 * r + 1);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        const float *row = src + (size_t)y * W;
        float *out = dst + (size_t)y * W;
        float acc = 0.0f;
        for (int k = -r; k <= r; k++) acc += row[clamp_i(k, 0, W - 1)];
        out[0] = acc * inv;
        for (int x = 1; x < W; x++) {
            int x_add = x + r; if (x_add >= W) x_add = W - 1;
            int x_sub = x - r - 1; if (x_sub < 0) x_sub = 0;
            acc += row[x_add] - row[x_sub];
            out[x] = acc * inv;
        }
    }
}

static void box_v_f32(const float *src, float *dst, int H, int W, int r) {
    float inv = 1.0f / (float)(2 * r + 1);
    /* Strip-tiled horizontal blocking keeps columns L1/L2-hot. */
    const int BW = 64;
    #pragma omp parallel for schedule(static)
    for (int x0 = 0; x0 < W; x0 += BW) {
        int x1 = (x0 + BW < W) ? (x0 + BW) : W;
        float acc[64];
        int bw = x1 - x0;
        for (int j = 0; j < bw; j++) acc[j] = 0.0f;
        for (int k = -r; k <= r; k++) {
            const float *row = src + (size_t)clamp_i(k, 0, H - 1) * W + x0;
            for (int j = 0; j < bw; j++) acc[j] += row[j];
        }
        float *o0 = dst + x0;
        for (int j = 0; j < bw; j++) o0[j] = acc[j] * inv;
        for (int y = 1; y < H; y++) {
            int ya = y + r; if (ya >= H) ya = H - 1;
            int ys = y - r - 1; if (ys < 0) ys = 0;
            const float *ra = src + (size_t)ya * W + x0;
            const float *rs = src + (size_t)ys * W + x0;
            float *out = dst + (size_t)y * W + x0;
            for (int j = 0; j < bw; j++) {
                acc[j] += ra[j] - rs[j];
                out[j] = acc[j] * inv;
            }
        }
    }
}

static void gauss2d_fast_slice_f32(const float *in, float *out, float *tmp, int H, int W, float sigma) {
    if (sigma <= 0.1f) {
        memcpy(out, in, (size_t)H * (size_t)W * sizeof(float));
        return;
    }
    /* Single-thread slice version for outer-z OpenMP. Exact small kernel for sigma <= 2.2 */
    int rad = (int)ceilf(3.0f * sigma);
    if (rad > 16) rad = 16;
    int kw = 2 * rad + 1;
    float ker[33];
    float sum = 0.0f, inv2s2 = 0.5f / (sigma * sigma);
    for (int k = -rad; k <= rad; k++) {
        float w = expf(-((float)(k * k)) * inv2s2);
        ker[k + rad] = w; sum += w;
    }
    float invs = 1.0f / sum;
    for (int k = 0; k < kw; k++) ker[k] *= invs;

    /* Horizontal */
    for (int y = 0; y < H; y++) {
        const float *row = in + (size_t)y * W;
        float *drow = tmp + (size_t)y * W;
        for (int x = 0; x < rad && x < W; x++) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; k++) acc += row[reflect_idx(x + k, W)] * ker[k + rad];
            drow[x] = acc;
        }
        int xend = W - rad;
        for (int x = rad; x < xend; x++) {
            const float *p = row + x - rad;
            float acc = 0.0f;
            for (int k = 0; k < kw; k++) acc += p[k] * ker[k];
            drow[x] = acc;
        }
        for (int x = (xend > rad ? xend : rad); x < W; x++) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; k++) acc += row[reflect_idx(x + k, W)] * ker[k + rad];
            drow[x] = acc;
        }
    }
    /* Vertical (row-outer sequential SIMD.) */
    for (int y = 0; y < H; y++) {
        float *drow = out + (size_t)y * W;
        float w0 = ker[0];
        const float *s0 = tmp + (size_t)reflect_idx(y - rad, H) * W;
        for (int x = 0; x < W; x++) drow[x] = s0[x] * w0;
        for (int k = -rad + 1; k <= rad; k++) {
            float wk = ker[k + rad];
            const float *srow = tmp + (size_t)reflect_idx(y + k, H) * W;
            for (int x = 0; x < W; x++) drow[x] += srow[x] * wk;
        }
    }
}

/* 1D min-sum belief propagation along a line of length N with D states */
static void bp_pass_axis(const float *u, float *msg_out, int D, int M, int N, const float *trans, int axis_is_y) {
    /* u has shape (D, M, N) if .axis_is_y (rows of length N), or (D, Hc, Wc) with stride */
    if (!axis_is_y) {
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; m++) {
            float *fwd = (float *)malloc((size_t)D * N * sizeof(float));
            float *bwd = (float *)malloc((size_t)D * N * sizeof(float));
            float *prev = (float *)malloc((size_t)D * sizeof(float));
            memset(fwd, 0, (size_t)D * sizeof(float));
            for (int t = 1; t < N; t++) {
                for (int dp = 0; dp < D; dp++) prev[dp] = u[((size_t)dp * M + m) * N + (t - 1)] + fwd[(size_t)dp * N + (t - 1)];
                float mn_all = 1e30f;
                for (int dc = 0; dc < D; dc++) {
                    float best = 1e30f;
                    for (int dp = 0; dp < D; dp++) {
                        float v = prev[dp] + trans[dp * D + dc];
                        if (v < best) best = v;
                    }
                    fwd[(size_t)dc * N + t] = best;
                    if (best < mn_all) mn_all = best;
                }
                for (int dc = 0; dc < D; dc++) fwd[(size_t)dc * N + t] -= mn_all;
            }
            memset(bwd + (size_t)(N - 1), 0, (size_t)D * sizeof(float));
            for (int d = 0; d < D; d++) bwd[(size_t)d * N + (N - 1)] = 0.0f;
            for (int t = N - 2; t >= 0; t--) {
                for (int dp = 0; dp < D; dp++) prev[dp] = u[((size_t)dp * M + m) * N + (t + 1)] + bwd[(size_t)dp * N + (t + 1)];
                float mn_all = 1e30f;
                for (int dc = 0; dc < D; dc++) {
                    float best = 1e30f;
                    for (int dp = 0; dp < D; dp++) {
                        float v = prev[dp] + trans[dp * D + dc];
                        if (v < best) best = v;
                    }
                    bwd[(size_t)dc * N + t] = best;
                    if (best < mn_all) mn_all = best;
                }
                for (int dc = 0; dc < D; dc++) bwd[(size_t)dc * N + t] -= mn_all;
            }
            for (int d = 0; d < D; d++) {
                float *mo = msg_out + ((size_t)d * M + m) * N;
                const float *fd = fwd + (size_t)d * N;
                const float *bd = bwd + (size_t)d * N;
                for (int t = 0; t < N; t++) mo[t] = fd[t] + bd[t];
            }
            free(fwd); free(bwd); free(prev);
        }
    } else {
        /* M = Hc, N = Wc, propagate along y (0.Hc-1) for each column x (0.Wc-1) */
        const int Hc = M, Wc = N;
        #pragma omp parallel for schedule(static)
        for (int x = 0; x < Wc; x++) {
            float *fwd = (float *)malloc((size_t)D * Hc * sizeof(float));
            float *bwd = (float *)malloc((size_t)D * Hc * sizeof(float));
            float *prev = (float *)malloc((size_t)D * sizeof(float));
            for (int d = 0; d < D; d++) fwd[(size_t)d * Hc] = 0.0f;
            for (int y = 1; y < Hc; y++) {
                for (int dp = 0; dp < D; dp++) prev[dp] = u[((size_t)dp * Hc + (y - 1)) * Wc + x] + fwd[(size_t)dp * Hc + (y - 1)];
                float mn_all = 1e30f;
                for (int dc = 0; dc < D; dc++) {
                    float best = 1e30f;
                    for (int dp = 0; dp < D; dp++) {
                        float v = prev[dp] + trans[dp * D + dc];
                        if (v < best) best = v;
                    }
                    fwd[(size_t)dc * Hc + y] = best;
                    if (best < mn_all) mn_all = best;
                }
                for (int dc = 0; dc < D; dc++) fwd[(size_t)dc * Hc + y] -= mn_all;
            }
            for (int d = 0; d < D; d++) bwd[(size_t)d * Hc + (Hc - 1)] = 0.0f;
            for (int y = Hc - 2; y >= 0; y--) {
                for (int dp = 0; dp < D; dp++) prev[dp] = u[((size_t)dp * Hc + (y + 1)) * Wc + x] + bwd[(size_t)dp * Hc + (y + 1)];
                float mn_all = 1e30f;
                for (int dc = 0; dc < D; dc++) {
                    float best = 1e30f;
                    for (int dp = 0; dp < D; dp++) {
                        float v = prev[dp] + trans[dp * D + dc];
                        if (v < best) best = v;
                    }
                    bwd[(size_t)dc * Hc + y] = best;
                    if (best < mn_all) mn_all = best;
                }
                for (int dc = 0; dc < D; dc++) bwd[(size_t)dc * Hc + y] -= mn_all;
            }
            for (int d = 0; d < D; d++) {
                const float *fd = fwd + (size_t)d * Hc;
                const float *bd = bwd + (size_t)d * Hc;
                for (int y = 0; y < Hc; y++) msg_out[((size_t)d * Hc + y) * Wc + x] = fd[y] + bd[y];
            }
            free(fwd); free(bwd); free(prev);
        }
    }
}

/* Median-3x3 branchless 19-comparator helper */
static inline void cas(float *a, float *b) { float t = *a; if (*a > *b) { *a = *b; *b = t; } }
static float med9(float p0, float p1, float p2, float p3, float p4, float p5, float p6, float p7, float p8) {
    cas(&p1, &p2); cas(&p4, &p5); cas(&p7, &p8);
    cas(&p0, &p1); cas(&p3, &p4); cas(&p6, &p7);
    cas(&p1, &p2); cas(&p4, &p5); cas(&p7, &p8);
    cas(&p0, &p3); cas(&p5, &p8); cas(&p4, &p7);
    cas(&p3, &p6); cas(&p1, &p4); cas(&p2, &p5);
    cas(&p4, &p7); cas(&p4, &p2); cas(&p6, &p4);
    cas(&p4, &p2);
    return p4;
}

VCT_API int vct_fresnel_surface_lock_f32(
    const float *vol,      /* (D, H, W) float32 contiguous */
    int D, int H, int W,
    float anchor_w,
    float lam,
    float cap,
    int ds,
    int z_margin,
    float ref_z,
    float *z_out,          /* (H, W) float32 */
    float *conf_out,       /* (H, W) float32 */
    unsigned char *seam_out /* (H, W) uint8 (may be NULL) */
) {
    if (!vol || !z_out || !conf_out || D < 9 || D > 64 || H < 32 || W < 32) return -1;
    if (ds < 2) ds = 2;
    if (z_margin < 2) z_margin = 2;
    if (z_margin >= D / 2) z_margin = D / 2 - 1;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t DHW = (size_t)D * HW;

    /* 1. Fast subsampled median/MAD normalization */
    int st_xy = (H >= 128 && W >= 128) ? 4 : 1;
    int sh = (H + st_xy - 1) / st_xy;
    int sw = (W + st_xy - 1) / st_xy;
    size_t max_s = (size_t)D * sh * sw;
    float *samp = (float *)malloc(max_s * sizeof(float));
    size_t ns = 0;
    for (int z = 0; z < D; z++) {
        const float *sl = vol + (size_t)z * HW;
        for (int y = 0; y < H; y += st_xy) {
            const float *row = sl + (size_t)y * W;
            for (int x = 0; x < W; x += st_xy) {
                float v = row[x];
                if (v != 0.0f) samp[ns++] = v;
            }
        }
    }
    if (ns < 64) {
        ns = 0;
        for (int z = 0; z < D; z++) {
            const float *sl = vol + (size_t)z * HW;
            for (int y = 0; y < H; y += st_xy) {
                const float *row = sl + (size_t)y * W;
                for (int x = 0; x < W; x += st_xy) samp[ns++] = row[x];
            }
        }
    }
    float med = median_f32_inplace(samp, (int)ns);
    for (size_t i = 0; i < ns; i++) samp[i] = fabsf(samp[i] - med);
    float mad = median_f32_inplace(samp, (int)ns) * 1.4826f + 1e-5f;
    float inv_mad = 1.0f / mad;
    free(samp);

    /* 2. Normalized & in-plane smoothed volume (outer z OpenMP.) */
    float *vs = (float *)malloc(DHW * sizeof(float));
    float *score = (float *)malloc(DHW * sizeof(float));
    if (!vs || !score) { free(vs); free(score); return -2; }

    #pragma omp parallel
    {
        float *t1 = (float *)malloc(HW * sizeof(float));
        float *t2 = (float *)malloc(HW * sizeof(float));
        #pragma omp for schedule(static)
        for (int z = 0; z < D; z++) {
            const float *src = vol + (size_t)z * HW;
            for (size_t i = 0; i < HW; i++) t1[i] = (src[i] - med) * inv_mad;
            gauss2d_fast_slice_f32(t1, vs + (size_t)z * HW, t2, H, W, 1.4f);
        }
        free(t1); free(t2);
    }
    /* Light axial smooth (sigma_z = 0.35 -> 3-tap kernel [0.017, 0.966, 0.017] / wait exact 3-tap.) */
    {
        float w0 = expf(-0.5f / (0.35f * 0.35f));
        float norm = 1.0f / (1.0f + 2.0f * w0);
        float wc = norm, ws = w0 * norm;
        /* Store temporarily into score then copy back */
        #pragma omp parallel for schedule(static)
        for (int z = 0; z < D; z++) {
            const float *zm = vs + (size_t)(z > 0 ? z - 1 : 0) * HW;
            const float *z0 = vs + (size_t)z * HW;
            const float *zp = vs + (size_t)(z + 1 < D ? z + 1 : D - 1) * HW;
            float *dst = score + (size_t)z * HW;
            for (size_t i = 0; i < HW; i++) dst[i] = wc * z0[i] + ws * (zm[i] + zp[i]);
        }
        memcpy(vs, score, DHW * sizeof(float));
    }

    /* 3. Blindly extract canonical 1D axial air-papyrus Fresnel profile template (zero labels.) */
    int k_rad = D / 4; if (k_rad > 6) k_rad = 6;
    int kw = 2 * k_rad + 1;
    float tpl[15];
    {
        int lo = (int)floorf(ref_z + 0.5f) - 6; if (lo < k_rad) lo = k_rad;
        int hi = (int)floorf(ref_z + 0.5f) + 7; if (hi > D - k_rad) hi = D - k_rad;
        if (hi <= lo + 1) { lo = 2; hi = D - 2; }
        int max_p = sh * sw;
        float *pks = (float *)malloc((size_t)max_p * sizeof(float));
        int *zis = (int *)malloc((size_t)max_p * sizeof(int));
        int np = 0;
        for (int y = 0; y < H; y += st_xy) {
            for (int x = 0; x < W; x += st_xy) {
                size_t idx = (size_t)y * W + x;
                float best_v = -1e30f; int best_z = lo;
                for (int z = lo; z < hi; z++) {
                    float v = vs[(size_t)z * HW + idx];
                    if (v > best_v) { best_v = v; best_z = z; }
                }
                pks[np] = best_v; zis[np] = best_z; np++;
            }
        }
        float *ptmp = (float *)malloc((size_t)np * sizeof(float));
        memcpy(ptmp, pks, (size_t)np * sizeof(float));
        float thr = qselect_f32(ptmp, np, (int)(0.55f * (float)(np - 1)));
        free(ptmp);
        /* Gather up to 512 profiles */
        int cand_idx[512]; int nc = 0;
        int step = 1;
        int n_ok = 0;
        for (int i = 0; i < np; i++) if (pks[i] >= thr && zis[i] >= k_rad && zis[i] < D - k_rad) n_ok++;
        if (n_ok >= 32) {
            step = n_ok / 512; if (step < 1) step = 1;
            int seen = 0;
            for (int i = 0; i < np && nc < 512; i++) {
                if (pks[i] >= thr && zis[i] >= k_rad && zis[i] < D - k_rad) {
                    if ((seen % step) == 0) cand_idx[nc++] = i;
                    seen++;
                }
            }
            float col[512];
            float tmean = 0.0f;
            for (int k = -k_rad; k <= k_rad; k++) {
                for (int j = 0; j < nc; j++) {
                    int ci = cand_idx[j];
                    int py = (ci / sw) * st_xy;
                    int px = (ci % sw) * st_xy;
                    if (py >= H) py = H - 1;
                    if (px >= W) px = W - 1;
                    col[j] = vs[(size_t)(zis[ci] + k) * HW + (size_t)py * W + px];
                }
                tpl[k + k_rad] = median_f32_inplace(col, nc);
                tmean += tpl[k + k_rad];
            }
            tmean /= (float)kw;
            float tmean2 = 0.0f;
            for (int k = 0; k < kw; k++) {
                float hw = 0.5f - 0.5f * cosf(2.0f * 3.14159265359f * (float)k / (float)(kw - 1));
                tpl[k] = (tpl[k] - tmean) * hw;
                tmean2 += tpl[k];
            }
            tmean2 /= (float)kw;
            float nrm2 = 0.0f;
            for (int k = 0; k < kw; k++) { tpl[k] -= tmean2; nrm2 += tpl[k] * tpl[k]; }
            if (nrm2 > 1e-8f) {
                float invn = 1.0f / sqrtf(nrm2);
                for (int k = 0; k < kw; k++) tpl[k] *= invn;
            } else {
                nc = 0;
            }
        }
        if (nc < 32) {
            float tmean = 0.0f, nrm2 = 0.0f;
            for (int k = -k_rad; k <= k_rad; k++) {
                float r = (float)k / 2.4f;
                tpl[k + k_rad] = (1.0f - r * r) * expf(-0.5f * r * r);
                tmean += tpl[k + k_rad];
            }
            tmean /= (float)kw;
            for (int k = 0; k < kw; k++) { tpl[k] -= tmean; nrm2 += tpl[k] * tpl[k]; }
            float invn = 1.0f / (sqrtf(nrm2) + 1e-8f);
            for (int k = 0; k < kw; k++) tpl[k] *= invn;
        }
        free(pks); free(zis);
    }

    /* 4. 1D axial matched-filter correlation (sequential row-SIMD.) */
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        float *dst = score + (size_t)z * HW;
        memset(dst, 0, HW * sizeof(float));
        for (int k = -k_rad; k <= k_rad; k++) {
            int zz = clamp_i(z + k, 0, D - 1);
            float wk = tpl[k + k_rad];
            const float *src = vs + (size_t)zz * HW;
            for (size_t i = 0; i < HW; i++) dst[i] += src[i] * wk;
        }
    }
    free(vs);

    /* 5. Coarse grid unary cost (D, Hc, Wc) + 2D separable truncated-quadratic min-sum DP */
    int Hc = H / ds; if (Hc < 8) Hc = 8;
    int Wc = W / ds; if (Wc < 8) Wc = 8;
    size_t C = (size_t)Hc * (size_t)Wc;
    float *cost = (float *)malloc((size_t)D * C * sizeof(float));
    float *valid_w = (float *)malloc(C * sizeof(float));
    float inv_ds2 = 1.0f / (float)(ds * ds);
    #pragma omp parallel for schedule(static)
    for (int yc = 0; yc < Hc; yc++) {
        int y0 = yc * ds;
        for (int xc = 0; xc < Wc; xc++) {
            int x0 = xc * ds;
            int n_zero = 0;
            for (int dy = 0; dy < ds && (y0 + dy) < H; dy++) {
                for (int dx = 0; dx < ds && (x0 + dx) < W; dx++) {
                    size_t idx = (size_t)(y0 + dy) * W + (x0 + dx);
                    int az = 1;
                    for (int z = 0; z < D; z++) if (vol[(size_t)z * HW + idx] != 0.0f) { az = 0; break; }
                    n_zero += az;
                }
            }
            valid_w[(size_t)yc * Wc + xc] = 1.0f - (float)n_zero * inv_ds2;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        const float *sl = score + (size_t)z * HW;
        float anc = anchor_w * ((float)z - ref_z) * ((float)z - ref_z);
        float pen = (z < z_margin || z >= D - z_margin) ? 1000.0f : 0.0f;
        float *cd = cost + (size_t)z * C;
        for (int yc = 0; yc < Hc; yc++) {
            int y0 = yc * ds;
            for (int xc = 0; xc < Wc; xc++) {
                int x0 = xc * ds;
                float s = 0.0f; int cnt = 0;
                for (int dy = 0; dy < ds && (y0 + dy) < H; dy++) {
                    const float *row = sl + (size_t)(y0 + dy) * W + x0;
                    for (int dx = 0; dx < ds && (x0 + dx) < W; dx++) { s += row[dx]; cnt++; }
                }
                float mean_sc = (cnt > 0) ? (s / (float)cnt) : 0.0f;
                cd[(size_t)yc * Wc + xc] = -valid_w[(size_t)yc * Wc + xc] * mean_sc + anc + pen;
            }
        }
    }
    free(valid_w);

    float *trans = (float *)malloc((size_t)D * D * sizeof(float));
    for (int a = 0; a < D; a++) {
        for (int b = 0; b < D; b++) {
            float d = (float)(a - b);
            float v = lam * d * d;
            trans[a * D + b] = (v < cap) ? v : cap;
        }
    }
    float *msg_x = (float *)malloc((size_t)D * C * sizeof(float));
    float *msg_y = (float *)malloc((size_t)D * C * sizeof(float));
    float *utmp = (float *)malloc((size_t)D * C * sizeof(float));
    size_t DC = (size_t)D * C;

    bp_pass_axis(cost, msg_x, D, Hc, Wc, trans, 0);
    for (size_t i = 0; i < DC; i++) utmp[i] = cost[i] + 0.7f * msg_x[i];
    bp_pass_axis(utmp, msg_y, D, Hc, Wc, trans, 1);
    for (size_t i = 0; i < DC; i++) utmp[i] = cost[i] + 0.7f * msg_y[i];
    bp_pass_axis(utmp, msg_x, D, Hc, Wc, trans, 0);

    float *zc_idx = (float *)malloc(C * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < C; i++) {
        float best = 1e30f; int bi = (int)ref_z;
        for (int z = 0; z < D; z++) {
            float v = cost[(size_t)z * C + i] + 0.7f * (msg_x[(size_t)z * C + i] + msg_y[(size_t)z * C + i]);
            if (v < best) { best = v; bi = z; }
        }
        zc_idx[i] = (float)bi;
    }
    free(cost); free(trans); free(msg_x); free(msg_y); free(utmp);

    /* Detect coarse seam contours (|∇zc| >= 1.5) */
    unsigned char *seam_c = (unsigned char *)calloc(C, 1);
    for (int yc = 0; yc < Hc; yc++) {
        for (int xc = 0; xc < Wc; xc++) {
            float v = zc_idx[(size_t)yc * Wc + xc];
            float gy = (yc > 0) ? fabsf(v - zc_idx[(size_t)(yc - 1) * Wc + xc]) : 0.0f;
            float gx = (xc > 0) ? fabsf(v - zc_idx[(size_t)yc * Wc + (xc - 1)]) : 0.0f;
            if (gy >= 1.5f || gx >= 1.5f) seam_c[(size_t)yc * Wc + xc] = 1;
        }
    }

    /* 6. Bilinear upsample + full-res wrap-locked local ±3 refinement + parabolic sub-voxel lock. */
    float *z_sub = (float *)malloc(HW * sizeof(float));
    float *z_med = (float *)malloc(HW * sizeof(float));
    float sy_s = (float)Hc / (float)H;
    float sx_s = (float)Wc / (float)W;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        float yf = ((float)y + 0.5f) * sy_s - 0.5f;
        int y0 = clamp_i((int)floorf(yf), 0, Hc - 1);
        int y1 = clamp_i(y0 + 1, 0, Hc - 1);
        float wy = yf - floorf(yf); if (yf < 0.0f) wy = 0.0f; else if (y0 == Hc - 1) wy = 0.0f;
        int yn = clamp_i((int)floorf(yf + 0.5f), 0, Hc - 1);
        for (int x = 0; x < W; x++) {
            float xf = ((float)x + 0.5f) * sx_s - 0.5f;
            int x0 = clamp_i((int)floorf(xf), 0, Wc - 1);
            int x1 = clamp_i(x0 + 1, 0, Wc - 1);
            float wx = xf - floorf(xf); if (xf < 0.0f) wx = 0.0f; else if (x0 == Wc - 1) wx = 0.0f;
            int xn = clamp_i((int)floorf(xf + 0.5f), 0, Wc - 1);
            float zc_f = (1.0f - wy) * ((1.0f - wx) * zc_idx[(size_t)y0 * Wc + x0] + wx * zc_idx[(size_t)y0 * Wc + x1])
                       + wy * ((1.0f - wx) * zc_idx[(size_t)y1 * Wc + x0] + wx * zc_idx[(size_t)y1 * Wc + x1]);
            float w_a = seam_c[(size_t)yn * Wc + xn] ? 0.02f : 0.12f;
            int zb = clamp_i((int)floorf(zc_f + 0.5f), z_margin, D - z_margin - 1);
            size_t idx = (size_t)y * W + x;
            float best_sc = -1e30f; int best_z = zb;
            for (int d = -3; d <= 3; d++) {
                int zz = clamp_i(zb + d, z_margin, D - z_margin - 1);
                float df = (float)zz - zc_f;
                float sc = score[(size_t)zz * HW + idx] - w_a * df * df;
                if (sc > best_sc) { best_sc = sc; best_z = zz; }
            }
            float v0 = score[(size_t)best_z * HW + idx];
            float vm = score[(size_t)clamp_i(best_z - 1, 0, D - 1) * HW + idx];
            float vp = score[(size_t)clamp_i(best_z + 1, 0, D - 1) * HW + idx];
            float den = vm - 2.0f * v0 + vp;
            float dl = 0.0f;
            if (den < -1e-5f) {
                dl = 0.5f * (vm - vp) / den;
                if (dl < -0.5f) dl = -0.5f; else if (dl > 0.5f) dl = 0.5f;
            }
            float zf = (float)best_z + dl;
            if (zf < (float)z_margin) zf = (float)z_margin;
            if (zf > (float)(D - z_margin - 1)) zf = (float)(D - z_margin - 1);
            z_sub[idx] = zf;
            float cf = -den;
            conf_out[idx] = (cf < 0.0f) ? 0.0f : (cf > 10.0f ? 10.0f : cf);
        }
    }
    free(zc_idx); free(seam_c); free(score);

    /* 7. Edge-preserving 3x3 outlier despike + seam detection + bilateral polish */
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        int ym = (y > 0) ? y - 1 : 0;
        int yp = (y + 1 < H) ? y + 1 : H - 1;
        for (int x = 0; x < W; x++) {
            int xm = (x > 0) ? x - 1 : 0;
            int xp = (x + 1 < W) ? x + 1 : W - 1;
            float m = med9(
                z_sub[(size_t)ym * W + xm], z_sub[(size_t)ym * W + x], z_sub[(size_t)ym * W + xp],
                z_sub[(size_t)y * W + xm],  z_sub[(size_t)y * W + x],  z_sub[(size_t)y * W + xp],
                z_sub[(size_t)yp * W + xm], z_sub[(size_t)yp * W + x], z_sub[(size_t)yp * W + xp]
            );
            float v = z_sub[(size_t)y * W + x];
            z_med[(size_t)y * W + x] = (fabsf(v - m) > 1.6f) ? m : v;
        }
    }
    /* Smooth z_med with sigma=1.5 into z_sub for bilateral polish */
    gauss2d_fast_slice_f32(z_med, z_out, z_sub, H, W, 1.5f);
    const float inv_2b2 = 0.5f / (0.55f * 0.55f);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            size_t idx = (size_t)y * W + x;
            float v = z_med[idx];
            float gy = (y > 0) ? fabsf(v - z_med[(size_t)(y - 1) * W + x]) : 0.0f;
            float gx = (x > 0) ? fabsf(v - z_med[(size_t)y * W + (x - 1)]) : 0.0f;
            unsigned char is_s = (gy >= 1.5f || gx >= 1.5f) ? 1 : 0;
            if (seam_out) seam_out[idx] = is_s;
            if (is_s) {
                z_out[idx] = v;
            } else {
                float zs = z_out[idx];
                float df = v - zs;
                float gw = expf(-df * df * inv_2b2);
                z_out[idx] = gw * zs + (1.0f - gw) * v;
            }
        }
    }
    free(z_sub); free(z_med);
    return 0;
}

VCT_API int vct_reslice_cubic_f32(
    const float *vol,
    const float *z_star,
    int D, int H, int W,
    int out_d,          /* 1 = single mid slice, or D = full refocused slab */
    float *out
) {
    if (!vol || !z_star || !out || D < 4 || out_d < 1) return -1;
    const size_t HW = (size_t)H * (size_t)W;
    const float ref_z = (out_d == 1) ? 0.0f : (0.5f * (float)(D - 1));
    #pragma omp parallel for schedule(static)
    for (int oi = 0; oi < out_d; oi++) {
        float off = (out_d == 1) ? 0.0f : ((float)oi - ref_z);
        float *dst = out + (size_t)oi * HW;
        for (size_t i = 0; i < HW; i++) {
            float zf = z_star[i] + off;
            if (zf < 0.0f) zf = 0.0f;
            if (zf > (float)(D - 1) - 1e-4f) zf = (float)(D - 1) - 1e-4f;
            int z0 = (int)floorf(zf);
            float t = zf - (float)z0;
            int zm = (z0 > 0) ? z0 - 1 : 0;
            int z1 = (z0 + 1 < D) ? z0 + 1 : D - 1;
            int z2 = (z0 + 2 < D) ? z0 + 2 : D - 1;
            float p0 = vol[(size_t)zm * HW + i];
            float p1 = vol[(size_t)z0 * HW + i];
            float p2 = vol[(size_t)z1 * HW + i];
            float p3 = vol[(size_t)z2 * HW + i];
            float t2 = t * t, t3 = t2 * t;
            dst[i] = 0.5f * (
                2.0f * p1
                + (-p0 + p2) * t
                + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2
                + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3
            );
        }
    }
    return 0;
}

/* Fast O(1) Kovesi 3-pass box zero-blur low-frequency illumination equalizer */
VCT_API int vct_heal_seam_gain_f32(
    const float *img,
    const unsigned char *valid_mask,
    int H, int W,
    float sig_lf,
    float *out
) {
    if (!img || !out || H < 16 || W < 16) return -1;
    const size_t HW = (size_t)H * (size_t)W;
    float *num = (float *)malloc(HW * sizeof(float));
    float *den = (float *)malloc(HW * sizeof(float));
    float *tmp = (float *)malloc(HW * sizeof(float));
    float *samp = (float *)malloc(((HW + 15) / 16 + 16) * sizeof(float));
    if (!num || !den || !tmp || !samp) { free(num); free(den); free(tmp); free(samp); return -2; }

    size_t ns = 0;
    for (size_t i = 0; i < HW; i++) {
        float m = valid_mask ? (valid_mask[i] ? 1.0f : 0.0f) : 1.0f;
        num[i] = img[i] * m;
        den[i] = m;
        if ((i & 15) == 0 && m > 0.5f) samp[ns++] = img[i];
    }
    float g_med = (ns > 0) ? median_f32_inplace(samp, (int)ns) : 0.0f;
    free(samp);

    /* 3-pass box width matching sig_lf: w = sqrt(12*sig^2/3 + 1) = sqrt(4*sig^2 + 1) */
    int r = (int)floorf(sig_lf + 0.5f);
    if (r < 2) r = 2;
    if (r > (H < W ? H : W) / 3) r = (H < W ? H : W) / 3;
    for (int p = 0; p < 3; p++) {
        box_h_f32(num, tmp, H, W, r);
        box_v_f32(tmp, num, H, W, r);
        box_h_f32(den, tmp, H, W, r);
        box_v_f32(tmp, den, H, W, r);
    }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < HW; i++) {
        int v = valid_mask ? valid_mask[i] : 1;
        if (v) {
            float d = den[i] > 1e-4f ? den[i] : 1e-4f;
            out[i] = img[i] - (num[i] / d) + g_med;
        } else {
            out[i] = img[i];
        }
    }
    free(num); free(den); free(tmp);
    return 0;
}
