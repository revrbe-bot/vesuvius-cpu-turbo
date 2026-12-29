/*
 * geoseam_heal.c — 3D geodesic seam healing and cliff-aware equalization.
 *
 * Tracks a continuous recto surface across mesh seams, holes, and steep folds
 * using structure-tensor orientation guidance while preserving Z-chirality.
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

static inline float qselect_f32(float *a, int n, int k) {
    int l = 0, r = n - 1;
    while (l < r) {
        int mid = l + ((r - l) >> 1);
        float pv = a[mid];
        int i = l, j = r;
        while (i <= j) {
            while (a[i] < pv) i++;
            while (a[j] > pv) j--;
            if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (k <= j) r = j;
        else if (k >= i) l = i;
        else return a[k];
    }
    return a[k];
}

static float median_f32(float *a, int n) {
    if (n <= 0) return 0.0f;
    if (n & 1) return qselect_f32(a, n, n >> 1);
    float hi = qselect_f32(a, n, n >> 1);
    float lo = a[0];
    for (int i = 1; i < (n >> 1); i++) if (a[i] > lo) lo = a[i];
    return 0.5f * (lo + hi);
}

/* Fast separable 1D Gaussian along Z (small kernel, sigma <= 1.6) on (D, H, W) */
static void gauss_z_3d(const float *in, float *out, int D, int H, int W, float sigma) {
    int rad = (int)ceilf(3.0f * sigma);
    if (rad < 1) rad = 1;
    if (rad > 6) rad = 6;
    float ker[13]; float sum = 0.0f;
    float inv2 = 0.5f / (sigma * sigma);
    for (int k = -rad; k <= rad; k++) { float w = expf(-(float)(k * k) * inv2); ker[k + rad] = w; sum += w; }
    for (int k = 0; k < 2 * rad + 1; k++) ker[k] /= sum;
    size_t HW = (size_t)H * (size_t)W;
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        float *dst = out + (size_t)z * HW;
        memset(dst, 0, HW * sizeof(float));
        for (int k = -rad; k <= rad; k++) {
            int zs = clamp_i(z + k, 0, D - 1);
            float wk = ker[k + rad];
            const float *src = in + (size_t)zs * HW;
            for (size_t i = 0; i < HW; i++) dst[i] += wk * src[i];
        }
    }
}

/* Fast single-slice separable Gaussian (small sigma) */
static void gauss_2d_slice(const float *in, float *out, float *tmp, int H, int W, float sigma) {
    if (sigma <= 0.1f) { memcpy(out, in, (size_t)H * W * sizeof(float)); return; }
    int rad = (int)ceilf(3.0f * sigma);
    if (rad > 8) rad = 8;
    int kw = 2 * rad + 1;
    float ker[17]; float sum = 0.0f, inv2 = 0.5f / (sigma * sigma);
    for (int k = -rad; k <= rad; k++) { float w = expf(-(float)(k * k) * inv2); ker[k + rad] = w; sum += w; }
    for (int k = 0; k < kw; k++) ker[k] /= sum;
    for (int y = 0; y < H; y++) {
        const float *r = in + (size_t)y * W;
        float *t = tmp + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            float acc = 0.0f;
            if (x >= rad && x + rad < W) {
                const float *p = r + x - rad;
                for (int k = 0; k < kw; k++) acc += p[k] * ker[k];
            } else {
                for (int k = -rad; k <= rad; k++) acc += r[clamp_i(x + k, 0, W - 1)] * ker[k + rad];
            }
            t[x] = acc;
        }
    }
    for (int y = 0; y < H; y++) {
        float *o = out + (size_t)y * W;
        const float *s0 = tmp + (size_t)clamp_i(y - rad, 0, H - 1) * W;
        float w0 = ker[0];
        for (int x = 0; x < W; x++) o[x] = w0 * s0[x];
        for (int k = -rad + 1; k <= rad; k++) {
            float wk = ker[k + rad];
            const float *sr = tmp + (size_t)clamp_i(y + k, 0, H - 1) * W;
            for (int x = 0; x < W; x++) o[x] += wk * sr[x];
        }
    }
}

/* Fast O(1) 3-pass box Gaussian for large sigma (2D) */
static void box3_2d_f32(const float *in, float *out, float *tmp, int H, int W, float sigma) {
    int r = (int)floorf(sqrtf((12.0f * sigma * sigma / 3.0f) + 1.0f) * 0.5f);
    if (r < 1) r = 1;
    if (r > (H < W ? H : W) / 4) r = (H < W ? H : W) / 4;
    float inv = 1.0f / (float)(2 * r + 1);
    memcpy(out, in, (size_t)H * W * sizeof(float));
    for (int pass = 0; pass < 3; pass++) {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; y++) {
            const float *row = out + (size_t)y * W;
            float *d = tmp + (size_t)y * W;
            float acc = 0.0f;
            for (int k = -r; k <= r; k++) acc += row[clamp_i(k, 0, W - 1)];
            d[0] = acc * inv;
            for (int x = 1; x < W; x++) {
                acc += row[clamp_i(x + r, 0, W - 1)] - row[clamp_i(x - r - 1, 0, W - 1)];
                d[x] = acc * inv;
            }
        }
        const int BW = 64;
        #pragma omp parallel for schedule(static)
        for (int x0 = 0; x0 < W; x0 += BW) {
            int bw = (x0 + BW < W) ? BW : (W - x0);
            float acc[64];
            for (int j = 0; j < bw; j++) acc[j] = 0.0f;
            for (int k = -r; k <= r; k++) {
                const float *row = tmp + (size_t)clamp_i(k, 0, H - 1) * W + x0;
                for (int j = 0; j < bw; j++) acc[j] += row[j];
            }
            float *o0 = out + x0;
            for (int j = 0; j < bw; j++) o0[j] = acc[j] * inv;
            for (int y = 1; y < H; y++) {
                const float *ra = tmp + (size_t)clamp_i(y + r, 0, H - 1) * W + x0;
                const float *rs = tmp + (size_t)clamp_i(y - r - 1, 0, H - 1) * W + x0;
                float *d = out + (size_t)y * W + x0;
                for (int j = 0; j < bw; j++) { acc[j] += ra[j] - rs[j]; d[j] = acc[j] * inv; }
            }
        }
    }
}

/* Fast O(1) uniform 2D filter (r=3 -> 7x7 box) */
static void box1_2d_f32(const float *in, float *out, float *tmp, int H, int W, int r) {
    float inv = 1.0f / (float)(2 * r + 1);
    for (int y = 0; y < H; y++) {
        const float *row = in + (size_t)y * W;
        float *d = tmp + (size_t)y * W;
        float acc = 0.0f;
        for (int k = -r; k <= r; k++) acc += row[clamp_i(k, 0, W - 1)];
        d[0] = acc * inv;
        for (int x = 1; x < W; x++) {
            acc += row[clamp_i(x + r, 0, W - 1)] - row[clamp_i(x - r - 1, 0, W - 1)];
            d[x] = acc * inv;
        }
    }
    for (int x = 0; x < W; x++) {
        float acc = 0.0f;
        for (int k = -r; k <= r; k++) acc += tmp[(size_t)clamp_i(k, 0, H - 1) * W + x];
        out[x] = acc * inv;
        for (int y = 1; y < H; y++) {
            acc += tmp[(size_t)clamp_i(y + r, 0, H - 1) * W + x] - tmp[(size_t)clamp_i(y - r - 1, 0, H - 1) * W + x];
            out[(size_t)y * W + x] = acc * inv;
        }
    }
}

/* Tangent-guided 1D truncated-quadratic min-sum DP along W (OpenMP parallel across rows y.).
 * Arrays layout: cost[(z * h + y) * w + x], slope[(z * h + y) * w + x], we[y * w + x]. */
static void geodesic_dp_1d_row(
    const float *cost, const float *slope, const float *we, float *msg,
    int L, int h, int w, float lam, float cap, int fwd
) {
    size_t hw = (size_t)h * (size_t)w;
    float sgn = fwd ? 1.0f : -1.0f;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++) {
        float prev[64], nxt[64], s_col[64];
        int x_start = fwd ? 0 : (w - 1);
        for (int z = 0; z < L; z++) {
            float c0 = cost[(size_t)z * hw + (size_t)y * w + x_start];
            prev[z] = c0;
            msg[(size_t)z * hw + (size_t)y * w + x_start] = c0;
        }
        for (int step = 1; step < w; step++) {
            int x = fwd ? step : (w - 1 - step);
            int xp = fwd ? (x - 1) : (x + 1);
            float w_e = we[(size_t)y * w + x];
            float w_lam = w_e * lam;
            float w_cap = w_e * cap;
            float p_min = prev[0];
            for (int zp = 0; zp < L; zp++) {
                if (prev[zp] < p_min) p_min = prev[zp];
                s_col[zp] = (float)zp + slope[(size_t)zp * hw + (size_t)y * w + xp] * sgn;
            }
            float jump = p_min + w_cap;
            float n_min = 1e30f;
            for (int zc = 0; zc < L; zc++) {
                float best = jump;
                float zcf = (float)zc;
                for (int zp = 0; zp < L; zp++) {
                    float dz = zcf - s_col[zp];
                    float v = prev[zp] + w_lam * dz * dz;
                    if (v < best) best = v;
                }
                float val = cost[(size_t)zc * hw + (size_t)y * w + x] + best;
                nxt[zc] = val;
                if (val < n_min) n_min = val;
            }
            for (int zc = 0; zc < L; zc++) {
                float nv = nxt[zc] - n_min;
                prev[zc] = nv;
                msg[(size_t)zc * hw + (size_t)y * w + x] = nv;
            }
        }
    }
}

static void transpose_3d(const float *src, float *dst, int L, int h, int w) {
    size_t hw = (size_t)h * (size_t)w;
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < L; z++) {
        const float *s = src + (size_t)z * hw;
        float *d = dst + (size_t)z * hw;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                d[(size_t)x * h + y] = s[(size_t)y * w + x];
    }
}

VCT_API int vct_geoseam_heal_3d_f32(
    const float *vol, int D, int H, int W,
    int ds, int z_margin, float lam, float cap, float anchor_w,
    float cliff_thr, int crest_rad, float tether, int use_chiral,
    float *z_star_out, float *z_peak_out, float *cliff_out,
    unsigned char *hole_out, unsigned char *pdrop_out, double *meta_out
) {
    if (!vol || !z_star_out || !z_peak_out || D < 11 || D > 64 || H < 32 || W < 32) return -1;
    if (ds != 2 && ds != 4 && ds != 8) ds = 4;
    int L = D - 2 * z_margin;
    if (L < 3 || L > 64) return -2;

    size_t HW = (size_t)H * (size_t)W;
    int pdrop_thr = D / 6; if (pdrop_thr < 4) pdrop_thr = 4;

    unsigned char *valid = (unsigned char*)malloc(HW);
    unsigned char *hole = hole_out ? hole_out : (unsigned char*)malloc(HW);
    unsigned char *pdrop = pdrop_out ? pdrop_out : (unsigned char*)malloc(HW);
    if (!valid || !hole || !pdrop) return -3;

    /* 1. Hole & partial-z dropout detection */
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            size_t idx = (size_t)y * W + x;
            int zcnt = 0; float mx = 0.0f;
            for (int z = 0; z < D; z++) {
                float v = vol[(size_t)z * HW + idx];
                if (v <= 0.0f) zcnt++;
                else if (v > mx) mx = v;
            }
            unsigned char is_h = (mx <= 0.0f) ? 1 : 0;
            unsigned char is_p = (!is_h && zcnt >= pdrop_thr) ? 1 : 0;
            hole[idx] = is_h;
            pdrop[idx] = is_p;
            valid[idx] = (!is_h && !is_p) ? 1 : 0;
        }
    }

    /* 2. Half-res Z-smoothed volume & L2 Z-column-vector directional cliff detector */
    int hy = H / 2, hx = W / 2;
    size_t hxy = (size_t)hy * (size_t)hx;
    float *sub_h = (float*)malloc((size_t)D * hxy * sizeof(float));
    float *sm_h = (float*)malloc((size_t)D * hxy * sizeof(float));
    float *ly_h = (float*)calloc(hxy, sizeof(float));
    float *lx_h = (float*)calloc(hxy, sizeof(float));
    float *ly_bg = (float*)malloc(hxy * sizeof(float));
    float *lx_bg = (float*)malloc(hxy * sizeof(float));
    float *tmp_h = (float*)malloc(hxy * sizeof(float));
    unsigned char *hole_h = (unsigned char*)calloc(hxy, 1);
    if (!sub_h || !sm_h || !ly_h || !lx_h || !ly_bg || !lx_bg || !tmp_h || !hole_h) return -4;

    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        const float *s = vol + (size_t)z * HW;
        float *d = sub_h + (size_t)z * hxy;
        for (int y = 0; y < hy; y++) {
            const float *sr = s + (size_t)(2 * y) * W;
            float *dr = d + (size_t)y * hx;
            for (int x = 0; x < hx; x++) dr[x] = sr[2 * x];
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < hy; y++)
        for (int x = 0; x < hx; x++) {
            int hm = 0;
            for (int dy = -2; dy <= 2 && !hm; dy++) {
                int yy = clamp_i(y + dy, 0, hy - 1);
                for (int dx = -2; dx <= 2; dx++) {
                    int xx = clamp_i(x + dx, 0, hx - 1);
                    if (hole[(size_t)(2 * yy) * W + (2 * xx)]) { hm = 1; break; }
                }
            }
            hole_h[(size_t)y * hx + x] = (unsigned char)hm;
        }

    gauss_z_3d(sub_h, sm_h, D, hy, hx, 0.9f);
    float invD = 1.0f / (float)D;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < hy; y++) {
        for (int x = 0; x < hx; x++) {
            size_t i = (size_t)y * hx + x;
            if (y > 0) {
                float acc = 0.0f;
                for (int z = 0; z < D; z++) {
                    float d = sm_h[(size_t)z * hxy + i] - sm_h[(size_t)z * hxy + i - hx];
                    acc += d * d;
                }
                ly_h[i] = sqrtf(acc * invD + 1e-10f);
            }
            if (x > 0) {
                float acc = 0.0f;
                for (int z = 0; z < D; z++) {
                    float d = sm_h[(size_t)z * hxy + i] - sm_h[(size_t)z * hxy + i - 1];
                    acc += d * d;
                }
                lx_h[i] = sqrtf(acc * invD + 1e-10f);
            }
        }
    }
    free(sub_h); free(sm_h);

    /* Sample valid L2 column diffs for robust median/MAD */
    int max_s = 16384;
    float *samp = (float*)malloc((size_t)max_s * sizeof(float));
    int ns = 0, stride_s = (int)((hxy * 2) / (size_t)max_s); if (stride_s < 1) stride_s = 1;
    for (size_t i = 0; i < hxy && ns < max_s; i += (size_t)stride_s)
        if (!hole_h[i]) samp[ns++] = ly_h[i];
    for (size_t i = 0; i < hxy && ns < max_s; i += (size_t)stride_s)
        if (!hole_h[i]) samp[ns++] = lx_h[i];
    float med_l = (ns > 8) ? median_f32(samp, ns) : 1.0f;
    for (int i = 0; i < ns; i++) samp[i] = fabsf(samp[i] - med_l);
    float mad_l = ((ns > 8) ? median_f32(samp, ns) : 0.1f) * 1.4826f + 1e-5f;
    free(samp);

    box1_2d_f32(ly_h, ly_bg, tmp_h, hy, hx, 3);
    box1_2d_f32(lx_h, lx_bg, tmp_h, hy, hx, 3);
    float inv_denom = 1.0f / (3.5f * mad_l);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < hxy; i++) {
        if (hole_h[i]) { ly_h[i] = 0.0f; lx_h[i] = 0.0f; }
        else {
            float cy = (ly_h[i] - ly_bg[i]) * inv_denom;
            float cx = (lx_h[i] - lx_bg[i]) * inv_denom;
            if (cy < 0.0f) cy = 0.0f; if (cy > 8.0f) cy = 8.0f;
            if (cx < 0.0f) cx = 0.0f; if (cx > 8.0f) cx = 8.0f;
            ly_h[i] = cy; lx_h[i] = cx;
        }
    }
    free(ly_bg); free(lx_bg); free(tmp_h); free(hole_h);

    /* Upsample cliff_out if requested */
    if (cliff_out) {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; y++) {
            int yh = clamp_i(y / 2, 0, hy - 1);
            for (int x = 0; x < W; x++) {
                int xh = clamp_i(x / 2, 0, hx - 1);
                float a = ly_h[(size_t)yh * hx + xh], b = lx_h[(size_t)yh * hx + xh];
                cliff_out[(size_t)y * W + x] = (a > b) ? a : b;
            }
        }
    }

    /* 3. Coarse grid valid-weighted downsample & NN hole fill */
    int hc = H / ds, wc = W / ds;
    size_t hwc = (size_t)hc * (size_t)wc;
    float *vc = (float*)calloc((size_t)D * hwc, sizeof(float));
    unsigned char *valid_c = (unsigned char*)calloc(hwc, 1);
    float *cy_c = (float*)calloc(hwc, sizeof(float));
    float *cx_c = (float*)calloc(hwc, sizeof(float));
    int ds2 = ds / 2; if (ds2 < 1) ds2 = 1;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < hc; y++) {
        for (int x = 0; x < wc; x++) {
            int cnt = 0;
            for (int dy = 0; dy < ds; dy++)
                for (int dx = 0; dx < ds; dx++)
                    cnt += valid[(size_t)(y * ds + dy) * W + (x * ds + dx)];
            valid_c[(size_t)y * wc + x] = (cnt >= (int)ceilf(0.3f * (float)(ds * ds))) ? 1 : 0;
            if (valid_c[(size_t)y * wc + x]) {
                float icnt = 1.0f / (float)cnt;
                for (int z = 0; z < D; z++) {
                    const float *s = vol + (size_t)z * HW;
                    float acc = 0.0f;
                    for (int dy = 0; dy < ds; dy++) {
                        size_t ro = (size_t)(y * ds + dy) * W + (x * ds);
                        for (int dx = 0; dx < ds; dx++)
                            if (valid[ro + dx]) acc += s[ro + dx];
                    }
                    vc[(size_t)z * hwc + (size_t)y * wc + x] = acc * icnt;
                }
            }
            float my = 0.0f, mx = 0.0f;
            for (int dy = 0; dy < ds2; dy++) {
                int yh = clamp_i(y * ds2 + dy, 0, hy - 1);
                for (int dx = 0; dx < ds2; dx++) {
                    int xh = clamp_i(x * ds2 + dx, 0, hx - 1);
                    float vy = ly_h[(size_t)yh * hx + xh], vx = lx_h[(size_t)yh * hx + xh];
                    if (vy > my) my = vy;
                    if (vx > mx) mx = vx;
                }
            }
            cy_c[(size_t)y * wc + x] = my;
            cx_c[(size_t)y * wc + x] = mx;
        }
    }
    free(ly_h); free(lx_h);

    /* Fast multi-pass NN fill for invalid coarse cells (prevents zeros bleeding into structure tensor.) */
    int *nn_y = (int*)malloc(hwc * sizeof(int));
    int *nn_x = (int*)malloc(hwc * sizeof(int));
    unsigned char *filled = (unsigned char*)malloc(hwc);
    memcpy(filled, valid_c, hwc);
    for (int y = 0; y < hc; y++)
        for (int x = 0; x < wc; x++) { size_t i = (size_t)y * wc + x; nn_y[i] = y; nn_x[i] = x; }
    for (int it = 0; it < 32; it++) {
        int chg = 0;
        for (int y = 0; y < hc; y++) {
            for (int x = 0; x < wc; x++) {
                size_t i = (size_t)y * wc + x;
                if (filled[i]) continue;
                int dy4[4] = {-1, 1, 0, 0}, dx4[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; d++) {
                    int yn = y + dy4[d], xn = x + dx4[d];
                    if (yn >= 0 && yn < hc && xn >= 0 && xn < wc) {
                        size_t j = (size_t)yn * wc + xn;
                        if (filled[j]) { nn_y[i] = nn_y[j]; nn_x[i] = nn_x[j]; filled[i] = 2; chg = 1; break; }
                    }
                }
            }
        }
        for (size_t i = 0; i < hwc; i++) if (filled[i] == 2) filled[i] = 1;
        if (!chg) break;
    }
    for (size_t i = 0; i < hwc; i++) {
        if (!valid_c[i] && filled[i]) {
            size_t j = (size_t)nn_y[i] * wc + nn_x[i];
            for (int z = 0; z < D; z++) vc[(size_t)z * hwc + i] = vc[(size_t)z * hwc + j];
        }
    }
    free(nn_y); free(nn_x); free(filled);

    /* 4. 3D Structure-Tensor sheet tangent slopes (dz/dy, dz/dx) + planarity confidence */
    size_t Dhwc = (size_t)D * hwc;
    float *vs_c = (float*)malloc(Dhwc * sizeof(float));
    float *vsm_c = (float*)malloc(Dhwc * sizeof(float));
    float *jzz = (float*)malloc(Dhwc * sizeof(float));
    float *jzy = (float*)malloc(Dhwc * sizeof(float));
    float *jzx = (float*)malloc(Dhwc * sizeof(float));
    float *jyy = (float*)malloc(Dhwc * sizeof(float));
    float *jxx = (float*)malloc(Dhwc * sizeof(float));
    float *tmpc = (float*)malloc(hwc * sizeof(float));
    gauss_z_3d(vc, vs_c, D, hc, wc, 1.0f);
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        float *tloc = (float*)malloc(hwc * sizeof(float));
        gauss_2d_slice(vs_c + (size_t)z * hwc, vsm_c + (size_t)z * hwc, tloc, hc, wc, 1.4f);
        free(tloc);
    }
    free(vs_c);
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        int zm = (z > 0) ? z - 1 : 0, zp = (z < D - 1) ? z + 1 : D - 1;
        float idz = (z == 0 || z == D - 1) ? 1.0f : 0.5f;
        const float *cur = vsm_c + (size_t)z * hwc;
        const float *prevz = vsm_c + (size_t)zm * hwc;
        const float *nextz = vsm_c + (size_t)zp * hwc;
        for (int y = 0; y < hc; y++) {
            int ym = (y > 0) ? y - 1 : 0, yp = (y < hc - 1) ? y + 1 : hc - 1;
            float idy = (y == 0 || y == hc - 1) ? 1.0f : 0.5f;
            for (int x = 0; x < wc; x++) {
                int xm = (x > 0) ? x - 1 : 0, xp = (x < wc - 1) ? x + 1 : wc - 1;
                float idx = (x == 0 || x == wc - 1) ? 1.0f : 0.5f;
                size_t i = (size_t)y * wc + x;
                float gz = (nextz[i] - prevz[i]) * idz;
                float gy = (cur[(size_t)yp * wc + x] - cur[(size_t)ym * wc + x]) * idy;
                float gx = (cur[(size_t)y * wc + xp] - cur[(size_t)y * wc + xm]) * idx;
                jzz[(size_t)z * hwc + i] = gz * gz;
                jzy[(size_t)z * hwc + i] = gz * gy;
                jzx[(size_t)z * hwc + i] = gz * gx;
                jyy[(size_t)z * hwc + i] = gy * gy;
                jxx[(size_t)z * hwc + i] = gx * gx;
            }
        }
    }
    free(vsm_c);
    /* Smooth J components */
    float *jarr[5] = {jzz, jzy, jzx, jyy, jxx};
    float *jbuf = (float*)malloc(Dhwc * sizeof(float));
    for (int k = 0; k < 5; k++) {
        gauss_z_3d(jarr[k], jbuf, D, hc, wc, 1.2f);
        #pragma omp parallel for schedule(static)
        for (int z = 0; z < D; z++) {
            float *tloc = (float*)malloc(hwc * sizeof(float));
            gauss_2d_slice(jbuf + (size_t)z * hwc, jarr[k] + (size_t)z * hwc, tloc, hc, wc, 2.5f);
            free(tloc);
        }
    }
    free(jbuf); free(tmpc);
    /* Median jzz for eps */
    int nj = (int)((Dhwc < 8192) ? Dhwc : 8192);
    float *jsamp = (float*)malloc((size_t)nj * sizeof(float));
    size_t jst = Dhwc / (size_t)nj; if (jst < 1) jst = 1;
    int jcnt = 0;
    for (size_t i = 0; i < Dhwc && jcnt < nj; i += jst) jsamp[jcnt++] = jzz[i];
    float eps_j = 0.05f * median_f32(jsamp, jcnt) + 1e-4f;
    free(jsamp);

    size_t Lhwc = (size_t)L * hwc;
    float *sl_x = (float*)malloc(Lhwc * sizeof(float));
    float *sl_y = (float*)malloc(Lhwc * sizeof(float));
    float *py_mid = (float*)malloc(hwc * sizeof(float));
    float *px_mid = (float*)malloc(hwc * sizeof(float));
    int mid_z = D / 2;
    #pragma omp parallel for schedule(static)
    for (int zi = 0; zi < L; zi++) {
        int z = zi + z_margin;
        for (size_t i = 0; i < hwc; i++) {
            float zz = jzz[(size_t)z * hwc + i];
            float den = zz + eps_j;
            float py = -jzy[(size_t)z * hwc + i] / den;
            float px = -jzx[(size_t)z * hwc + i] / den;
            if (py < -1.2f) py = -1.2f; if (py > 1.2f) py = 1.2f;
            if (px < -1.2f) px = -1.2f; if (px > 1.2f) px = 1.2f;
            float tr = zz + jyy[(size_t)z * hwc + i] + jxx[(size_t)z * hwc + i] + 1e-6f;
            float pc = (zz / tr) * (zz / den);
            float cg = (pc - 0.15f) / 0.35f;
            if (cg < 0.0f) cg = 0.0f; if (cg > 1.0f) cg = 1.0f;
            sl_x[(size_t)zi * hwc + i] = (cx_c[i] < cliff_thr) ? (px * cg) : 0.0f;
            sl_y[(size_t)zi * hwc + i] = (cy_c[i] < cliff_thr) ? (py * cg) : 0.0f;
            if (z == mid_z) { py_mid[i] = py; px_mid[i] = px; }
        }
    }
    free(jzz); free(jzy); free(jzx); free(jyy); free(jxx);

    /* 5. Blind self-calibrated centered 1D Fresnel template (K=5 -> 11 taps) */
    const int K = 5, TW = 11;
    int *pks = (int*)malloc(hwc * sizeof(int));
    float *pkv = (float*)malloc(hwc * sizeof(float));
    float *vsamp = (float*)malloc(hwc * sizeof(float));
    int nv = 0;
    for (size_t i = 0; i < hwc; i++) {
        int bz = z_margin; float bv = -1e30f;
        for (int z = z_margin; z < D - z_margin; z++) {
            float v = vc[(size_t)z * hwc + i];
            if (v > bv) { bv = v; bz = z; }
        }
        pks[i] = bz; pkv[i] = bv;
        if (valid_c[i]) vsamp[nv++] = bv;
    }
    float p65 = (nv > 16) ? qselect_f32(vsamp, nv, (int)(0.65f * (float)(nv - 1))) : 0.0f;
    free(vsamp);

    size_t *sel = (size_t*)malloc(hwc * sizeof(size_t));
    int nsel = 0;
    for (size_t i = 0; i < hwc; i++)
        if (valid_c[i] && pkv[i] >= p65 && pks[i] >= K && pks[i] < D - K) sel[nsel++] = i;
    free(pkv);

    float tmpl[TW];
    if (nsel < 32) {
        for (int o = -K; o <= K; o++) tmpl[o + K] = expf(-0.5f * ((float)o / 2.2f) * ((float)o / 2.2f));
    } else {
        int take = (nsel > 2000) ? 2000 : nsel;
        int stp = nsel / take; if (stp < 1) stp = 1;
        float *pbuf = (float*)malloc((size_t)take * sizeof(float));
        for (int o = -K; o <= K; o++) {
            int m = 0;
            for (int j = 0; j < nsel && m < take; j += stp) {
                size_t ci = sel[j];
                pbuf[m++] = vc[(size_t)(pks[ci] + o) * hwc + ci];
            }
            tmpl[o + K] = median_f32(pbuf, m);
        }
        free(pbuf);
        /* Recenter peak strictly to index K */
        int ic = 0;
        for (int k = 1; k < TW; k++) if (tmpl[k] > tmpl[ic]) ic = k;
        if (ic != K) {
            float rt[TW];
            for (int k = 0; k < TW; k++) rt[k] = tmpl[(k - (K - ic) + TW) % TW];
            memcpy(tmpl, rt, sizeof(rt));
        }
    }
    free(pks); free(sel);
    float tm = 0.0f; for (int k = 0; k < TW; k++) tm += tmpl[k]; tm /= (float)TW;
    float tn = 0.0f; for (int k = 0; k < TW; k++) { tmpl[k] -= tm; tn += tmpl[k] * tmpl[k]; }
    float inv_tn = 1.0f / sqrtf(tn + 1e-8f);
    for (int k = 0; k < TW; k++) tmpl[k] *= inv_tn;

    /* 6. Pure NCC cost volume + gentle center anchor */
    float *cost = (float*)malloc(Lhwc * sizeof(float));
    float ref_z = 0.5f * (float)(D - 1);
    #pragma omp parallel for schedule(static)
    for (int zi = 0; zi < L; zi++) {
        int z = zi + z_margin;
        int lo = (z - K > 0) ? (z - K) : 0;
        int hi = (z + K + 1 < D) ? (z + K + 1) : D;
        int len = hi - lo;
        float anc = anchor_w * ((float)z - ref_z) * ((float)z - ref_z);
        for (size_t i = 0; i < hwc; i++) {
            if (!valid_c[i]) { cost[(size_t)zi * hwc + i] = 0.0f; continue; }
            float pm = 0.0f;
            for (int zz = lo; zz < hi; zz++) pm += vc[(size_t)zz * hwc + i];
            pm /= (float)len;
            float num = 0.0f, p2 = 0.0f, t2 = 0.0f;
            for (int zz = lo; zz < hi; zz++) {
                float pc = vc[(size_t)zz * hwc + i] - pm;
                float tv = tmpl[zz - (z - K)];
                num += pc * tv; p2 += pc * pc; t2 += tv * tv;
            }
            float ncc = num / sqrtf(p2 * t2 + 1e-6f);
            cost[(size_t)zi * hwc + i] = (1.0f - ncc) + anc;
        }
    }
    free(vc);

    /* 7. Directional cliff-gated 2-pass geodesic DP (X <-> Y <-> X) */
    float *wx = (float*)malloc(hwc * sizeof(float));
    float *wy = (float*)malloc(hwc * sizeof(float));
    int cliff_cnt = 0;
    for (size_t i = 0; i < hwc; i++) {
        float cmax = (cx_c[i] > cy_c[i]) ? cx_c[i] : cy_c[i];
        if (cmax >= cliff_thr) cliff_cnt++;
        wx[i] = valid_c[i] ? ((cx_c[i] >= cliff_thr) ? 0.005f : 1.0f) : 1.5f;
        wy[i] = valid_c[i] ? ((cy_c[i] >= cliff_thr) ? 0.005f : 1.0f) : 1.5f;
    }
    float *mr = (float*)malloc(Lhwc * sizeof(float));
    float *ml = (float*)malloc(Lhwc * sizeof(float));
    float *tx = (float*)malloc(Lhwc * sizeof(float));
    float *txT = (float*)malloc(Lhwc * sizeof(float));
    float *syT = (float*)malloc(Lhwc * sizeof(float));
    float *wyT = (float*)malloc(hwc * sizeof(float));
    float *md = (float*)malloc(Lhwc * sizeof(float));
    float *mu = (float*)malloc(Lhwc * sizeof(float));

    geodesic_dp_1d_row(cost, sl_x, wx, mr, L, hc, wc, lam, cap, 1);
    geodesic_dp_1d_row(cost, sl_x, wx, ml, L, hc, wc, lam, cap, 0);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < Lhwc; i++) tx[i] = mr[i] + ml[i] - cost[i];
    free(cost);

    transpose_3d(tx, txT, L, hc, wc);
    transpose_3d(sl_y, syT, L, hc, wc);
    for (int y = 0; y < hc; y++)
        for (int x = 0; x < wc; x++) wyT[(size_t)x * hc + y] = wy[(size_t)y * wc + x];
    geodesic_dp_1d_row(txT, syT, wyT, md, L, wc, hc, lam, cap, 1);
    geodesic_dp_1d_row(txT, syT, wyT, mu, L, wc, hc, lam, cap, 0);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < Lhwc; i++) txT[i] = md[i] + mu[i] - txT[i];
    transpose_3d(txT, tx, L, wc, hc);
    free(txT); free(syT); free(wyT); free(md); free(mu); free(sl_y); free(wy);

    geodesic_dp_1d_row(tx, sl_x, wx, mr, L, hc, wc, lam * 0.55f, cap, 1);
    geodesic_dp_1d_row(tx, sl_x, wx, ml, L, hc, wc, lam * 0.55f, cap, 0);

    float *zc = (float*)malloc(hwc * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < hwc; i++) {
        int bz = 0; float bv = 1e30f;
        for (int zi = 0; zi < L; zi++) {
            float v = mr[(size_t)zi * hwc + i] + ml[(size_t)zi * hwc + i] - tx[(size_t)zi * hwc + i];
            if (v < bv) { bv = v; bz = zi; }
        }
        zc[i] = (float)(bz + z_margin);
    }
    free(mr); free(ml); free(tx); free(sl_x); free(wx);

    /* 8. Plane-consistent harmonic membrane hole inpainting on coarse grid */
    int any_hole_c = 0;
    for (size_t i = 0; i < hwc; i++) if (!valid_c[i]) { any_hole_c = 1; break; }
    if (any_hole_c) {
        /* NN init */
        unsigned char *fl2 = (unsigned char*)malloc(hwc); memcpy(fl2, valid_c, hwc);
        for (int it = 0; it < 32; it++) {
            int chg = 0;
            for (int y = 0; y < hc; y++)
                for (int x = 0; x < wc; x++) {
                    size_t i = (size_t)y * wc + x; if (fl2[i]) continue;
                    int dy4[4] = {-1, 1, 0, 0}, dx4[4] = {0, 0, -1, 1};
                    for (int d = 0; d < 4; d++) {
                        int yn = y + dy4[d], xn = x + dx4[d];
                        if (yn >= 0 && yn < hc && xn >= 0 && xn < wc && fl2[(size_t)yn * wc + xn] == 1) {
                            zc[i] = zc[(size_t)yn * wc + xn]; fl2[i] = 2; chg = 1; break;
                        }
                    }
                }
            for (size_t i = 0; i < hwc; i++) if (fl2[i] == 2) fl2[i] = 1;
            if (!chg) break;
        }
        free(fl2);
        float *zn = (float*)malloc(hwc * sizeof(float));
        for (size_t i = 0; i < hwc; i++) {
            if (py_mid[i] < -0.8f) py_mid[i] = -0.8f; if (py_mid[i] > 0.8f) py_mid[i] = 0.8f;
            if (px_mid[i] < -0.8f) px_mid[i] = -0.8f; if (px_mid[i] > 0.8f) px_mid[i] = 0.8f;
        }
        for (int it = 0; it < 70; it++) {
            for (int y = 0; y < hc; y++) {
                int ym = (y > 0) ? y - 1 : 0, yp = (y < hc - 1) ? y + 1 : hc - 1;
                for (int x = 0; x < wc; x++) {
                    size_t i = (size_t)y * wc + x;
                    if (valid_c[i]) { zn[i] = zc[i]; continue; }
                    int xm = (x > 0) ? x - 1 : 0, xp = (x < wc - 1) ? x + 1 : wc - 1;
                    float up = zc[(size_t)ym * wc + x] + py_mid[(size_t)ym * wc + x];
                    float dn = zc[(size_t)yp * wc + x] - py_mid[(size_t)yp * wc + x];
                    float lt = zc[(size_t)y * wc + xm] + px_mid[(size_t)y * wc + xm];
                    float rt = zc[(size_t)y * wc + xp] - px_mid[(size_t)y * wc + xp];
                    zn[i] = 0.35f * zc[i] + 0.65f * 0.25f * (up + dn + lt + rt);
                }
            }
            memcpy(zc, zn, hwc * sizeof(float));
        }
        free(zn);
    }
    free(py_mid); free(px_mid);

    /* Dilated coarse cliff mask for sharp upsampling */
    unsigned char *nc_c = (unsigned char*)calloc(hwc, 1);
    for (int y = 0; y < hc; y++)
        for (int x = 0; x < wc; x++) {
            int hit = 0;
            for (int dy = -1; dy <= 1 && !hit; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    size_t j = (size_t)clamp_i(y + dy, 0, hc - 1) * wc + clamp_i(x + dx, 0, wc - 1);
                    if (cx_c[j] >= cliff_thr || cy_c[j] >= cliff_thr) { hit = 1; break; }
                }
            nc_c[(size_t)y * wc + x] = (unsigned char)hit;
        }
    free(cx_c); free(cy_c); free(valid_c);

    /* 9. Cliff-aware upsample + full-res Z-smoothed narrow-band parabolic sub-voxel crest lock */
    float *z_guide = (float*)malloc(HW * sizeof(float));
    float sy_r = (float)hc / (float)H, sx_r = (float)wc / (float)W;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        int yn = clamp_i(y / ds, 0, hc - 1);
        float fy = ((float)y + 0.5f) * sy_r - 0.5f;
        if (fy < 0.0f) fy = 0.0f; if (fy > (float)(hc - 1)) fy = (float)(hc - 1);
        int y0 = (int)fy, y1 = (y0 + 1 < hc) ? y0 + 1 : y0;
        float ty = fy - (float)y0;
        for (int x = 0; x < W; x++) {
            int xn = clamp_i(x / ds, 0, wc - 1);
            if (nc_c[(size_t)yn * wc + xn]) {
                z_guide[(size_t)y * W + x] = zc[(size_t)yn * wc + xn];
            } else {
                float fx = ((float)x + 0.5f) * sx_r - 0.5f;
                if (fx < 0.0f) fx = 0.0f; if (fx > (float)(wc - 1)) fx = (float)(wc - 1);
                int x0 = (int)fx, x1 = (x0 + 1 < wc) ? x0 + 1 : x0;
                float tx_ = fx - (float)x0;
                float v00 = zc[(size_t)y0 * wc + x0], v01 = zc[(size_t)y0 * wc + x1];
                float v10 = zc[(size_t)y1 * wc + x0], v11 = zc[(size_t)y1 * wc + x1];
                z_guide[(size_t)y * W + x] = (1.0f - ty) * ((1.0f - tx_) * v00 + tx_ * v01) + ty * ((1.0f - tx_) * v10 + tx_ * v11);
            }
        }
    }
    free(zc); free(nc_c);

    /* Estimate dynamic range on mid-slice for optional crest_rad >= 1 tether */
    float dyn_g = 1.0f;
    if (crest_rad > 0) {
        int ns2 = 4096;
        float *ds2_buf = (float*)malloc((size_t)ns2 * sizeof(float));
        int cnt2 = 0;
        size_t st2 = HW / (size_t)ns2; if (st2 < 1) st2 = 1;
        for (size_t i = 0; i < HW && cnt2 < ns2; i += st2)
            if (valid[i]) ds2_buf[cnt2++] = vol[(size_t)(D / 2) * HW + i];
        if (cnt2 > 32) {
            float p10 = qselect_f32(ds2_buf, cnt2, (int)(0.10f * (cnt2 - 1)));
            float p95 = qselect_f32(ds2_buf, cnt2, (int)(0.95f * (cnt2 - 1)));
            dyn_g = (p95 - p10 > 1e-4f) ? (p95 - p10) : 1.0f;
        }
        free(ds2_buf);
    }

    /* Full-res Z-smoothed local crest check without allocating a full 3D copy. */
    float *z_tmp = (float*)malloc(HW * sizeof(float));
    /* Inline 5-tap Z Gaussian weights (sigma=0.9) */
    float kz[5]; float ks = 0.0f;
    for (int k = -2; k <= 2; k++) { kz[k + 2] = expf(-0.5f * (float)(k * k) / 0.81f); ks += kz[k + 2]; }
    for (int k = 0; k < 5; k++) kz[k] /= ks;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            size_t i = (size_t)y * W + x;
            float zg = z_guide[i];
            if (!valid[i]) { z_tmp[i] = zg; continue; }
            int zb = clamp_i((int)floorf(zg + 0.5f), 1, D - 2);
            int bz = zb;
            float bv = -1e30f;
            for (int off = -crest_rad; off <= crest_rad; off++) {
                int zt = clamp_i(zb + off, 1, D - 2);
                float sv = 0.0f;
                for (int k = -2; k <= 2; k++)
                    sv += kz[k + 2] * vol[(size_t)clamp_i(zt + k, 0, D - 1) * HW + i];
                float score = sv - tether * dyn_g * (float)(off * off);
                if (score > bv) { bv = score; bz = zt; }
            }
            float ym = 0.0f, yc = 0.0f, yp = 0.0f;
            for (int k = -2; k <= 2; k++) {
                ym += kz[k + 2] * vol[(size_t)clamp_i(bz - 1 + k, 0, D - 1) * HW + i];
                yc += kz[k + 2] * vol[(size_t)clamp_i(bz + k, 0, D - 1) * HW + i];
                yp += kz[k + 2] * vol[(size_t)clamp_i(bz + 1 + k, 0, D - 1) * HW + i];
            }
            float denom = ym - 2.0f * yc + yp;
            float delta = (denom < -1e-4f) ? (0.5f * (ym - yp) / (denom - 1e-6f)) : 0.0f;
            if (delta < -0.75f) delta = -0.75f; if (delta > 0.75f) delta = 0.75f;
            float zp = (float)bz + delta;
            if (zp < 0.5f) zp = 0.5f; if (zp > (float)D - 1.5f) zp = (float)D - 1.5f;
            z_tmp[i] = zp;
        }
    }
    free(z_guide);

    /* 10. 2-iter edge/cliff-preserving bilateral polish on z_peak (crushes j1.5.) */
    const float inv_2s = 0.5f / (2.0f * 2.0f);
    const float inv_2r = 0.5f / (1.5f * 1.5f);
    float ws[25];
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++) ws[(dy + 2) * 5 + (dx + 2)] = expf(-(float)(dy * dy + dx * dx) * inv_2s);

    float *z_cur = z_tmp;
    float *z_nxt = z_peak_out;
    for (int it = 0; it < 2; it++) {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                size_t i = (size_t)y * W + x;
                float cf_v = cliff_out ? cliff_out[i] : 0.0f;
                if (!valid[i] || cf_v > 1.2f) { z_nxt[i] = z_cur[i]; continue; }
                float z0 = z_cur[i], num = 0.0f, den = 0.0f;
                for (int dy = -2; dy <= 2; dy++) {
                    int yy = clamp_i(y + dy, 0, H - 1);
                    for (int dx = -2; dx <= 2; dx++) {
                        int xx = clamp_i(x + dx, 0, W - 1);
                        size_t j = (size_t)yy * W + xx;
                        float cf_j = cliff_out ? cliff_out[j] : 0.0f;
                        if (!valid[j] || cf_j > 1.2f) continue;
                        float zn = z_cur[j];
                        float dz = zn - z0;
                        float w = ws[(dy + 2) * 5 + (dx + 2)] * expf(-(dz * dz) * inv_2r);
                        num += w * zn; den += w;
                    }
                }
                z_nxt[i] = (den > 1e-4f) ? (num / den) : z0;
            }
        }
        if (it == 0) {
            memcpy(z_cur, z_nxt, HW * sizeof(float));
        }
    }
    free(z_tmp);

    /* 11. Chirality-preserving Fresnel inflection lock */
    double off_dom = 0.0, off_rise = 0.0, off_fall = 0.0;
    if (use_chiral) {
        double prof[13] = {0};
        int cnt_c = 0;
        size_t stc = HW / 8000; if (stc < 1) stc = 1;
        for (size_t i = 0; i < HW; i += stc) {
            if (!valid[i]) continue;
            if (cliff_out && cliff_out[i] >= 1.2f) continue;
            float zp = z_peak_out[i];
            for (int oi = 0; oi < 13; oi++) {
                float zq = zp + (float)(oi - 6);
                if (zq < 0.0f) zq = 0.0f; if (zq > (float)D - 1.001f) zq = (float)D - 1.001f;
                int z0 = (int)zq;
                float fr = zq - (float)z0;
                prof[oi] += (double)((1.0f - fr) * vol[(size_t)z0 * HW + i] + fr * vol[(size_t)(z0 + 1) * HW + i]);
            }
            cnt_c++;
        }
        if (cnt_c >= 64) {
            for (int oi = 0; oi < 13; oi++) prof[oi] /= (double)cnt_c;
            double d1[13];
            d1[0] = prof[1] - prof[0];
            d1[12] = prof[12] - prof[11];
            for (int oi = 1; oi < 12; oi++) d1[oi] = 0.5 * (prof[oi + 1] - prof[oi - 1]);
            int ir = 0, ifl = 7;
            for (int oi = 1; oi < 6; oi++) if (d1[oi] > d1[ir]) ir = oi;
            for (int oi = 8; oi < 13; oi++) if (d1[oi] < d1[ifl]) ifl = oi;
            off_rise = (double)(ir - 6);
            off_fall = (double)(ifl - 6);
            off_dom = (d1[ir] >= -d1[ifl]) ? off_rise : off_fall;
        }
    }
    float shift = use_chiral ? (float)(0.5 * off_dom) : 0.0f;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < HW; i++) {
        float z = z_peak_out[i] + shift;
        if (z < 0.0f) z = 0.0f; if (z > (float)(D - 1)) z = (float)(D - 1);
        z_star_out[i] = z;
    }

    if (meta_out) {
        meta_out[0] = off_dom;
        meta_out[1] = off_rise;
        meta_out[2] = off_fall;
        meta_out[3] = (double)cliff_cnt / (double)hwc;
    }
    free(valid);
    if (!hole_out) free(hole);
    if (!pdrop_out) free(pdrop);
    return 0;
}

VCT_API int vct_cliff_aware_heal_f32(
    const float *img, const unsigned char *valid, const float *cliff,
    int H, int W, float sig_lf, float *out
) {
    if (!img || !out || H < 8 || W < 8) return -1;
    size_t HW = (size_t)H * (size_t)W;
    float *wbuf = (float*)malloc(HW * sizeof(float));
    float *iwbuf = (float*)malloc(HW * sizeof(float));
    float *wsm = (float*)malloc(HW * sizeof(float));
    float *ism = (float*)malloc(HW * sizeof(float));
    float *tmp = (float*)malloc(HW * sizeof(float));
    float *samp = (float*)malloc(8192 * sizeof(float));
    if (!wbuf || !iwbuf || !wsm || !ism || !tmp || !samp) return -2;

    size_t st = HW / 8192; if (st < 1) st = 1;
    int ns = 0;
    for (size_t i = 0; i < HW && ns < 8192; i += st)
        if (!valid || valid[i]) samp[ns++] = img[i];
    float ref = (ns > 16) ? median_f32(samp, ns) : 1.0f;
    free(samp);
    if (ref <= 1e-5f) { memcpy(out, img, HW * sizeof(float)); free(wbuf); free(iwbuf); free(wsm); free(ism); free(tmp); return 0; }

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < HW; i++) {
        int ok = (!valid || valid[i]) && (!cliff || cliff[i] < 2.5f);
        float w = ok ? 1.0f : 0.0f;
        wbuf[i] = w;
        iwbuf[i] = img[i] * w;
    }
    box3_2d_f32(wbuf, wsm, tmp, H, W, sig_lf);
    box3_2d_f32(iwbuf, ism, tmp, H, W, sig_lf);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < HW; i++) {
        if (valid && !valid[i]) { out[i] = img[i]; continue; }
        float wm = (wsm[i] > 1e-3f) ? wsm[i] : 1e-3f;
        float loc = ism[i] / wm;
        float den = (loc > 0.20f * ref) ? loc : (0.20f * ref);
        float g = ref / den;
        if (g < 0.35f) g = 0.35f; if (g > 3.2f) g = 3.2f;
        out[i] = img[i] * g;
    }
    free(wbuf); free(iwbuf); free(wsm); free(ism); free(tmp);
    return 0;
}
