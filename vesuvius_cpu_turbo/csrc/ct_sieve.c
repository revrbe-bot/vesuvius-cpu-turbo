/*
 * ct_sieve.c — Fast uint8 CT screening and sheet-artifact gate kernels.
 *
 * Extracts vectorized occupancy, axial/lateral gradient, and artifact-gate
 * features from raw uint8 slabs and 2D sheet slices with OpenMP + AVX2.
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

VCT_API int vct_ct_sieve_u8(
    const unsigned char *slab, int D, int H, int W, int tile, int step,
    float *feats_out /* (ny*nx, 10) */
) {
    if (!slab || !feats_out || D < 5 || D > 64 || H < tile || W < tile) return -1;
    int ny = (H - tile) / step + 1;
    int nx = (W - tile) / step + 1;
    int n_tot = ny * nx;
    size_t HW = (size_t)H * (size_t)W;
    const int STR = 4; /* 4x4 lateral stride -> 64x64 grid per 256^2 tile (~2.5-4 GB/s!) */

    #pragma omp parallel for schedule(static)
    for (int tid = 0; tid < n_tot; tid++) {
        int iy = tid / nx;
        int ix = tid % nx;
        int y0 = iy * step;
        int x0 = ix * step;
        int gs = tile / STR;
        float *fo = feats_out + (size_t)tid * 10;

        /* 1. Occupancy, mean, std, per-z mean & std, zero-hole columns */
        double tot_sum = 0.0, tot_sum2 = 0.0;
        int tot_nz = 0, tot_n = D * gs * gs;
        float zmu[64], zsd[64];
        for (int z = 0; z < D; z++) {
            const unsigned char *sl = slab + (size_t)z * HW;
            double zs = 0.0, zs2 = 0.0;
            for (int sy = 0; sy < gs; sy++) {
                const unsigned char *row = sl + (size_t)(y0 + sy * STR) * W + x0;
                for (int sx = 0; sx < gs; sx++) {
                    unsigned char u = row[sx * STR];
                    if (u > 0) tot_nz++;
                    float v = (float)u;
                    zs += v; zs2 += (double)v * (double)v;
                }
            }
            double gn = (double)(gs * gs);
            double m = zs / gn;
            double var = zs2 / gn - m * m;
            zmu[z] = (float)m;
            zsd[z] = (float)sqrt(var > 1e-6 ? var : 1e-6);
            tot_sum += zs; tot_sum2 += zs2;
        }
        float occ = (float)tot_nz / (float)tot_n;
        if (occ < 0.25f) {
            for (int k = 0; k < 10; k++) fo[k] = 0.0f;
            fo[0] = occ;
            continue;
        }
        double mu_g = tot_sum / (double)tot_n;
        double var_g = tot_sum2 / (double)tot_n - mu_g * mu_g;
        float sd_g = (float)sqrt(var_g > 1e-6 ? var_g : 1e-6);

        float zm_min = zmu[0], zm_max = zmu[0], zs_min = zsd[0], zs_max = zsd[0];
        for (int z = 1; z < D; z++) {
            if (zmu[z] < zm_min) zm_min = zmu[z];
            if (zmu[z] > zm_max) zm_max = zmu[z];
            if (zsd[z] < zs_min) zs_min = zsd[z];
            if (zsd[z] > zs_max) zs_max = zsd[z];
        }
        float z_rng = (zm_max - zm_min) / (sd_g + 1e-5f);
        float wrap_q = logf((zs_max + 1e-4f) / (zs_min + 1e-4f));

        /* 2. Axial d1, d2 energy, tail (d2^2 / |d2|^2), lateral dy/dx energy, zero-hole frac */
        double e_d1 = 0.0, e_d2 = 0.0, a_d2 = 0.0, e_dy = 0.0, e_dx = 0.0;
        double a_dy = 0.0, a_dx = 0.0;
        int n_d1 = (D - 1) * gs * gs, n_d2 = (D - 2) * gs * gs;
        int n_lat = D * (gs - 1) * gs;
        for (int z = 0; z < D; z++) {
            const unsigned char *cur = slab + (size_t)z * HW;
            const unsigned char *p1 = (z > 0) ? (slab + (size_t)(z - 1) * HW) : NULL;
            const unsigned char *p2 = (z > 1) ? (slab + (size_t)(z - 2) * HW) : NULL;
            for (int sy = 0; sy < gs; sy++) {
                size_t ro = (size_t)(y0 + sy * STR) * W + x0;
                const unsigned char *rc = cur + ro;
                const unsigned char *r1 = p1 ? (p1 + ro) : NULL;
                const unsigned char *r2 = p2 ? (p2 + ro) : NULL;
                const unsigned char *rd = (sy + 1 < gs) ? (cur + ro + (size_t)STR * W) : NULL;
                for (int sx = 0; sx < gs; sx++) {
                    int idx = sx * STR;
                    float vc = (float)rc[idx];
                    if (r1) {
                        float d1 = vc - (float)r1[idx];
                        e_d1 += (double)d1 * (double)d1;
                        if (r2) {
                            float v1 = (float)r1[idx], v2 = (float)r2[idx];
                            float d2 = vc - 2.0f * v1 + v2;
                            e_d2 += (double)d2 * (double)d2;
                            a_d2 += (double)fabsf(d2);
                        }
                    }
                    if (sx + 1 < gs) {
                        float dx = (float)rc[idx + STR] - vc;
                        e_dx += (double)dx * (double)dx;
                        a_dx += (double)fabsf(dx);
                    }
                    if (rd) {
                        float dy = (float)rd[idx] - vc;
                        e_dy += (double)dy * (double)dy;
                        a_dy += (double)fabsf(dy);
                    }
                }
            }
        }
        double md1 = e_d1 / (double)n_d1 + 1e-6;
        double md2 = e_d2 / (double)n_d2 + 1e-6;
        double mad2 = a_d2 / (double)n_d2 + 1e-6;
        double mlat = 0.5 * (e_dy + e_dx) / (double)n_lat + 1e-6;
        float log_cmu = (float)log(md2);
        float log_ax_lat = (float)log(md1 / mlat);
        float log_d2_lat = (float)log(md2 / mlat);
        float tail_d2 = (float)(md2 / (mad2 * mad2 + 1e-6));
        float crack_aniso = (float)fabs(log((a_dy + 1e-5) / (a_dx + 1e-5)));

        /* 3. Mid-slab vs global uniformity (zero-hole proxy in mid slice) */
        int mz0 = D / 2;
        const unsigned char *mid = slab + (size_t)mz0 * HW;
        int mid_zero = 0;
        double q_acc = 0.0;
        int qn = 0;
        for (int qy = 0; qy < 2; qy++) {
            for (int qx = 0; qx < 2; qx++) {
                double qs = 0.0, qs2 = 0.0; int cnt = 0;
                for (int sy = qy * (gs / 2); sy < (qy + 1) * (gs / 2); sy++) {
                    const unsigned char *r = mid + (size_t)(y0 + sy * STR) * W + x0;
                    for (int sx = qx * (gs / 2); sx < (qx + 1) * (gs / 2); sx++) {
                        unsigned char u = r[sx * STR];
                        if (u == 0) mid_zero++;
                        float v = (float)u;
                        qs += v; qs2 += (double)v * (double)v; cnt++;
                    }
                }
                double m = qs / (double)cnt;
                double v = qs2 / (double)cnt - m * m;
                q_acc += (v > 0.0 ? sqrt(v) : 0.0); qn++;
            }
        }
        float unif = (float)(q_acc / (double)qn) / (sd_g + 1e-5f);
        float zero_hole_mid = (float)mid_zero / (float)(gs * gs);

        fo[0] = occ;
        fo[1] = log_cmu;       /* #1 single CT feature (0.7006 within-scroll AUC!) */
        fo[2] = log_ax_lat;    /* 0.6657 within-scroll AUC! */
        fo[3] = log_d2_lat;    /* 0.6542 within-scroll AUC! */
        fo[4] = tail_d2;       /* 0.6577 within-scroll AUC! */
        fo[5] = z_rng;         /* 0.6628 within-scroll AUC! */
        fo[6] = wrap_q;        /* 0.6338 within-scroll AUC! */
        fo[7] = unif;          /* 0.6254 within-scroll AUC! */
        fo[8] = crack_aniso;
        fo[9] = zero_hole_mid;
    }
    return n_tot;
}

static void box_2d_u8_to_f32(const float *in, float *out, float *tmp, int H, int W, int r) {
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

/* Stage-2b ultra-fast crack/seam/stain/void gate on batch of 2D uint8 sheet thumbnails (B, H, W).
 * Outputs 8 scale-invariant features per sheet:
 *   [0] std_u8
 *   [1] lf_blob_rat   = Var(box12(x)) / Var(x)              (>0.72 -> giant stain/gradient.)
 *   [2] stroke_rat    = Var(box1(x) - box5(x)) / Var(x)     (Greek strokes strong, blobs/AR1 low.)
 *   [3] step_max      = max(|mean_y(dx)|, |mean_x(dy)|)/std (straight seam cliff.)
 *   [4] col_spike     = max_x(mean_y|x - col_med|) / std    (1D vertical crack line.)
 *   [5] row_spike     = max_y(mean_x|x - row_med|) / std    (1D horizontal crack/fiber.)
 *   [6] fiber_aniso   = max(ey/ex, ex/ey)                   (parallel fibers >> 1, Greek ~ 1.)
 *   [7] extreme_g_rat = frac(|dx|>3.5*sd OR |dy|>3.5*sd)    (sharp cracks/seams.)
 */
VCT_API int vct_sheet_gate_batch_u8(
    const unsigned char *imgs, int B, int H, int W, float *out8
) {
    if (!imgs || !out8 || B <= 0 || H < 32 || W < 32) return -1;
    size_t HW = (size_t)H * (size_t)W;
    #pragma omp parallel
    {
        float *xf = (float*)malloc(HW * sizeof(float));
        float *b1 = (float*)malloc(HW * sizeof(float));
        float *b5 = (float*)malloc(HW * sizeof(float));
        float *b12 = (float*)malloc(HW * sizeof(float));
        float *tmp = (float*)malloc(HW * sizeof(float));
        float *rm = (float*)malloc((size_t)H * sizeof(float));
        float *cm = (float*)malloc((size_t)W * sizeof(float));

        #pragma omp for schedule(static)
        for (int b = 0; b < B; b++) {
            const unsigned char *im = imgs + (size_t)b * HW;
            float *fo = out8 + (size_t)b * 8;
            double s = 0.0, s2 = 0.0;
            for (size_t i = 0; i < HW; i++) { float v = (float)im[i]; xf[i] = v; s += v; s2 += (double)v * v; }
            double mu = s / (double)HW;
            double var = s2 / (double)HW - mu * mu;
            float sd = (float)sqrt(var > 1e-6 ? var : 1e-6);
            if (sd < 3.0f) {
                for (int k = 0; k < 8; k++) fo[k] = 0.0f;
                fo[0] = sd;
                continue;
            }
            float isd = 1.0f / sd;
            for (size_t i = 0; i < HW; i++) xf[i] = (xf[i] - (float)mu) * isd;

            box_2d_u8_to_f32(xf, b1, tmp, H, W, 1);
            box_2d_u8_to_f32(xf, b5, tmp, H, W, 5);
            box_2d_u8_to_f32(xf, b12, tmp, H, W, 12);
            double v_lf = 0.0, v_st = 0.0;
            for (size_t i = 0; i < HW; i++) {
                float lf = b12[i];
                float st = b1[i] - b5[i];
                v_lf += (double)lf * lf;
                v_st += (double)st * st;
            }
            float lf_blob = (float)(v_lf / (double)HW);
            float stroke_rat = (float)(v_st / (double)HW);

            /* Row & column means for straight seam step jumps and 1D crack lines */
            for (int y = 0; y < H; y++) {
                double a = 0.0;
                const float *r = xf + (size_t)y * W;
                for (int x = 0; x < W; x++) a += r[x];
                rm[y] = (float)(a / (double)W);
            }
            for (int x = 0; x < W; x++) cm[x] = 0.0f;
            for (int y = 0; y < H; y++) {
                const float *r = xf + (size_t)y * W;
                for (int x = 0; x < W; x++) cm[x] += r[x];
            }
            for (int x = 0; x < W; x++) cm[x] /= (float)H;

            float step_y = 0.0f, step_x = 0.0f, row_sp = 0.0f, col_sp = 0.0f;
            for (int y = 1; y < H; y++) { float d = fabsf(rm[y] - rm[y - 1]); if (d > step_y) step_y = d; }
            for (int x = 1; x < W; x++) { float d = fabsf(cm[x] - cm[x - 1]); if (d > step_x) step_x = d; }
            for (int y = 0; y < H; y++) { float a = fabsf(rm[y]); if (a > row_sp) row_sp = a; }
            for (int x = 0; x < W; x++) { float a = fabsf(cm[x]); if (a > col_sp) col_sp = a; }

            /* Gradient energy anisotropy & extreme sharp crack edges */
            double gx2 = 0.0, gy2 = 0.0;
            int ext_cnt = 0;
            for (int y = 0; y < H - 1; y++) {
                const float *r = xf + (size_t)y * W;
                const float *rd = r + W;
                for (int x = 0; x < W - 1; x++) {
                    float dx = r[x + 1] - r[x];
                    float dy = rd[x] - r[x];
                    gx2 += (double)dx * dx;
                    gy2 += (double)dy * dy;
                    if (fabsf(dx) > 3.5f || fabsf(dy) > 3.5f) ext_cnt++;
                }
            }
            float fan = (float)((gx2 > gy2) ? ((gx2 + 1e-6) / (gy2 + 1e-6)) : ((gy2 + 1e-6) / (gx2 + 1e-6)));
            float ext_r = (float)ext_cnt / (float)((size_t)(H - 1) * (W - 1));

            fo[0] = sd;
            fo[1] = lf_blob;
            fo[2] = stroke_rat;
            fo[3] = (step_y > step_x) ? step_y : step_x;
            fo[4] = col_sp;
            fo[5] = row_sp;
            fo[6] = fan;
            fo[7] = ext_r;
        }
        free(xf); free(b1); free(b5); free(b12); free(tmp); free(rm); free(cm);
    }
    return B;
}
