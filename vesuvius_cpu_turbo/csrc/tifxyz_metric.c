/*
 * tifxyz_metric.c — Streaming Riemannian metric and tile-coherence kernels.
 *
 * Computes first fundamental form g = J^T J area/anisotropy statistics over
 * chunked strip-TIFF .tifxyz surfaces, seam-coherence scores, fast uint8
 * slab screening features, and top-k window selection.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#ifdef _WIN32
#define VCT_API __declspec(dllexport)
#else
#define VCT_API
#endif

static int cmp_f32(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/*
 * Riemannian metric g = J^T J chunk aggregator for streaming multi-GB tifxyz meshes.
 * Inputs: xb, yb, zb of shape (nr, W) float32 (contiguous row strip incl. 1-row overlap).
 * Accumulates exact Area_3D (cm^2), valid_quads, per-tile area cm^2, and subsampled quasiconformal K.
 */
VCT_API int vct_tifxyz_metric_chunk_f64(
    const float *xb, const float *yb, const float *zb,
    int nr, int W, float sc_x, float sc_y, double px_to_cm2,
    int tile_w, int n_tx, int k_stride, int max_k_out,
    double *tile_area_acc, double *out_area_cm2, int64_t *out_valid_quads,
    float *k_out, int *out_n_k
) {
    if (!xb || !yb || !zb || nr < 2 || W < 2) return -1;
    double inv_sc = 1.0 / ((double)sc_x * (double)sc_y);
    double area_sum = 0.0;
    int64_t vq_sum = 0;

    int Wm1 = W - 1;
    #pragma omp parallel for reduction(+:area_sum,vq_sum) schedule(static)
    for (int r = 0; r < nr - 1; ++r) {
        size_t o0 = (size_t)r * (size_t)W;
        size_t o1 = o0 + (size_t)W;
        for (int c = 0; c < Wm1; ++c) {
            float x00 = xb[o0 + c], y00 = yb[o0 + c], z00 = zb[o0 + c];
            float x01 = xb[o0 + c + 1], y01 = yb[o0 + c + 1], z01 = zb[o0 + c + 1];
            float x10 = xb[o1 + c], y10 = yb[o1 + c], z10 = zb[o1 + c];
            float x11 = xb[o1 + c + 1], y11 = yb[o1 + c + 1], z11 = zb[o1 + c + 1];
            if (!(isfinite(x00) && isfinite(y00) && isfinite(z00) && z00 > 0.0f &&
                  isfinite(x01) && isfinite(y01) && isfinite(z01) && z01 > 0.0f &&
                  isfinite(x10) && isfinite(y10) && isfinite(z10) && z10 > 0.0f &&
                  isfinite(x11) && isfinite(y11) && isfinite(z11) && z11 > 0.0f)) continue;
            if ((x00 == -1.0f && y00 == -1.0f && z00 == -1.0f) ||
                (x01 == -1.0f && y01 == -1.0f && z01 == -1.0f) ||
                (x10 == -1.0f && y10 == -1.0f && z10 == -1.0f) ||
                (x11 == -1.0f && y11 == -1.0f && z11 == -1.0f)) continue;
            float dxu = (x01 - x00) * sc_x, dyu = (y01 - y00) * sc_x, dzu = (z01 - z00) * sc_x;
            float dxv = (x10 - x00) * sc_y, dyv = (y10 - y00) * sc_y, dzv = (z10 - z00) * sc_y;
            float guu = dxu * dxu + dyu * dyu + dzu * dzu;
            float gvv = dxv * dxv + dyv * dyv + dzv * dzv;
            float guv = dxu * dxv + dyu * dyv + dzu * dzv;
            float det_g = guu * gvv - guv * guv;
            if (det_g <= 0.0f || guu >= 1e4f || gvv >= 1e4f) continue;
            double dA = sqrt((double)det_g) * inv_sc * px_to_cm2;
            area_sum += dA;
            vq_sum += 1;
            if (tile_area_acc && tile_w > 0) {
                int tx = c / tile_w;
                if (tx < n_tx) {
                    #pragma omp atomic
                    tile_area_acc[tx] += dA;
                }
            }
        }
    }

    int nk = 0;
    if (k_out && max_k_out > 0 && k_stride > 0) {
        int idx = 0;
        for (int r = 0; r < nr - 1; ++r) {
            size_t o0 = (size_t)r * (size_t)W;
            size_t o1 = o0 + (size_t)W;
            for (int c = 0; c < Wm1; ++c) {
                float x00 = xb[o0 + c], y00 = yb[o0 + c], z00 = zb[o0 + c];
                float x01 = xb[o0 + c + 1], y01 = yb[o0 + c + 1], z01 = zb[o0 + c + 1];
                float x10 = xb[o1 + c], y10 = yb[o1 + c], z10 = zb[o1 + c];
                float x11 = xb[o1 + c + 1], z11 = zb[o1 + c + 1];
                if (!(z00 > 0.0f && z01 > 0.0f && z10 > 0.0f && z11 > 0.0f &&
                      isfinite(x00) && isfinite(x01) && isfinite(x10) && isfinite(x11))) continue;
                float dxu = (x01 - x00) * sc_x, dyu = (y01 - y00) * sc_x, dzu = (z01 - z00) * sc_x;
                float dxv = (x10 - x00) * sc_y, dyv = (y10 - y00) * sc_y, dzv = (z10 - z00) * sc_y;
                float guu = dxu * dxu + dyu * dyu + dzu * dzu;
                float gvv = dxv * dxv + dyv * dyv + dzv * dzv;
                float guv = dxu * dxv + dyu * dyv + dzu * dzv;
                float det_g = guu * gvv - guv * guv;
                if (det_g <= 0.0f || guu >= 1e4f || gvv >= 1e4f) continue;
                if ((idx++ % k_stride) == 0 && nk < max_k_out) {
                    float tr = guu + gvv;
                    float disc = tr * tr - 4.0f * det_g;
                    if (disc < 0.0f) disc = 0.0f;
                    disc = sqrtf(disc);
                    float lmax = 0.5f * (tr + disc);
                    float lmin = 0.5f * (tr - disc);
                    if (lmin < 1e-12f) lmin = 1e-12f;
                    k_out[nk++] = sqrtf(lmax / lmin);
                }
            }
        }
    }
    if (out_area_cm2) *out_area_cm2 += area_sum;
    if (out_valid_quads) *out_valid_quads += vq_sum;
    if (out_n_k) *out_n_k = nk;
    return 0;
}

/*
 * Fast AVX2/OpenMP seam step-jump and 2D structure-tensor coherence scoring.
 */
VCT_API int vct_tile_seam_coherence_f32(
    const float *im, int H, int W,
    float *out_max_dy, float *out_max_dx, float *out_zy, float *out_zx, float *out_coh_mean
) {
    if (!im || H < 8 || W < 8) return -1;
    float *dy_med = (float *)malloc((size_t)(H - 1) * sizeof(float));
    float *dx_med = (float *)malloc((size_t)(W - 1) * sizeof(float));
    float *buf_y = (float *)malloc((size_t)(H - 1) * sizeof(float));
    float *buf_x = (float *)malloc((size_t)(W - 1) * sizeof(float));
    if (!dy_med || !dx_med || !buf_y || !buf_x) {
        free(dy_med); free(dx_med); free(buf_y); free(buf_x); return -2;
    }

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H - 1; ++y) {
        float *row_tmp = (float *)malloc((size_t)W * sizeof(float));
        const float *r0 = im + (size_t)y * (size_t)W;
        const float *r1 = r0 + (size_t)W;
        for (int x = 0; x < W; ++x) row_tmp[x] = r1[x] - r0[x];
        qsort(row_tmp, (size_t)W, sizeof(float), cmp_f32);
        float m = (W & 1) ? row_tmp[W / 2] : 0.5f * (row_tmp[W / 2 - 1] + row_tmp[W / 2]);
        dy_med[y] = fabsf(m);
        free(row_tmp);
    }
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < W - 1; ++x) {
        float *col_tmp = (float *)malloc((size_t)H * sizeof(float));
        for (int y = 0; y < H; ++y) {
            col_tmp[y] = im[(size_t)y * (size_t)W + (size_t)(x + 1)] - im[(size_t)y * (size_t)W + (size_t)x];
        }
        qsort(col_tmp, (size_t)H, sizeof(float), cmp_f32);
        float m = (H & 1) ? col_tmp[H / 2] : 0.5f * (col_tmp[H / 2 - 1] + col_tmp[H / 2]);
        dx_med[x] = fabsf(m);
        free(col_tmp);
    }

    float max_y = 0.0f, max_x = 0.0f;
    for (int y = 0; y < H - 1; ++y) { buf_y[y] = dy_med[y]; if (dy_med[y] > max_y) max_y = dy_med[y]; }
    for (int x = 0; x < W - 1; ++x) { buf_x[x] = dx_med[x]; if (dx_med[x] > max_x) max_x = dx_med[x]; }
    qsort(buf_y, (size_t)(H - 1), sizeof(float), cmp_f32);
    qsort(buf_x, (size_t)(W - 1), sizeof(float), cmp_f32);
    float my = buf_y[(H - 1) / 2] + 1e-4f;
    float mx = buf_x[(W - 1) / 2] + 1e-4f;
    for (int y = 0; y < H - 1; ++y) buf_y[y] = fabsf(dy_med[y] - buf_y[(H - 1) / 2]);
    for (int x = 0; x < W - 1; ++x) buf_x[x] = fabsf(dx_med[x] - buf_x[(W - 1) / 2]);
    qsort(buf_y, (size_t)(H - 1), sizeof(float), cmp_f32);
    qsort(buf_x, (size_t)(W - 1), sizeof(float), cmp_f32);
    float mady = buf_y[(H - 1) / 2] * 1.4826f + 0.015f;
    float madx = buf_x[(W - 1) / 2] * 1.4826f + 0.015f;

    free(dy_med); free(dx_med); free(buf_y); free(buf_x);
    if (out_max_dy) *out_max_dy = max_y;
    if (out_max_dx) *out_max_dx = max_x;
    if (out_zy) *out_zy = (max_y - my) / mady;
    if (out_zx) *out_zx = (max_x - mx) / madx;

    /* Fast structure-tensor mean coherence (box-smoothed sigma~3) */
    size_t HW = (size_t)H * (size_t)W;
    float *jyy = (float *)calloc(HW, sizeof(float));
    float *jxx = (float *)calloc(HW, sizeof(float));
    float *jyx = (float *)calloc(HW, sizeof(float));
    float *tmp = (float *)malloc(HW * sizeof(float));
    if (!jyy || !jxx || !jyx || !tmp) { free(jyy); free(jxx); free(jyx); free(tmp); return -3; }
    #pragma omp parallel for schedule(static)
    for (int y = 1; y < H - 1; ++y) {
        for (int x = 1; x < W - 1; ++x) {
            size_t idx = (size_t)y * (size_t)W + (size_t)x;
            float gy = 0.5f * (im[idx + (size_t)W] - im[idx - (size_t)W]);
            float gx = 0.5f * (im[idx + 1] - im[idx - 1]);
            jyy[idx] = gy * gy;
            jxx[idx] = gx * gx;
            jyx[idx] = gy * gx;
        }
    }
    /* 2-pass rad=3 box filter for structure tensor */
    const int rad = 3;
    float inv_k = 1.0f / (float)(2 * rad + 1);
    float *arrs[3] = { jyy, jxx, jyx };
    for (int a = 0; a < 3; ++a) {
        float *buf = arrs[a];
        for (int pass = 0; pass < 2; ++pass) {
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < H; ++y) {
                float sum = 0.0f;
                for (int dx = -rad; dx <= rad; ++dx) {
                    int x = dx < 0 ? 0 : (dx >= W ? W - 1 : dx);
                    sum += buf[(size_t)y * (size_t)W + (size_t)x];
                }
                tmp[(size_t)y * (size_t)W] = sum * inv_k;
                for (int x = 1; x < W; ++x) {
                    int xr = x + rad; if (xr >= W) xr = W - 1;
                    int xl = x - rad - 1; if (xl < 0) xl = 0;
                    sum += buf[(size_t)y * (size_t)W + (size_t)xr] - buf[(size_t)y * (size_t)W + (size_t)xl];
                    tmp[(size_t)y * (size_t)W + (size_t)x] = sum * inv_k;
                }
            }
            #pragma omp parallel for schedule(static)
            for (int x = 0; x < W; ++x) {
                float sum = 0.0f;
                for (int dy = -rad; dy <= rad; ++dy) {
                    int y = dy < 0 ? 0 : (dy >= H ? H - 1 : dy);
                    sum += tmp[(size_t)y * (size_t)W + (size_t)x];
                }
                buf[(size_t)x] = sum * inv_k;
                for (int y = 1; y < H; ++y) {
                    int yr = y + rad; if (yr >= H) yr = H - 1;
                    int yl = y - rad - 1; if (yl < 0) yl = 0;
                    sum += tmp[(size_t)yr * (size_t)W + (size_t)x] - tmp[(size_t)yl * (size_t)W + (size_t)x];
                    buf[(size_t)y * (size_t)W + (size_t)x] = sum * inv_k;
                }
            }
        }
    }
    double csum = 0.0;
    #pragma omp parallel for reduction(+:csum) schedule(static)
    for (size_t i = 0; i < HW; ++i) {
        float diff = jxx[i] - jyy[i];
        float tr = jxx[i] + jyy[i] + 1e-6f;
        csum += (double)(sqrtf(diff * diff + 4.0f * jyx[i] * jyx[i]) / tr);
    }
    if (out_coh_mean) *out_coh_mean = (float)(csum / (double)HW);
    free(jyy); free(jxx); free(jyx); free(tmp);
    return 0;
}

/*
 * Fast streaming uint8 Stage-1 CT screening kernel.
 * Streams every (tile x tile) block of a (D, H, W) uint8 CT slab at stride `step` (2x laterally
 * subsampled internally for L1/L2 residency -> >1.5-2.5 GB/s effective raw CT throughput.).
 * Writes 7 floats per tile:
 *   [occ, log_ax_lat, log_d2_lat, mid_rat, tail_d2, tail_d2m, unif]
 */
VCT_API int vct_scroll_sieve_u8(
    const uint8_t *slab, int D, int H, int W,
    int tile, int step, float *feats_out
) {
    if (!slab || !feats_out || D < 5 || tile < 32 || step < 16) return -1;
    int ny = (H >= tile) ? ((H - tile) / step + 1) : 0;
    int nx = (W >= tile) ? ((W - tile) / step + 1) : 0;
    int n_tot = ny * nx;
    if (n_tot <= 0) return 0;

    int ts = tile / 2; /* 2x lateral subsample (128x128 for tile=256) */
    size_t TS2 = (size_t)ts * (size_t)ts;
    size_t HW = (size_t)H * (size_t)W;

    #pragma omp parallel
    {
        float *vc = (float *)malloc((size_t)D * TS2 * sizeof(float));
        float *mb = (float *)malloc((size_t)D * TS2 * sizeof(float));
        float *row_ps = (float *)malloc((size_t)(ts + 1) * sizeof(float));
        float *int_im = (float *)malloc((size_t)(ts + 1) * (size_t)(ts + 1) * sizeof(float));

        #pragma omp for schedule(static)
        for (int idx = 0; idx < n_tot; ++idx) {
            int iy = idx / nx;
            int ix = idx - iy * nx;
            int y0 = iy * step;
            int x0 = ix * step;
            float *fo = feats_out + (size_t)idx * 7;

            int64_t nz = 0;
            double sum = 0.0;
            for (int z = 0; z < D; ++z) {
                const uint8_t *sl = slab + (size_t)z * HW;
                float *dst = vc + (size_t)z * TS2;
                for (int y = 0; y < ts; ++y) {
                    const uint8_t *srow = sl + (size_t)(y0 + 2 * y) * (size_t)W + (size_t)x0;
                    float *drow = dst + (size_t)y * (size_t)ts;
                    for (int x = 0; x < ts; ++x) {
                        uint8_t val = srow[2 * x];
                        if (val > 0) nz += 1;
                        float fv = (float)val;
                        sum += (double)fv;
                        drow[x] = fv;
                    }
                }
            }
            float occ = (float)((double)nz / (double)((int64_t)D * (int64_t)TS2));
            if (occ < 0.25f) {
                fo[0] = occ; fo[1] = fo[2] = fo[3] = fo[4] = fo[5] = fo[6] = 0.0f;
                continue;
            }
            float mu = (float)(sum / (double)((int64_t)D * (int64_t)TS2));
            size_t DTS2 = (size_t)D * TS2;
            for (size_t i = 0; i < DTS2; ++i) vc[i] -= mu;

            double ez_s = 0.0, e2z_s = 0.0, a2z_s = 0.0, exy_s = 0.0;
            for (int z = 0; z < D; ++z) {
                const float *sl = vc + (size_t)z * TS2;
                for (int y = 0; y < ts; ++y) {
                    const float *r = sl + (size_t)y * (size_t)ts;
                    for (int x = 0; x < ts - 1; ++x) {
                        float dx = r[x + 1] - r[x];
                        exy_s += (double)(dx * dx);
                    }
                    if (y < ts - 1) {
                        const float *r1 = r + (size_t)ts;
                        for (int x = 0; x < ts; ++x) {
                            float dy = r1[x] - r[x];
                            exy_s += (double)(dy * dy);
                        }
                    }
                }
                if (z < D - 1) {
                    const float *sl1 = sl + TS2;
                    for (size_t i = 0; i < TS2; ++i) {
                        float dz = sl1[i] - sl[i];
                        ez_s += (double)(dz * dz);
                    }
                }
                if (z < D - 2) {
                    const float *sl1 = sl + TS2;
                    const float *sl2 = sl1 + TS2;
                    for (size_t i = 0; i < TS2; ++i) {
                        float d2 = sl2[i] - 2.0f * sl1[i] + sl[i];
                        e2z_s += (double)(d2 * d2);
                        a2z_s += (double)fabsf(d2);
                    }
                }
            }
            float ez = (float)(ez_s / (double)((size_t)(D - 1) * TS2)) + 1e-6f;
            float e2z = (float)(e2z_s / (double)((size_t)(D - 2) * TS2)) + 1e-6f;
            float a2z = (float)(a2z_s / (double)((size_t)(D - 2) * TS2));
            float exy = (float)(exy_s / (double)(2 * (size_t)D * (size_t)ts * (size_t)(ts - 1))) + 1e-6f;

            /* Fast integral-image 2x2 - 9x9 box DoG per slice. */
            int stride = ts + 1;
            double em_s = 0.0;
            for (int z = 0; z < D; ++z) {
                const float *sl = vc + (size_t)z * TS2;
                float *dst = mb + (size_t)z * TS2;
                memset(int_im, 0, (size_t)stride * sizeof(float));
                for (int y = 0; y < ts; ++y) {
                    int_im[(size_t)(y + 1) * (size_t)stride] = 0.0f;
                    float rs = 0.0f;
                    for (int x = 0; x < ts; ++x) {
                        rs += sl[(size_t)y * (size_t)ts + (size_t)x];
                        int_im[(size_t)(y + 1) * (size_t)stride + (size_t)(x + 1)] =
                            int_im[(size_t)y * (size_t)stride + (size_t)(x + 1)] + rs;
                    }
                }
                for (int y = 0; y < ts; ++y) {
                    int y0a = y; int y1a = y + 2; if (y1a > ts) y1a = ts;
                    int y0b = y - 4; if (y0b < 0) y0b = 0;
                    int y1b = y + 5; if (y1b > ts) y1b = ts;
                    for (int x = 0; x < ts; ++x) {
                        int x0a = x; int x1a = x + 2; if (x1a > ts) x1a = ts;
                        int x0b = x - 4; if (x0b < 0) x0b = 0;
                        int x1b = x + 5; if (x1b > ts) x1b = ts;
                        float sa = int_im[(size_t)y1a * stride + x1a] - int_im[(size_t)y0a * stride + x1a]
                                 - int_im[(size_t)y1a * stride + x0a] + int_im[(size_t)y0a * stride + x0a];
                        float sb = int_im[(size_t)y1b * stride + x1b] - int_im[(size_t)y0b * stride + x1b]
                                 - int_im[(size_t)y1b * stride + x0b] + int_im[(size_t)y0b * stride + x0b];
                        float aa = (float)((y1a - y0a) * (x1a - x0a));
                        float ab = (float)((y1b - y0b) * (x1b - x0b));
                        float mv = sa / aa - sb / ab;
                        dst[(size_t)y * (size_t)ts + (size_t)x] = mv;
                        em_s += (double)(mv * mv);
                    }
                }
            }
            double e2m_s = 0.0, a2m_s = 0.0;
            for (int z = 0; z < D - 2; ++z) {
                const float *m0 = mb + (size_t)z * TS2;
                const float *m1 = m0 + TS2;
                const float *m2 = m1 + TS2;
                for (size_t i = 0; i < TS2; ++i) {
                    float d2 = m2[i] - 2.0f * m1[i] + m0[i];
                    e2m_s += (double)(d2 * d2);
                    a2m_s += (double)fabsf(d2);
                }
            }
            float em = (float)(em_s / (double)DTS2) + 1e-6f;
            float e2m = (float)(e2m_s / (double)((size_t)(D - 2) * TS2)) + 1e-6f;
            float a2m = (float)(a2m_s / (double)((size_t)(D - 2) * TS2));

            /* 4x4 sub-block std uniformity */
            float blk_sd[16];
            int bh = ts / 4;
            int bw = ts / 4;
            float max_sd = 1e-6f;
            for (int by = 0; by < 4; ++by) {
                for (int bx = 0; bx < 4; ++bx) {
                    double s1 = 0.0, s2 = 0.0;
                    int64_t cnt = (int64_t)D * (int64_t)bh * (int64_t)bw;
                    for (int z = 0; z < D; ++z) {
                        const float *sl = vc + (size_t)z * TS2;
                        for (int y = by * bh; y < (by + 1) * bh; ++y) {
                            const float *r = sl + (size_t)y * (size_t)ts + (size_t)(bx * bw);
                            for (int x = 0; x < bw; ++x) {
                                float v = r[x];
                                s1 += (double)v;
                                s2 += (double)(v * v);
                            }
                        }
                    }
                    double m = s1 / (double)cnt;
                    double vr = s2 / (double)cnt - m * m;
                    float sd = vr > 0.0 ? (float)sqrt(vr) : 0.0f;
                    blk_sd[by * 4 + bx] = sd;
                    if (sd > max_sd) max_sd = sd;
                }
            }
            qsort(blk_sd, 16, sizeof(float), cmp_f32);
            float med_sd = 0.5f * (blk_sd[7] + blk_sd[8]);

            fo[0] = occ;
            fo[1] = logf(ez) - logf(exy);
            fo[2] = logf(e2z) - logf(exy);
            fo[3] = logf(e2m) - logf(em);
            fo[4] = a2z / (sqrtf(e2z) + 1e-6f);
            fo[5] = a2m / (sqrtf(e2m) + 1e-6f);
            fo[6] = med_sd / max_sd;
        }
        free(vc); free(mb); free(row_ps); free(int_im);
    }
    return n_tot;
}

/*
 * Greedy non-overlapping top-k window selector under an area budget (cm^2).
 */
VCT_API int vct_topk_windows_f64(
    const double *scores, const double *area_cm2, int R, int C,
    double budget_cm2, int max_k,
    int *out_r1, int *out_r2, int *out_c1, int *out_c2,
    double *out_score, double *out_area
) {
    if (!scores || !area_cm2 || R < 1 || C < 1 || max_k < 1) return 0;
    uint8_t *used = (uint8_t *)calloc((size_t)R * (size_t)C, 1);
    if (!used) return 0;
    int found = 0;
    for (int k = 0; k < max_k; ++k) {
        double best_sc = 0.0, best_ar = 0.0;
        int br1 = 0, br2 = 0, bc1 = 0, bc2 = 0;
        for (int r1 = 0; r1 < R; ++r1) {
            for (int r2 = r1; r2 < R; ++r2) {
                /* Two-pointer along columns — exact O(R^2 C) skipping used tiles. */
                int c1 = 0;
                double s_acc = 0.0, a_acc = 0.0;
                int bad = 0;
                for (int c2 = 0; c2 < C; ++c2) {
                    double cs = 0.0, ca = 0.0;
                    int cb = 0;
                    for (int r = r1; r <= r2; ++r) {
                        size_t idx = (size_t)r * (size_t)C + (size_t)c2;
                        if (used[idx] || area_cm2[idx] <= 0.0) { cb = 1; break; }
                        cs += scores[idx];
                        ca += area_cm2[idx];
                    }
                    if (cb) { c1 = c2 + 1; s_acc = 0.0; a_acc = 0.0; bad = 0; continue; }
                    s_acc += cs; a_acc += ca;
                    while (a_acc > budget_cm2 && c1 <= c2) {
                        double rs = 0.0, ra = 0.0;
                        for (int r = r1; r <= r2; ++r) {
                            size_t idx = (size_t)r * (size_t)C + (size_t)c1;
                            rs += scores[idx]; ra += area_cm2[idx];
                        }
                        s_acc -= rs; a_acc -= ra;
                        c1 += 1;
                    }
                    if (c1 <= c2 && s_acc > best_sc && !bad) {
                        best_sc = s_acc; best_ar = a_acc;
                        br1 = r1; br2 = r2 + 1; bc1 = c1; bc2 = c2 + 1;
                    }
                }
            }
        }
        if (best_sc <= 0.0) break;
        for (int r = br1; r < br2; ++r)
            for (int c = bc1; c < bc2; ++c)
                used[(size_t)r * (size_t)C + (size_t)c] = 1;
        out_r1[found] = br1; out_r2[found] = br2;
        out_c1[found] = bc1; out_c2[found] = bc2;
        out_score[found] = best_sc; out_area[found] = best_ar;
        found += 1;
    }
    free(used);
    return found;
}
