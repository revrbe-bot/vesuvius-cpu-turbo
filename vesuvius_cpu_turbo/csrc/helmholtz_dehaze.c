/*
 * helmholtz_dehaze.c — Huber-damped anisotropic Helmholtz de-hazing with
 * planarity-gated sheet-tangent diffusion and blind axial curvature gating.
 *
 * Physical coordinate convention:
 *   - For isotropic 3D volumes (z, y, x sharing voxel spacing and PSF), set
 *     alpha_z == alpha_xy (anisotropic axial weighting is not physically
 *     justified when sheets are not aligned with the z-axis).
 *   - Setting alpha_z > alpha_xy applies specifically to normal-aligned slabs
 *     (e.g., sampled along a .tifxyz surface where z is the sheet normal).
 *
 * Log-domain mode (kappa_exp > 0):
 *   - Optional log-domain outlier compression: exp(-kappa * u) -> operator -> log,
 *     used strictly to damp high-attenuation mineral spikes.
 *
 * Portable C99 + OpenMP; uses vct_fft.h for the isotropic Wiener comparison
 * baseline (zero mandatory Intel/oneMKL/FFTW dependency).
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
#define VCT_API __attribute__((visibility("default")))
#endif

static int cmp_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static void gauss3d_sep(const float *src, float *dst, float *tmp, int D, int H, int W, float sigma) {
    const size_t N = (size_t)D * (size_t)H * (size_t)W;
    if (sigma <= 0.1f) {
        memcpy(dst, src, N * sizeof(float));
        return;
    }
    int r = (int)ceilf(2.6f * sigma);
    if (r < 1) r = 1;
    if (r > 9) r = 9;
    float ker[19], sum = 0.0f, inv2s = 0.5f / (sigma * sigma);
    for (int i = -r; i <= r; ++i) {
        float w = expf(-(float)(i * i) * inv2s);
        ker[i + r] = w;
        sum += w;
    }
    float invs = 1.0f / sum;
    for (int i = 0; i <= 2 * r; ++i) ker[i] *= invs;
    const int64_t HW = (int64_t)H * W;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            const float *sr = src + (int64_t)z * HW + (int64_t)y * W;
            float *tr = tmp + (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) {
                float acc = 0.0f;
                for (int k = -r; k <= r; ++k) {
                    int xx = x + k;
                    if (xx < 0) xx = 0;
                    else if (xx >= W) xx = W - 1;
                    acc += ker[k + r] * sr[xx];
                }
                tr[x] = acc;
            }
        }
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            float *dr = dst + (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) dr[x] = 0.0f;
            for (int k = -r; k <= r; ++k) {
                int yy = y + k;
                if (yy < 0) yy = 0;
                else if (yy >= H) yy = H - 1;
                float wk = ker[k + r];
                const float *sr = tmp + (int64_t)z * HW + (int64_t)yy * W;
                for (int x = 0; x < W; ++x) dr[x] += wk * sr[x];
            }
        }
    }
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            float *tr = tmp + (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) tr[x] = 0.0f;
            for (int k = -r; k <= r; ++k) {
                int zz = z + k;
                if (zz < 0) zz = 0;
                else if (zz >= D) zz = D - 1;
                float wk = ker[k + r];
                const float *sr = dst + (int64_t)zz * HW + (int64_t)y * W;
                for (int x = 0; x < W; ++x) tr[x] += wk * sr[x];
            }
        }
    }
    memcpy(dst, tmp, N * sizeof(float));
}

/* 3x3 symmetric Jacobi eigensolver returning dominant unit normal (nz, ny, nx)
 * and Westin planarity index c_p = (lambda_3 - lambda_2) / lambda_3 in [0, 1]. */
static inline void sym_eig3_normal_cp(
    const double A_in[6], float *nz, float *ny, float *nx, float *cp_out
) {
    double A[3][3] = {
        {A_in[0], A_in[1], A_in[2]},
        {A_in[1], A_in[3], A_in[4]},
        {A_in[2], A_in[4], A_in[5]}
    };
    double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int it = 0; it < 12; ++it) {
        int p = 0, q = 1;
        double mx = fabs(A[0][1]);
        if (fabs(A[0][2]) > mx) { mx = fabs(A[0][2]); p = 0; q = 2; }
        if (fabs(A[1][2]) > mx) { mx = fabs(A[1][2]); p = 1; q = 2; }
        if (mx < 1e-12) break;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r == p || r == q) continue;
            double arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
        }
        for (int r = 0; r < 3; ++r) {
            double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }
    double e0 = A[0][0], e1 = A[1][1], e2 = A[2][2];
    int i0 = 0, i1 = 1, i2 = 2;
    if (e0 > e1) { double te = e0; e0 = e1; e1 = te; int ti = i0; i0 = i1; i1 = ti; }
    if (e1 > e2) { double te = e1; e1 = e2; e2 = te; int ti = i1; i1 = i2; i2 = ti; }
    if (e0 > e1) { double te = e0; e0 = e1; e1 = te; int ti = i0; i0 = i1; i1 = ti; }
    *nz = (float)V[0][i2];
    *ny = (float)V[1][i2];
    *nx = (float)V[2][i2];
    double lam3 = (e2 > 0.0) ? e2 : 0.0;
    double lam2 = (e1 > 0.0) ? e1 : 0.0;
    float cp = (lam3 > 1e-12) ? (float)((lam3 - lam2) / lam3) : 0.0f;
    if (cp < 0.0f) cp = 0.0f;
    else if (cp > 1.0f) cp = 1.0f;
    *cp_out = cp;
}

static void compute_stats(
    const float *u, int D, int H, int W,
    float *mean_o, float *std_o, float *mad_o, float *p01_o
) {
    const int64_t N = (int64_t)D * H * W;
    double sm = 0.0, sm2 = 0.0;
    #pragma omp parallel for reduction(+:sm,sm2) schedule(static)
    for (int64_t i = 0; i < N; ++i) {
        double v = (double)u[i];
        sm += v;
        sm2 += v * v;
    }
    double m = sm / (double)N;
    double vr = sm2 / (double)N - m * m;
    float sd = sqrtf((float)(vr > 1e-12 ? vr : 1e-12));
    int step = (int)(N / 24000);
    if (step < 1) step = 1;
    int cap = (int)(N / step) + 16;
    float *smp = (float *)malloc((size_t)cap * sizeof(float));
    int ns = 0;
    if (smp) {
        for (int64_t i = 0; i < N && ns < cap; i += step) smp[ns++] = u[i];
        qsort(smp, (size_t)ns, sizeof(float), cmp_float);
        float med = smp[ns / 2];
        float p01 = smp[(int)(0.01f * (float)(ns - 1))];
        for (int i = 0; i < ns; ++i) smp[i] = fabsf(smp[i] - med);
        qsort(smp, (size_t)ns, sizeof(float), cmp_float);
        float mad = smp[ns / 2] * 1.4826f;
        free(smp);
        *mad_o = mad;
        *p01_o = p01;
    } else {
        *mad_o = sd;
        *p01_o = (float)m - 2.3f * sd;
    }
    *mean_o = (float)m;
    *std_o = sd;
}

/* Normalized axial second-derivative smoothness estimator:
 * white Gaussian noise -> ~1.00; sharp scans / L3 volumes -> >0.28;
 * Paganin-blurred normal-aligned slabs -> ~0.04..0.22. */
static float estimate_sigma_z(const float *u, int D, int H, int W, float mad) {
    if (mad < 1e-4f || D < 3) return 1.0f;
    const int64_t HW = (int64_t)H * W;
    const int64_t n2 = (int64_t)(D - 2) * HW;
    int step = (int)(n2 / 24000);
    if (step < 1) step = 1;
    int cap = (int)(n2 / step) + 16;
    float *smp = (float *)malloc((size_t)cap * sizeof(float));
    if (!smp) return 1.0f;
    int ns = 0;
    float invm = 1.0f / mad;
    for (int64_t i = 0; i < n2 && ns < cap; i += step) {
        smp[ns++] = fabsf((u[i] - 2.0f * u[i + HW] + u[i + 2 * HW]) * invm);
    }
    qsort(smp, (size_t)ns, sizeof(float), cmp_float);
    float sz = smp[ns / 2] * 1.4826f / sqrtf(6.0f);
    free(smp);
    return sz;
}

static void div_a_grad_3d(
    const float *u, const float *az, const float *axy,
    int D, int H, int W, float *out
) {
    const int64_t HW = (int64_t)H * W;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            int64_t row = (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) {
                int64_t i = row + x;
                float uc = u[i], acc = 0.0f;
                float azc = az ? az[i] : 1.0f;
                float axyc = axy ? axy[i] : 1.0f;
                if (z + 1 < D) { float a = az ? 0.5f * (azc + az[i + HW]) : 1.0f; acc += a * (u[i + HW] - uc); }
                if (z > 0)     { float a = az ? 0.5f * (azc + az[i - HW]) : 1.0f; acc += a * (u[i - HW] - uc); }
                if (y + 1 < H) { float a = axy ? 0.5f * (axyc + axy[i + W]) : 1.0f; acc += a * (u[i + W] - uc); }
                if (y > 0)     { float a = axy ? 0.5f * (axyc + axy[i - W]) : 1.0f; acc += a * (u[i - W] - uc); }
                if (x + 1 < W) { float a = axy ? 0.5f * (axyc + axy[i + 1]) : 1.0f; acc += a * (u[i + 1] - uc); }
                if (x > 0)     { float a = axy ? 0.5f * (axyc + axy[i - 1]) : 1.0f; acc += a * (u[i - 1] - uc); }
                out[i] = acc;
            }
        }
    }
}

/* Exact negative-gradient explicit Euler step of
 * E(x) = 0.5 * sum_i w_i * || P_i^{1/2} (D_+ x)_i ||^2,
 * conserving global mean exactly (zero DC drift). */
static void sheet_tangent_diffuse(
    float *x, float *fz, float *fy, float *fx,
    const float *nz, const float *ny, const float *nx, const float *cp,
    int use_cp, int D, int H, int W, int n_iters, float step
) {
    if (n_iters <= 0 || step <= 0.0f) return;
    const int64_t HW = (int64_t)H * W;
    for (int it = 0; it < n_iters; ++it) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int z = 0; z < D; ++z) {
            for (int y = 0; y < H; ++y) {
                int64_t row = (int64_t)z * HW + (int64_t)y * W;
                for (int x0 = 0; x0 < W; ++x0) {
                    int64_t i = row + x0;
                    float xc = x[i];
                    float gz = (z + 1 < D) ? (x[i + HW] - xc) : 0.0f;
                    float gy = (y + 1 < H) ? (x[i + W] - xc) : 0.0f;
                    float gx = (x0 + 1 < W) ? (x[i + 1] - xc) : 0.0f;
                    float gn = gz * nz[i] + gy * ny[i] + gx * nx[i];
                    float w = use_cp ? (cp[i] * cp[i]) : 1.0f;
                    fz[i] = w * (gz - 0.96f * gn * nz[i]);
                    fy[i] = w * (gy - 0.96f * gn * ny[i]);
                    fx[i] = w * (gx - 0.96f * gn * nx[i]);
                }
            }
        }
        #pragma omp parallel for collapse(2) schedule(static)
        for (int z = 0; z < D; ++z) {
            for (int y = 0; y < H; ++y) {
                int64_t row = (int64_t)z * HW + (int64_t)y * W;
                for (int x0 = 0; x0 < W; ++x0) {
                    int64_t i = row + x0;
                    float dv = 0.0f;
                    if (z + 1 < D) dv += fz[i];
                    if (z > 0)     dv -= fz[i - HW];
                    if (y + 1 < H) dv += fy[i];
                    if (y > 0)     dv -= fy[i - W];
                    if (x0 + 1 < W) dv += fx[i];
                    if (x0 > 0)     dv -= fx[i - 1];
                    x[i] += step * dv;
                }
            }
        }
    }
}

static int compute_structure_normals(
    const float *un, int D, int H, int W, float sig_grad, float sig_win,
    float *nz, float *ny, float *nx, float *cp, float *cp_mean_out
) {
    const int64_t N = (int64_t)D * H * W;
    const int64_t HW = (int64_t)H * W;
    float *vs = (float *)malloc((size_t)N * sizeof(float));
    float *tmp = (float *)malloc((size_t)N * sizeof(float));
    float *jzz = (float *)malloc((size_t)N * sizeof(float));
    float *jzy = (float *)malloc((size_t)N * sizeof(float));
    float *jzx = (float *)malloc((size_t)N * sizeof(float));
    float *jyy = (float *)malloc((size_t)N * sizeof(float));
    float *jyx = (float *)malloc((size_t)N * sizeof(float));
    float *jxx = (float *)malloc((size_t)N * sizeof(float));
    if (!vs || !tmp || !jzz || !jzy || !jzx || !jyy || !jyx || !jxx) {
        free(vs); free(tmp); free(jzz); free(jzy); free(jzx);
        free(jyy); free(jyx); free(jxx);
        return -2;
    }

    gauss3d_sep(un, vs, tmp, D, H, W, sig_grad);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            int zm = z > 0 ? z - 1 : 0, zp = z + 1 < D ? z + 1 : D - 1;
            int ym = y > 0 ? y - 1 : 0, yp = y + 1 < H ? y + 1 : H - 1;
            for (int x = 0; x < W; ++x) {
                int xm = x > 0 ? x - 1 : 0, xp = x + 1 < W ? x + 1 : W - 1;
                int64_t i = (int64_t)z * HW + (int64_t)y * W + x;
                float gz = 0.5f * (vs[(int64_t)zp * HW + (int64_t)y * W + x] - vs[(int64_t)zm * HW + (int64_t)y * W + x]);
                float gy = 0.5f * (vs[(int64_t)z * HW + (int64_t)yp * W + x] - vs[(int64_t)z * HW + (int64_t)ym * W + x]);
                float gx = 0.5f * (vs[(int64_t)z * HW + (int64_t)y * W + xp] - vs[(int64_t)z * HW + (int64_t)y * W + xm]);
                jzz[i] = gz * gz;
                jzy[i] = gz * gy;
                jzx[i] = gz * gx;
                jyy[i] = gy * gy;
                jyx[i] = gy * gx;
                jxx[i] = gx * gx;
            }
        }
    }
    gauss3d_sep(jzz, vs, tmp, D, H, W, sig_win); memcpy(jzz, vs, (size_t)N * sizeof(float));
    gauss3d_sep(jzy, vs, tmp, D, H, W, sig_win); memcpy(jzy, vs, (size_t)N * sizeof(float));
    gauss3d_sep(jzx, vs, tmp, D, H, W, sig_win); memcpy(jzx, vs, (size_t)N * sizeof(float));
    gauss3d_sep(jyy, vs, tmp, D, H, W, sig_win); memcpy(jyy, vs, (size_t)N * sizeof(float));
    gauss3d_sep(jyx, vs, tmp, D, H, W, sig_win); memcpy(jyx, vs, (size_t)N * sizeof(float));
    gauss3d_sep(jxx, vs, tmp, D, H, W, sig_win); memcpy(jxx, vs, (size_t)N * sizeof(float));

    double cp_sum = 0.0;
    #pragma omp parallel for reduction(+:cp_sum) schedule(static)
    for (int64_t i = 0; i < N; ++i) {
        double J[6] = {jzz[i], jzy[i], jzx[i], jyy[i], jyx[i], jxx[i]};
        float cp_i = 0.0f;
        sym_eig3_normal_cp(J, &nz[i], &ny[i], &nx[i], &cp_i);
        cp[i] = cp_i;
        cp_sum += (double)cp_i;
    }
    if (cp_mean_out) *cp_mean_out = (float)(cp_sum / (double)N);

    free(vs); free(tmp); free(jzz); free(jzy); free(jzx);
    free(jyy); free(jyx); free(jxx);
    return 0;
}

/* Unified Helmholtz de-hazing kernel:
 *   - gamma_damp == 0.0 : linear un-damped (I - az*d_zz - axy*Lap_xy) u
 *   - gamma_damp >  0.0 : Huber-damped update u + d / (1 + (gamma/s_d)*|d|)
 *   - kappa_exp  >  0.0 : optional log-domain outlier compression
 *   - hetero_mode != 0  : spatially modulated operator weight map
 *   - tan_iters  >  0   : pre (and optional tan_post_iters post) sheet-tangent diffusion
 *   - planarity_gate!=0 : weights tangent diffusion by c_p^2, c_p = (lam3-lam2)/lam3
 *   - blind_scale != 0  : axial second-derivative gate (exact identity when sig_z >= 0.265 or flat)
 *   - match_std == 0    : exact DC preservation (mean_out == mean_in), native scale
 *   - match_std != 0    : affine match to input (mean_in, std_in)
 *   - meta_out[5]       : [sigma_z, applied_scale, mean_in, mean_out, mean_planarity]
 */
VCT_API int vct_helmholtz_dehaze_f32(
    const float *vol, int D, int H, int W,
    float alpha_z, float alpha_xy, float gamma_damp, float kappa_exp,
    int blind_scale, int hetero_mode,
    int tan_iters, int tan_post_iters, float tan_step, int planarity_gate,
    int match_std, float floor_clip, int use_floor,
    float *out, float *meta_out
) {
    if (!vol || !out || D < 3 || H < 3 || W < 3) return -1;
    const int64_t N = (int64_t)D * H * W;
    const int64_t HW = (int64_t)H * W;

    float mean_v, std_v, mad_v, p01_v;
    compute_stats(vol, D, H, W, &mean_v, &std_v, &mad_v, &p01_v);

    /* Guard pure-constant / zero-air regions against division-by-zero or spurious firing. */
    if (std_v < 1e-6f || mad_v < 1e-4f) {
        if (out != vol) memcpy(out, vol, (size_t)N * sizeof(float));
        if (meta_out) {
            meta_out[0] = 0.0f;
            meta_out[1] = 0.0f;
            meta_out[2] = mean_v;
            meta_out[3] = mean_v;
            meta_out[4] = 0.0f;
        }
        return 0;
    }

    float sig_z = estimate_sigma_z(vol, D, H, W, mad_v);
    float scale = 1.0f;
    if (blind_scale) {
        scale = (0.265f - sig_z) / 0.129f;
        if (scale < 0.0f) scale = 0.0f;
        else if (scale > 1.0f) scale = 1.0f;
    }
    if (meta_out) {
        meta_out[0] = sig_z;
        meta_out[1] = scale;
        meta_out[2] = mean_v;
        meta_out[3] = mean_v;
        meta_out[4] = 0.0f;
    }
    if (scale <= 0.02f) {
        if (out != vol) memcpy(out, vol, (size_t)N * sizeof(float));
        return 0;
    }

    const float az0 = alpha_z * scale;
    const float axy0 = alpha_xy * scale;
    const int use_tangent = (tan_iters > 0 || tan_post_iters > 0) && tan_step > 0.0f;
    const int do_op = (az0 > 0.0f || axy0 > 0.0f);

    /* Fast streaming path: constant-coeff linear or Huber Helmholtz without tangent/hetero/log */
    if (!use_tangent && !hetero_mode && kappa_exp <= 1e-4f && !match_std && !use_floor) {
        float *du = (float *)malloc((size_t)N * sizeof(float));
        if (!du) return -2;
        if (do_op) {
            #pragma omp parallel for collapse(2) schedule(static)
            for (int z = 0; z < D; ++z) {
                for (int y = 0; y < H; ++y) {
                    int zm = z > 0 ? z - 1 : 0, zp = z + 1 < D ? z + 1 : D - 1;
                    int ym = y > 0 ? y - 1 : 0, yp = y + 1 < H ? y + 1 : H - 1;
                    for (int x = 0; x < W; ++x) {
                        int xm = x > 0 ? x - 1 : 0, xp = x + 1 < W ? x + 1 : W - 1;
                        int64_t i = (int64_t)z * HW + (int64_t)y * W + x;
                        float uc = vol[i];
                        float lz = vol[(int64_t)zp * HW + (int64_t)y * W + x]
                                 + vol[(int64_t)zm * HW + (int64_t)y * W + x] - 2.0f * uc;
                        float lxy = vol[(int64_t)z * HW + (int64_t)yp * W + x]
                                  + vol[(int64_t)z * HW + (int64_t)ym * W + x]
                                  + vol[(int64_t)z * HW + (int64_t)y * W + xp]
                                  + vol[(int64_t)z * HW + (int64_t)y * W + xm] - 4.0f * uc;
                        du[i] = -(az0 * lz + axy0 * lxy);
                    }
                }
            }
            if (gamma_damp > 0.0f) {
                double d2 = 0.0;
                #pragma omp parallel for reduction(+:d2) schedule(static)
                for (int64_t i = 0; i < N; ++i) d2 += (double)du[i] * (double)du[i];
                float sdu = sqrtf((float)(d2 / (double)N)) + 1e-5f;
                float gd_invs = gamma_damp / sdu;
                double dmean = 0.0;
                #pragma omp parallel for reduction(+:dmean) schedule(static)
                for (int64_t i = 0; i < N; ++i) {
                    float d = du[i];
                    float dh = d / (1.0f + gd_invs * fabsf(d));
                    du[i] = dh;
                    dmean += (double)dh;
                }
                float dm = (float)(dmean / (double)N);
                #pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < N; ++i) out[i] = vol[i] + (du[i] - dm);
            } else {
                #pragma omp parallel for schedule(static)
                for (int64_t i = 0; i < N; ++i) out[i] = vol[i] + du[i];
            }
        } else {
            if (out != vol) memcpy(out, vol, (size_t)N * sizeof(float));
        }
        free(du);
        if (meta_out) {
            double om = 0.0;
            #pragma omp parallel for reduction(+:om) schedule(static)
            for (int64_t i = 0; i < N; ++i) om += (double)out[i];
            meta_out[3] = (float)(om / (double)N);
        }
        return 0;
    }

    /* General path (normalized coordinates) */
    const float invs = 1.0f / std_v;
    float *un = (float *)malloc((size_t)N * sizeof(float));
    float *du = (float *)malloc((size_t)N * sizeof(float));
    if (!un || !du) { free(un); free(du); return -2; }

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < N; ++i) un[i] = (vol[i] - mean_v) * invs;

    float *nz = NULL, *ny = NULL, *nx = NULL, *cp = NULL;
    float *fz = NULL, *fy = NULL, *fx = NULL;
    float cp_mean = 0.0f;
    if (use_tangent) {
        if (D < 5 || H < 5 || W < 5) {
            free(un); free(du);
            return -1;
        }
        nz = (float *)malloc((size_t)N * sizeof(float));
        ny = (float *)malloc((size_t)N * sizeof(float));
        nx = (float *)malloc((size_t)N * sizeof(float));
        cp = (float *)malloc((size_t)N * sizeof(float));
        fz = (float *)malloc((size_t)N * sizeof(float));
        fy = (float *)malloc((size_t)N * sizeof(float));
        fx = (float *)malloc((size_t)N * sizeof(float));
        if (!nz || !ny || !nx || !cp || !fz || !fy || !fx) {
            free(un); free(du); free(nz); free(ny); free(nx); free(cp);
            free(fz); free(fy); free(fx);
            return -2;
        }
        int rc = compute_structure_normals(un, D, H, W, 0.7f, 2.2f, nz, ny, nx, cp, &cp_mean);
        if (rc != 0) {
            free(un); free(du); free(nz); free(ny); free(nx); free(cp);
            free(fz); free(fy); free(fx);
            return rc;
        }
        if (tan_iters > 0) {
            sheet_tangent_diffuse(un, fz, fy, fx, nz, ny, nx, cp, planarity_gate, D, H, W, tan_iters, tan_step);
        }
    }

    if (!do_op) {
        memcpy(out, un, (size_t)N * sizeof(float));
    } else if (!hetero_mode && kappa_exp <= 1e-4f) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int z = 0; z < D; ++z) {
            for (int y = 0; y < H; ++y) {
                int zm = z > 0 ? z - 1 : 0, zp = z + 1 < D ? z + 1 : D - 1;
                int ym = y > 0 ? y - 1 : 0, yp = y + 1 < H ? y + 1 : H - 1;
                for (int x = 0; x < W; ++x) {
                    int xm = x > 0 ? x - 1 : 0, xp = x + 1 < W ? x + 1 : W - 1;
                    int64_t i = (int64_t)z * HW + (int64_t)y * W + x;
                    float uc = un[i];
                    float lz = un[(int64_t)zp * HW + (int64_t)y * W + x]
                             + un[(int64_t)zm * HW + (int64_t)y * W + x] - 2.0f * uc;
                    float lxy = un[(int64_t)z * HW + (int64_t)yp * W + x]
                              + un[(int64_t)z * HW + (int64_t)ym * W + x]
                              + un[(int64_t)z * HW + (int64_t)y * W + xp]
                              + un[(int64_t)z * HW + (int64_t)y * W + xm] - 4.0f * uc;
                    du[i] = -(az0 * lz + axy0 * lxy);
                }
            }
        }
        if (gamma_damp > 0.0f) {
            double d2 = 0.0;
            #pragma omp parallel for reduction(+:d2) schedule(static)
            for (int64_t i = 0; i < N; ++i) d2 += (double)du[i] * (double)du[i];
            float sdu = sqrtf((float)(d2 / (double)N)) + 1e-5f;
            float gd_invs = gamma_damp / sdu;
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < N; ++i) {
                float d = du[i];
                float mu = un[i] + d / (1.0f + gd_invs * fabsf(d));
                if (use_floor && mu < floor_clip) mu = floor_clip;
                out[i] = mu;
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < N; ++i) {
                float mu = un[i] + du[i];
                if (use_floor && mu < floor_clip) mu = floor_clip;
                out[i] = mu;
            }
        }
    } else {
        float *us = (float *)malloc((size_t)N * sizeof(float));
        float *tmp = (float *)malloc((size_t)N * sizeof(float));
        float *az = (float *)malloc((size_t)N * sizeof(float));
        float *axy = (float *)malloc((size_t)N * sizeof(float));
        if (!us || !tmp || !az || !axy) {
            free(un); free(du); free(us); free(tmp); free(az); free(axy);
            free(nz); free(ny); free(nx); free(cp); free(fz); free(fy); free(fx);
            return -2;
        }
        if (hetero_mode) {
            gauss3d_sep(un, us, tmp, D, H, W, 0.7f);
            int step = (int)(N / 20000);
            if (step < 1) step = 1;
            int cap = (int)(N / step) + 16;
            float *gsmp = (float *)malloc((size_t)cap * sizeof(float));
            int ns = 0;
            if (gsmp) {
                for (int z = 0; z < D; ++z) {
                    int zm = z > 0 ? z - 1 : 0, zp = z + 1 < D ? z + 1 : D - 1;
                    for (int y = 0; y < H; ++y) {
                        int ym = y > 0 ? y - 1 : 0, yp = y + 1 < H ? y + 1 : H - 1;
                        for (int x = 0; x < W; ++x) {
                            int64_t i = (int64_t)z * HW + (int64_t)y * W + x;
                            if (i % step != 0 || ns >= cap) continue;
                            int xm = x > 0 ? x - 1 : 0, xp = x + 1 < W ? x + 1 : W - 1;
                            float gz = 0.5f * (us[(int64_t)zp * HW + (int64_t)y * W + x] - us[(int64_t)zm * HW + (int64_t)y * W + x]);
                            float gy = 0.5f * (us[(int64_t)z * HW + (int64_t)yp * W + x] - us[(int64_t)z * HW + (int64_t)ym * W + x]);
                            float gx = 0.5f * (us[(int64_t)z * HW + (int64_t)y * W + xp] - us[(int64_t)z * HW + (int64_t)y * W + xm]);
                            gsmp[ns++] = sqrtf(gz * gz + gy * gy + gx * gx);
                        }
                    }
                }
                qsort(gsmp, (size_t)ns, sizeof(float), cmp_float);
            }
            float gp90 = (gsmp && ns > 0) ? (gsmp[(int)(0.90f * (float)(ns - 1))] + 1e-5f) : 1.0f;
            free(gsmp);

            #pragma omp parallel for collapse(2) schedule(static)
            for (int z = 0; z < D; ++z) {
                for (int y = 0; y < H; ++y) {
                    int zm = z > 0 ? z - 1 : 0, zp = z + 1 < D ? z + 1 : D - 1;
                    int ym = y > 0 ? y - 1 : 0, yp = y + 1 < H ? y + 1 : H - 1;
                    for (int x = 0; x < W; ++x) {
                        int xm = x > 0 ? x - 1 : 0, xp = x + 1 < W ? x + 1 : W - 1;
                        int64_t i = (int64_t)z * HW + (int64_t)y * W + x;
                        float uval = us[i];
                        float gz = 0.5f * (us[(int64_t)zp * HW + (int64_t)y * W + x] - us[(int64_t)zm * HW + (int64_t)y * W + x]);
                        float gy = 0.5f * (us[(int64_t)z * HW + (int64_t)yp * W + x] - us[(int64_t)z * HW + (int64_t)ym * W + x]);
                        float gx = 0.5f * (us[(int64_t)z * HW + (int64_t)y * W + xp] - us[(int64_t)z * HW + (int64_t)y * W + xm]);
                        float gs = sqrtf(gz * gz + gy * gy + gx * gx) / gp90;
                        if (gs > 1.5f) gs = 1.5f;
                        float wc = expf(-0.5f * ((uval - 0.15f) / 1.05f) * ((uval - 0.15f) / 1.05f));
                        float wb = gs * expf(-0.5f * ((uval + 0.55f) / 0.55f) * ((uval + 0.55f) / 0.55f));
                        float wi = 1.0f / (1.0f + expf(-2.5f * (uval - 1.45f)));
                        float wa = 1.0f / (1.0f + expf(2.5f * (uval + 1.05f)));
                        float mult = 0.58f + 0.62f * wc + 0.50f * wb - 0.28f * wi - 0.28f * wa;
                        if (mult < 0.25f) mult = 0.25f;
                        else if (mult > 1.75f) mult = 1.75f;
                        az[i] = az0 * mult;
                        axy[i] = axy0 * mult;
                    }
                }
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < N; ++i) { az[i] = az0; axy[i] = axy0; }
        }

        if (kappa_exp > 1e-4f) {
            /* Optional log-domain outlier compression (damps high-attenuation spikes). */
            float u_air = (p01_v - mean_v) * invs;
            float imin = expf(-kappa_exp * 6.5f);
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < N; ++i) {
                float sh = un[i] - u_air;
                if (sh < 0.0f) sh = 0.0f;
                else if (sh > 6.0f) sh = 6.0f;
                tmp[i] = expf(-kappa_exp * sh);
            }
            div_a_grad_3d(tmp, az, axy, D, H, W, du);
            double d2 = 0.0;
            #pragma omp parallel for reduction(+:d2) schedule(static)
            for (int64_t i = 0; i < N; ++i) d2 += (double)du[i] * (double)du[i];
            float sdi = sqrtf((float)(d2 / (double)N)) + 1e-5f;
            float gd_invs = (gamma_damp > 0.0f) ? (gamma_damp / sdi) : 0.0f;
            float invk = -1.0f / kappa_exp;
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < N; ++i) {
                float d = -du[i];
                float dh = (gd_invs > 0.0f) ? (d / (1.0f + gd_invs * fabsf(d))) : d;
                float Ih = tmp[i] + dh;
                if (Ih < imin) Ih = imin;
                else if (Ih > 1.02f) Ih = 1.02f;
                float mu = logf(Ih) * invk;
                if (use_floor && mu < floor_clip) mu = floor_clip;
                out[i] = mu;
            }
        } else {
            div_a_grad_3d(un, az, axy, D, H, W, du);
            double d2 = 0.0;
            #pragma omp parallel for reduction(+:d2) schedule(static)
            for (int64_t i = 0; i < N; ++i) d2 += (double)du[i] * (double)du[i];
            float sdu = sqrtf((float)(d2 / (double)N)) + 1e-5f;
            float gd_invs = (gamma_damp > 0.0f) ? (gamma_damp / sdu) : 0.0f;
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < N; ++i) {
                float d = -du[i];
                float dh = (gd_invs > 0.0f) ? (d / (1.0f + gd_invs * fabsf(d))) : d;
                float mu = un[i] + dh;
                if (use_floor && mu < floor_clip) mu = floor_clip;
                out[i] = mu;
            }
        }
        free(us); free(tmp); free(az); free(axy);
    }

    if (use_tangent && tan_post_iters > 0) {
        sheet_tangent_diffuse(out, fz, fy, fx, nz, ny, nx, cp, planarity_gate, D, H, W, tan_post_iters, tan_step * 0.9f);
    }

    double om = 0.0, om2 = 0.0;
    #pragma omp parallel for reduction(+:om,om2) schedule(static)
    for (int64_t i = 0; i < N; ++i) {
        double v = (double)out[i];
        om += v;
        om2 += v * v;
    }
    om /= (double)N;
    if (match_std) {
        double ov = om2 / (double)N - om * om;
        float osd = sqrtf((float)(ov > 1e-12 ? ov : 1e-12));
        float sc_o = std_v / osd;
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; ++i) out[i] = (out[i] - (float)om) * sc_o + mean_v;
    } else {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; ++i) out[i] = (out[i] - (float)om) * std_v + mean_v;
    }

    if (meta_out) {
        double fm = 0.0;
        #pragma omp parallel for reduction(+:fm) schedule(static)
        for (int64_t i = 0; i < N; ++i) fm += (double)out[i];
        meta_out[3] = (float)(fm / (double)N);
        meta_out[4] = cp_mean;
    }

    free(un); free(du);
    free(nz); free(ny); free(nx); free(cp);
    free(fz); free(fy); free(fx);
    return 0;
}

/* Portable 3D R2C FFT isotropic Wiener baseline (uses vct_fft.h: MKL / FFTW3 / builtin). */
VCT_API int vct_wiener_iso_3d_f32(
    const float *vol, int D, int H, int W, float alpha, float lam, float *out
) {
    if (!vol || !out || D < 2 || H < 2 || W < 2) return -1;
    const int64_t N = (int64_t)D * H * W;
    const int Wh = W / 2 + 1;
    float mean_v, std_v, mad_v, p01_v;
    compute_stats(vol, D, H, W, &mean_v, &std_v, &mad_v, &p01_v);
    if (std_v < 1e-6f) {
        if (out != vol) memcpy(out, vol, (size_t)N * sizeof(float));
        return 0;
    }
    const float invs = 1.0f / std_v;
    float *un = (float *)malloc((size_t)N * sizeof(float));
    float *spec = (float *)calloc((size_t)D * (size_t)H * (size_t)(2 * Wh), sizeof(float));
    if (!un || !spec) { free(un); free(spec); return -2; }

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < N; ++i) un[i] = (vol[i] - mean_v) * invs;

    int rc = vct_fft_r2c_3d(un, spec, D, H, W);
    if (rc == 0) {
        const float tp = 6.28318530718f;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int z = 0; z < D; ++z) {
            for (int y = 0; y < H; ++y) {
                float lz = 2.0f * (1.0f - cosf(tp * (float)(z <= D / 2 ? z : z - D) / (float)D));
                float ly = 2.0f * (1.0f - cosf(tp * (float)(y <= H / 2 ? y : y - H) / (float)H));
                float *row = spec + ((int64_t)z * H + y) * (2 * Wh);
                for (int x = 0; x < Wh; ++x) {
                    float lx = 2.0f * (1.0f - cosf(tp * (float)x / (float)W));
                    float hf = 1.0f / (1.0f + alpha * (lz + ly + lx));
                    float g = hf / (hf * hf + lam);
                    row[2 * x] *= g;
                    row[2 * x + 1] *= g;
                }
            }
        }
        rc = vct_fft_c2r_3d(spec, out, D, H, W, 1.0f / (float)N);
    }
    free(un);
    free(spec);
    if (rc != 0) return -3;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < N; ++i) out[i] = out[i] * std_v + mean_v;
    return 0;
}
