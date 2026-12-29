/*
 * scatter_relief.c — 2nd-order analytic Morlet scattering and 3D relief tensor.
 *
 * Computes 11 polarity-invariant and scale-invariant 3D structural channels
 * using portable 2D/3D FFTs and fast 3-pass box smoothing.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "vct_fft.h"

#ifdef _WIN32
#define VCT_API __declspec(dllexport)
#else
#define VCT_API
#endif

#define MAX_D 64
#define PI_F 3.14159265358979323846f

static inline int reflect_i(int i, int n) {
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

static void box3_slice_f32(const float *in, float *out, float *tmp, int H, int W, float sigma) {
    if (sigma <= 0.1f) { memcpy(out, in, (size_t)H * W * sizeof(float)); return; }
    int r = (int)floorf(sqrtf((12.0f * sigma * sigma / 3.0f) + 1.0f) * 0.5f);
    if (r < 1) r = 1;
    if (r > (H < W ? H : W) / 4) r = (H < W ? H : W) / 4;
    float inv = 1.0f / (float)(2 * r + 1);
    memcpy(out, in, (size_t)H * W * sizeof(float));
    for (int pass = 0; pass < 3; pass++) {
        for (int y = 0; y < H; y++) {
            const float *row = out + (size_t)y * W;
            float *d = tmp + (size_t)y * W;
            float acc = 0.0f;
            for (int k = -r; k <= r; k++) acc += row[reflect_i(k, W)];
            d[0] = acc * inv;
            for (int x = 1; x < W; x++) {
                acc += row[reflect_i(x + r, W)] - row[reflect_i(x - r - 1, W)];
                d[x] = acc * inv;
            }
        }
        const int BW = 64;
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
                float *d = out + (size_t)y * W + x0;
                for (int j = 0; j < bw; j++) { acc[j] += ra[j] - rs[j]; d[j] = acc[j] * inv; }
            }
        }
    }
}

static void gauss_small_2d(const float *in, float *out, float *tmp, int H, int W, float sigma) {
    if (sigma <= 0.1f) { memcpy(out, in, (size_t)H * W * sizeof(float)); return; }
    if (sigma >= 4.0f) { box3_slice_f32(in, out, tmp, H, W, sigma); return; }
    int rad = (int)ceilf(3.0f * sigma);
    if (rad > 12) rad = 12;
    int kw = 2 * rad + 1;
    float ker[25]; float sum = 0.0f, inv2 = 0.5f / (sigma * sigma);
    for (int k = -rad; k <= rad; k++) { float w = expf(-(float)(k * k) * inv2); ker[k + rad] = w; sum += w; }
    float invs = 1.0f / sum;
    for (int k = 0; k < kw; k++) ker[k] *= invs;
    for (int y = 0; y < H; y++) {
        const float *r = in + (size_t)y * W;
        float *t = tmp + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            float acc = 0.0f;
            if (x >= rad && x + rad < W) {
                const float *p = r + x - rad;
                for (int k = 0; k < kw; k++) acc += p[k] * ker[k];
            } else {
                for (int k = -rad; k <= rad; k++) acc += r[reflect_i(x + k, W)] * ker[k + rad];
            }
            t[x] = acc;
        }
    }
    for (int y = 0; y < H; y++) {
        float *o = out + (size_t)y * W;
        const float *s0 = tmp + (size_t)reflect_i(y - rad, H) * W;
        float w0 = ker[0];
        for (int x = 0; x < W; x++) o[x] = w0 * s0[x];
        for (int k = -rad + 1; k <= rad; k++) {
            float wk = ker[k + rad];
            const float *sr = tmp + (size_t)reflect_i(y + k, H) * W;
            for (int x = 0; x < W; x++) o[x] += wk * sr[x];
        }
    }
}

static void gauss_z_3d(const float *in, float *out, int D, int H, int W, float sigma) {
    int rad = (int)ceilf(3.0f * sigma);
    if (rad < 1) rad = 1; if (rad > 6) rad = 6;
    float ker[13]; float sum = 0.0f, inv2 = 0.5f / (sigma * sigma);
    for (int k = -rad; k <= rad; k++) { float w = expf(-(float)(k * k) * inv2); ker[k + rad] = w; sum += w; }
    for (int k = 0; k < 2 * rad + 1; k++) ker[k] /= sum;
    size_t HW = (size_t)H * (size_t)W;
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        float *dst = out + (size_t)z * HW;
        memset(dst, 0, HW * sizeof(float));
        for (int k = -rad; k <= rad; k++) {
            const float *src = in + (size_t)reflect_i(z + k, D) * HW;
            float wk = ker[k + rad];
            for (size_t i = 0; i < HW; i++) dst[i] += wk * src[i];
        }
    }
}

static void jacobi_eigh(const double *A_in, int n, double *evals, double *V) {
    double A[MAX_D * MAX_D];
    for (int i = 0; i < n * n; i++) A[i] = A_in[i];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) V[i * n + j] = (i == j) ? 1.0 : 0.0;
    for (int sw = 0; sw < 50; sw++) {
        double off2 = 0.0;
        for (int p = 0; p < n - 1; p++)
            for (int q = p + 1; q < n; q++) off2 += A[p * n + q] * A[p * n + q];
        if (off2 < 1e-22) break;
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                double apq = A[p * n + q];
                if (fabs(apq) < 1e-14) continue;
                double app = A[p * n + p], aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = 0.0; A[q * n + p] = 0.0;
                for (int r = 0; r < n; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    double nrp = c * arp - s * arq, nrq = s * arp + c * arq;
                    A[r * n + p] = nrp; A[p * n + r] = nrp;
                    A[r * n + q] = nrq; A[q * n + r] = nrq;
                }
                for (int r = 0; r < n; r++) {
                    double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < n; i++) evals[i] = A[i * n + i];
    for (int i = 0; i < n - 1; i++) {
        int mn = i;
        for (int j = i + 1; j < n; j++) if (evals[j] < evals[mn]) mn = j;
        if (mn != i) {
            double tv = evals[i]; evals[i] = evals[mn]; evals[mn] = tv;
            for (int r = 0; r < n; r++) {
                double tc = V[r * n + i]; V[r * n + i] = V[r * n + mn]; V[r * n + mn] = tc;
            }
        }
    }
}

static void auto95_subspace(const float *src, int D, int H, int W, float *out, float env_sig) {
    size_t HW = (size_t)H * (size_t)W;
    int st = (int)(HW / 8192); if (st < 1) st = 1;
    int ns = (int)((HW + (size_t)st - 1) / (size_t)st);
    double C[MAX_D * MAX_D]; memset(C, 0, sizeof(C));
    float col[MAX_D];
    for (int si = 0; si < ns; si++) {
        size_t i = (size_t)si * (size_t)st;
        double n2 = 1e-10;
        for (int z = 0; z < D; z++) { float v = src[(size_t)z * HW + i]; col[z] = v; n2 += (double)v * v; }
        double inv = 1.0 / sqrt(n2);
        for (int a = 0; a < D; a++) {
            double ca = (double)col[a] * inv;
            for (int b = a; b < D; b++) C[a * D + b] += ca * ((double)col[b] * inv);
        }
    }
    double inv_ns = 1.0 / (double)(ns > 0 ? ns : 1);
    for (int a = 0; a < D; a++)
        for (int b = a; b < D; b++) { double v = C[a * D + b] * inv_ns; C[a * D + b] = v; C[b * D + a] = v; }
    double evals[MAX_D], V[MAX_D * MAX_D];
    jacobi_eigh(C, D, evals, V);
    double tot = 1e-12;
    for (int i = 0; i < D; i++) { if (evals[i] < 0.0) evals[i] = 0.0; tot += evals[i]; }
    double cum = 0.0; int k_rm = 2;
    for (int i = D - 1; i >= 0; i--) {
        cum += evals[i] / tot;
        if (cum >= 0.95) { k_rm = D - i; break; }
    }
    if (k_rm < 2) k_rm = 2;
    if (k_rm > D - 3) k_rm = D - 3;
    int keep = D - k_rm;
    float Vf[MAX_D * MAX_D];
    for (int r = 0; r < D; r++)
        for (int c = 0; c < keep; c++) Vf[c * D + r] = (float)V[r * D + c];

    float *raw = (float*)malloc(HW * sizeof(float));
    float *tmp = (float*)malloc(HW * sizeof(float));
    float inv_k = 1.0f / (float)keep;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < HW; i++) {
        float cv[MAX_D];
        for (int z = 0; z < D; z++) cv[z] = src[(size_t)z * HW + i];
        float s2 = 0.0f;
        for (int c = 0; c < keep; c++) {
            const float *qc = Vf + c * D;
            float dot = 0.0f;
            for (int z = 0; z < D; z++) dot += qc[z] * cv[z];
            s2 += dot * dot;
        }
        raw[i] = sqrtf(s2 * inv_k + 1e-8f);
    }
    gauss_small_2d(raw, out, tmp, H, W, env_sig);
    free(raw); free(tmp);
}

static void struct_relief_for_vol(
    const float *src, int D, int H, int W, float rz_s, float rxy_s,
    float *ncurv_out, float *ipr3d_out, float *etr_out
) {
    size_t HW = (size_t)H * (size_t)W;
    size_t DHW = (size_t)D * HW;
    float *s1 = (float*)malloc(DHW * sizeof(float));
    float *sm = (float*)malloc(DHW * sizeof(float));
    gauss_z_3d(src, s1, D, H, W, 0.7f);
    #pragma omp parallel
    {
        float *tl = (float*)malloc(HW * sizeof(float));
        #pragma omp for schedule(static)
        for (int z = 0; z < D; z++) gauss_small_2d(s1 + (size_t)z * HW, sm + (size_t)z * HW, tl, H, W, 1.0f);
        free(tl);
    }
    free(s1);

    int cz0 = D / 2 - 3; if (cz0 < 2) cz0 = 2;
    int cz1 = D / 2 + 4; if (cz1 > D - 2) cz1 = D - 2;
    int nz = cz1 - cz0;
    float *j00 = (float*)malloc((size_t)D * HW * sizeof(float));
    float *j01 = (float*)malloc((size_t)D * HW * sizeof(float));
    float *j02 = (float*)malloc((size_t)D * HW * sizeof(float));
    float *tr  = (float*)malloc((size_t)D * HW * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        int zm = (z > 0) ? z - 1 : 0, zp = (z < D - 1) ? z + 1 : D - 1;
        float idz = (z == 0 || z == D - 1) ? 1.0f : 0.5f;
        const float *cur = sm + (size_t)z * HW;
        const float *pz = sm + (size_t)zm * HW;
        const float *nz_ = sm + (size_t)zp * HW;
        for (int y = 0; y < H; y++) {
            int ym = (y > 0) ? y - 1 : 0, yp = (y < H - 1) ? y + 1 : H - 1;
            float idy = (y == 0 || y == H - 1) ? 1.0f : 0.5f;
            for (int x = 0; x < W; x++) {
                int xm = (x > 0) ? x - 1 : 0, xp = (x < W - 1) ? x + 1 : W - 1;
                float idx = (x == 0 || x == W - 1) ? 1.0f : 0.5f;
                size_t i = (size_t)y * W + x;
                float gz = (nz_[i] - pz[i]) * idz;
                float gy = (cur[(size_t)yp * W + x] - cur[(size_t)ym * W + x]) * idy;
                float gx = (cur[(size_t)y * W + xp] - cur[(size_t)y * W + xm]) * idx;
                j00[(size_t)z * HW + i] = gz * gz;
                j01[(size_t)z * HW + i] = gz * gy;
                j02[(size_t)z * HW + i] = gz * gx;
                tr[(size_t)z * HW + i]  = gz * gz + gy * gy + gx * gx;
            }
        }
    }
    free(sm);

    /* Smooth each needed tensor component */
    float *buf = (float*)malloc(DHW * sizeof(float));
    float *arrs[4] = {j00, j01, j02, tr};
    for (int k = 0; k < 4; k++) {
        gauss_z_3d(arrs[k], buf, D, H, W, rz_s);
        #pragma omp parallel
        {
            float *tl = (float*)malloc(HW * sizeof(float));
            #pragma omp for schedule(static)
            for (int z = 0; z < D; z++) gauss_small_2d(buf + (size_t)z * HW, arrs[k] + (size_t)z * HW, tl, H, W, rxy_s);
            free(tl);
        }
    }
    free(buf);

    float *sx = (float*)malloc(HW * sizeof(float));
    float *sy = (float*)malloc(HW * sizeof(float));
    float *tmp = (float*)malloc(HW * sizeof(float));
    float *raw = (float*)malloc(HW * sizeof(float));
    float inv_nz = 1.0f / (float)nz;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < HW; i++) {
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, trm = 0.0f;
        for (int z = cz0; z < cz1; z++) {
            float td = tr[(size_t)z * HW + i] + 1e-12f;
            float invt = 1.0f / td;
            a00 += j00[(size_t)z * HW + i] * invt;
            a01 += j01[(size_t)z * HW + i] * invt;
            a02 += j02[(size_t)z * HW + i] * invt;
            trm += tr[(size_t)z * HW + i];
        }
        a00 *= inv_nz; a01 *= inv_nz; a02 *= inv_nz;
        float den = a00 + 0.05f;
        sy[i] = -a01 / den;
        sx[i] = -a02 / den;
        if (etr_out) raw[i] = trm * inv_nz;
    }
    free(j00); free(j01); free(j02);

    if (etr_out) {
        int ns = (HW < 8192) ? (int)HW : 8192;
        size_t st = HW / (size_t)ns; if (st < 1) st = 1;
        float *sb = (float*)malloc((size_t)ns * sizeof(float));
        int cnt = 0;
        for (size_t i = 0; i < HW && cnt < ns; i += st) sb[cnt++] = raw[i];
        float med = median_f32(sb, cnt) + 1e-10f;
        free(sb);
        for (size_t i = 0; i < HW; i++) raw[i] = logf(raw[i] / med + 1e-6f);
        gauss_small_2d(raw, etr_out, tmp, H, W, 3.0f);
    }

    if (ipr3d_out) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < HW; i++) {
            float s = 1e-10f, s2 = 0.0f;
            for (int z = 2; z < D - 2; z++) { float v = tr[(size_t)z * HW + i]; s += v; s2 += v * v; }
            raw[i] = s2 / (s * s);
        }
        gauss_small_2d(raw, ipr3d_out, tmp, H, W, 3.0f);
    }
    free(tr);

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        int ym = (y > 0) ? y - 1 : 0, yp = (y < H - 1) ? y + 1 : H - 1;
        float idy = (y == 0 || y == H - 1) ? 1.0f : 0.5f;
        for (int x = 0; x < W; x++) {
            int xm = (x > 0) ? x - 1 : 0, xp = (x < W - 1) ? x + 1 : W - 1;
            float idx = (x == 0 || x == W - 1) ? 1.0f : 0.5f;
            float dyy = (sy[(size_t)yp * W + x] - sy[(size_t)ym * W + x]) * idy;
            float dyx = (sy[(size_t)y * W + xp] - sy[(size_t)y * W + xm]) * idx;
            float dxy = (sx[(size_t)yp * W + x] - sx[(size_t)ym * W + x]) * idy;
            float dxx = (sx[(size_t)y * W + xp] - sx[(size_t)y * W + xm]) * idx;
            raw[(size_t)y * W + x] = logf(dyy * dyy + dyx * dyx + dxy * dxy + dxx * dxx + 1e-6f);
        }
    }
    gauss_small_2d(raw, ncurv_out, tmp, H, W, 3.5f);
    free(sx); free(sy); free(tmp); free(raw);
}

/* Main entry point: computes all 11 2nd-order structural and scattering maps. */
VCT_API int vct_scatter_relief_f32(
    const float *vn, int D, int H, int W, float hp_sig, float env_sig, float soft_clamp,
    float *st_u_ncurv, float *st_hp_ncurv, float *st_u_ipr3d, float *st_hp_etr,
    float *sc_s1_lo, float *sc_s1_hi, float *sc_cv_lo, float *sc_cv_hi,
    float *d2hi_logrms, float *u_auto95, float *hp_auto95
) {
    if (!vn || D < 11 || D > MAX_D || H < 32 || W < 32) return -1;
    size_t HW = (size_t)H * (size_t)W;
    size_t DHW = (size_t)D * HW;
    int Wc = W / 2 + 1;
    size_t HWc = (size_t)H * (size_t)Wc;
    size_t DHWc = (size_t)D * HWc;

    /* 1. Spatial high-pass + soft-clamp + cylindrical non-separable 3D PSD whitener */
    float *hp = (float*)malloc(DHW * sizeof(float));
    float *hpf = (float*)malloc(DHW * sizeof(float));
    float *u = (float*)malloc(DHW * sizeof(float));
    vct_cpxf *F = (vct_cpxf*)malloc(DHWc * sizeof(vct_cpxf));
    if (!hp || !hpf || !u || !F) return -2;

    #pragma omp parallel
    {
        float *tl = (float*)malloc(HW * sizeof(float));
        float *bl = (float*)malloc(HW * sizeof(float));
        #pragma omp for schedule(static)
        for (int z = 0; z < D; z++) {
            const float *src = vn + (size_t)z * HW;
            box3_slice_f32(src, bl, tl, H, W, hp_sig);
            float *dhp = hp + (size_t)z * HW;
            float *dhf = hpf + (size_t)z * HW;
            for (size_t i = 0; i < HW; i++) {
                float h = src[i] - bl[i];
                dhp[i] = h;
                dhf[i] = soft_clamp * tanhf(h / soft_clamp);
            }
        }
        free(tl); free(bl);
    }

    int status = vct_fft_r2c_3d(hpf, (float *)F, D, H, W);
    free(hpf);
    if (status != 0) { free(hp); free(u); free(F); return -3; }

    /* Radial PSD binning per kz (16 bins) */
    const int NB = 16;
    float *ky = (float*)malloc((size_t)H * sizeof(float));
    float *kx = (float*)malloc((size_t)Wc * sizeof(float));
    for (int y = 0; y < H; y++) ky[y] = (y <= H / 2) ? ((float)y / (float)H) : ((float)(y - H) / (float)H);
    for (int x = 0; x < Wc; x++) kx[x] = (float)x / (float)W;
    unsigned char *bi = (unsigned char*)malloc(HWc);
    double cnt[16] = {0};
    for (int y = 0; y < H; y++)
        for (int x = 0; x < Wc; x++) {
            float kr = sqrtf(ky[y] * ky[y] + kx[x] * kx[x]);
            int b = (int)(kr * ((float)NB / 0.71f));
            if (b < 0) b = 0; if (b >= NB) b = NB - 1;
            bi[(size_t)y * Wc + x] = (unsigned char)b;
            cnt[b] += 1.0;
        }
    free(ky); free(kx);
    double psd[MAX_D * 16];
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        double psum[16] = {0};
        const vct_cpxf *Fz = F + (size_t)z * HWc;
        for (size_t i = 0; i < HWc; i++) {
            float re = Fz[i].real, im = Fz[i].imag;
            psum[bi[i]] += (double)(re * re + im * im);
        }
        double lp[16], lps[16];
        for (int b = 0; b < NB; b++) lp[b] = log(psum[b] / (cnt[b] + 1e-9) + 1e-10);
        /* 1D Gaussian smooth sigma=1.0 along radial bins */
        float gk[7]; float gs = 0.0f;
        for (int k = -3; k <= 3; k++) { gk[k + 3] = expf(-0.5f * (float)(k * k)); gs += gk[k + 3]; }
        for (int k = 0; k < 7; k++) gk[k] /= gs;
        for (int b = 0; b < NB; b++) {
            double acc = 0.0;
            for (int k = -3; k <= 3; k++) acc += (double)gk[k + 3] * lp[reflect_i(b + k, NB)];
            lps[b] = exp(acc);
        }
        for (int b = 0; b < NB; b++) psd[z * NB + b] = pow(lps[b] + 1e-8, -0.55);
    }
    /* Median gain normalization */
    float gsamp[MAX_D * 16];
    for (int i = 0; i < D * NB; i++) gsamp[i] = (float)psd[i];
    float gmed = median_f32(gsamp, D * NB) + 1e-8f;
    float inv_gmed = (1.0f / gmed) / (float)DHW;
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < D; z++) {
        float gz[16];
        for (int b = 0; b < NB; b++) gz[b] = (float)psd[z * NB + b] * inv_gmed;
        vct_cpxf *Fz = F + (size_t)z * HWc;
        for (size_t i = 0; i < HWc; i++) {
            float g = gz[bi[i]];
            Fz[i].real *= g; Fz[i].imag *= g;
        }
    }
    free(bi);
    if (vct_fft_c2r_3d((const float *)F, u, D, H, W, 1.0f) != 0) {
        free(hp); free(u); free(F); return -4;
    }
    free(F);

    /* Remove per-column axial mean from u & hp (exact polarity-preserving centering.) */
    float invD = 1.0f / (float)D;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < HW; i++) {
        float mu = 0.0f, mh = 0.0f;
        for (int z = 0; z < D; z++) { mu += u[(size_t)z * HW + i]; mh += hp[(size_t)z * HW + i]; }
        mu *= invD; mh *= invD;
        for (int z = 0; z < D; z++) { u[(size_t)z * HW + i] -= mu; hp[(size_t)z * HW + i] -= mh; }
    }

    /* 2. 3D Structure-Tensor Relief Curvature, 3D Grad-IPR & Log-Trace Energy */
    struct_relief_for_vol(u, D, H, W, 1.2f, 3.0f, st_u_ncurv, st_u_ipr3d, NULL);
    struct_relief_for_vol(hp, D, H, W, 1.5f, 4.0f, st_hp_ncurv, NULL, st_hp_etr);

    /* 3. High-pass d2 suppressor (`d2hi_logrms`) */
    {
        int D2 = D - 2;
        float *rms = (float*)calloc(HW, sizeof(float));
        #pragma omp parallel
        {
            float *d2s = (float*)malloc(HW * sizeof(float));
            float *bl = (float*)malloc(HW * sizeof(float));
            float *tl = (float*)malloc(HW * sizeof(float));
            float *acc_l = (float*)calloc(HW, sizeof(float));
            #pragma omp for schedule(static)
            for (int z = 0; z < D2; z++) {
                const float *p0 = u + (size_t)z * HW;
                const float *p1 = p0 + HW;
                const float *p2 = p1 + HW;
                for (size_t i = 0; i < HW; i++) d2s[i] = p2[i] - 2.0f * p1[i] + p0[i];
                box3_slice_f32(d2s, bl, tl, H, W, 6.0f);
                for (size_t i = 0; i < HW; i++) { float dh = d2s[i] - bl[i]; acc_l[i] += dh * dh; }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < HW; i++) rms[i] += acc_l[i];
            }
            free(d2s); free(bl); free(tl); free(acc_l);
        }
        float invD2 = 1.0f / (float)D2;
        for (size_t i = 0; i < HW; i++) rms[i] = sqrtf(rms[i] * invD2 + 1e-8f);
        int ns = (HW < 8192) ? (int)HW : 8192; size_t st = HW / (size_t)ns; if (st < 1) st = 1;
        float *sb = (float*)malloc((size_t)ns * sizeof(float)); int cnt = 0;
        for (size_t i = 0; i < HW && cnt < ns; i += st) sb[cnt++] = rms[i];
        float rmed = median_f32(sb, cnt) + 1e-6f; free(sb);
        for (size_t i = 0; i < HW; i++) rms[i] = logf(rms[i] / rmed + 1e-6f);
        float *tmp = (float*)malloc(HW * sizeof(float));
        gauss_small_2d(rms, d2hi_logrms, tmp, H, W, env_sig);
        free(rms); free(tmp);
    }

    /* 4. Adaptive-Rank 95% Global Minor Subspace (u_auto95 & hp_auto95) */
    auto95_subspace(u, D, H, W, u_auto95, env_sig);
    auto95_subspace(hp, D, H, W, hp_auto95, env_sig);
    free(hp);

    /* 5. 2nd-Order Analytic Morlet Wavelet Scattering (lo=0.05, hi=0.25 x 4 orient via oneMKL 2D C2C.) */
    {
        float *urms = (float*)malloc(HW * sizeof(float));
        float *urms_sm = (float*)malloc(HW * sizeof(float));
        float *tmp = (float*)malloc(HW * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < HW; i++) {
            float s2 = 0.0f;
            for (int z = 0; z < D; z++) { float v = u[(size_t)z * HW + i]; s2 += v * v; }
            urms[i] = sqrtf(s2 * invD + 1e-8f);
        }
        gauss_small_2d(urms, urms_sm, tmp, H, W, env_sig);
        for (size_t i = 0; i < HW; i++) urms_sm[i] += 1e-6f;
        free(urms);

        int zsel[5], nz = 0;
        int offs[5] = {-6, -3, 0, 3, 6};
        for (int k = 0; k < 5; k++) { int z = D / 2 + offs[k]; if (z >= 1 && z < D - 1) zsel[nz++] = z; }

        vct_cpxf *FU = (vct_cpxf*)malloc((size_t)nz * HW * sizeof(vct_cpxf));
        vct_cpxf *FW = (vct_cpxf*)malloc(HW * sizeof(vct_cpxf));
        float *kyf = (float*)malloc((size_t)H * sizeof(float));
        float *kxf = (float*)malloc((size_t)W * sizeof(float));
        for (int y = 0; y < H; y++) kyf[y] = (y <= H / 2) ? ((float)y / (float)H) : ((float)(y - H) / (float)H);
        for (int x = 0; x < W; x++) kxf[x] = (x <= W / 2) ? ((float)x / (float)W) : ((float)(x - W) / (float)W);
        for (int zi = 0; zi < nz; zi++) {
            const float *sl = u + (size_t)zsel[zi] * HW;
            vct_cpxf *dst = FU + (size_t)zi * HW;
            for (size_t i = 0; i < HW; i++) { dst[i].real = sl[i]; dst[i].imag = 0.0f; }
            vct_fft_c2c_2d(dst, H, W, 0);
        }
        float *s1 = (float*)malloc(HW * sizeof(float));
        float *s1_sq = (float*)malloc(HW * sizeof(float));
        float *s1_sm = (float*)malloc(HW * sizeof(float));
        float *s1_e = (float*)malloc(HW * sizeof(float));
        float inv_hw = 1.0f / (float)HW;
        float inv_nzo = 1.0f / (float)(nz * 4);
        float f0s[2] = {0.05f, 0.25f};
        float *o_s1[2] = {sc_s1_lo, sc_s1_hi};
        float *o_cv[2] = {sc_cv_lo, sc_cv_hi};
        for (int fi = 0; fi < 2; fi++) {
            float f0 = f0s[fi], sf = 0.35f * f0;
            float inv2sf = 0.5f / (sf * sf), inv2ko = 0.5f / (1.3f * 1.3f * sf * sf);
            float g0c = expf(-0.5f * (f0 / sf) * (f0 / sf));
            memset(s1, 0, HW * sizeof(float));
            for (int it = 0; it < 4; it++) {
                float th = (float)it * (PI_F * 0.25f);
                float ct = cosf(th), st_ = sinf(th);
                for (int zi = 0; zi < nz; zi++) {
                    const vct_cpxf *fz = FU + (size_t)zi * HW;
                    #pragma omp parallel for schedule(static)
                    for (int y = 0; y < H; y++) {
                        float kyy = kyf[y];
                        for (int x = 0; x < W; x++) {
                            float kxx = kxf[x];
                            float kp = kyy * st_ + kxx * ct;
                            float ko = -kyy * ct + kxx * st_;
                            float g = expf(-(kp - f0) * (kp - f0) * inv2sf - ko * ko * inv2ko);
                            float g0 = g0c * expf(-(kp * kp + ko * ko) * inv2sf);
                            float psi = (y == 0 && x == 0) ? 0.0f : ((g - g0) * inv_hw);
                            size_t i = (size_t)y * W + x;
                            FW[i].real = fz[i].real * psi;
                            FW[i].imag = fz[i].imag * psi;
                        }
                    }
                    vct_fft_c2c_2d(FW, H, W, 1);
                    #pragma omp parallel for schedule(static)
                    for (size_t i = 0; i < HW; i++) {
                        float re = FW[i].real, im = FW[i].imag;
                        s1[i] += sqrtf(re * re + im * im) * inv_nzo;
                    }
                }
            }
            for (size_t i = 0; i < HW; i++) s1_sq[i] = s1[i] * s1[i];
            gauss_small_2d(s1, s1_sm, tmp, H, W, env_sig);
            gauss_small_2d(s1_sq, s1_e, tmp, H, W, env_sig);
            for (size_t i = 0; i < HW; i++) {
                float sm_ = s1_sm[i] + 1e-6f;
                float diff = s1_e[i] - sm_ * sm_;
                o_s1[fi][i] = logf(sm_ / urms_sm[i] + 1e-6f);
                o_cv[fi][i] = sqrtf(diff > 0.0f ? diff : 0.0f) / sm_;
            }
        }
        free(FU); free(FW); free(kyf); free(kxf);
        free(s1); free(s1_sq); free(s1_sm); free(s1_e); free(urms_sm); free(tmp);
    }
    free(u);
    return 0;
}

VCT_API int vct_box3_smooth_f32(const float *in, float *out, int H, int W, float sigma) {
    if (!in || !out || H < 8 || W < 8) return -1;
    float *tmp = (float*)malloc((size_t)H * (size_t)W * sizeof(float));
    if (!tmp) return -2;
    box3_slice_f32(in, out, tmp, H, W, sigma);
    free(tmp);
    return 0;
}
