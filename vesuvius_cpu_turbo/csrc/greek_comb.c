/*
 * greek_comb.c — Periodic column and text-line comb detector.
 *
 * Evaluates orientation-steered projections and spectral comb power for
 * detecting faint periodic line/column structure against Gaussian noise.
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

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Iterative Hoare quickselect (float32, modifies array) */
static float qselect_f32(float *a, int n, int k) {
    int l = 0, r = n - 1;
    while (l < r) {
        int mid = l + ((r - l) >> 1);
        float pivot = a[mid];
        int i = l, j = r;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) {
                float t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
        }
        if (k <= j) r = j;
        else if (k >= i) l = i;
        else return a[k];
    }
    return a[k];
}

/* Iterative Hoare quickselect (double, modifies array) */
static double qselect_f64(double *a, int n, int k) {
    int l = 0, r = n - 1;
    while (l < r) {
        int mid = l + ((r - l) >> 1);
        double pivot = a[mid];
        int i = l, j = r;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) {
                double t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
        }
        if (k <= j) r = j;
        else if (k >= i) l = i;
        else return a[k];
    }
    return a[k];
}

static float median_f32_copy(const float *src, int n, float *tmp) {
    if (n <= 0) return 0.0f;
    memcpy(tmp, src, (size_t)n * sizeof(float));
    if (n & 1) return qselect_f32(tmp, n, n >> 1);
    float hi = qselect_f32(tmp, n, n >> 1);
    float lo = tmp[0];
    for (int i = 1; i < (n >> 1); i++) if (tmp[i] > lo) lo = tmp[i];
    return 0.5f * (lo + hi);
}

static double median_f64_copy(const double *src, int n, double *tmp) {
    if (n <= 0) return 0.0;
    memcpy(tmp, src, (size_t)n * sizeof(double));
    if (n & 1) return qselect_f64(tmp, n, n >> 1);
    double hi = qselect_f64(tmp, n, n >> 1);
    double lo = tmp[0];
    for (int i = 1; i < (n >> 1); i++) if (tmp[i] > lo) lo = tmp[i];
    return 0.5 * (lo + hi);
}

/* Reflect-padded separable 2D Gaussian blur (matches scipy.ndimage.gaussian_filter(mode='reflect')) */
static int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

static void gauss2d_f32(const float *in, float *out, float *tmp, int H, int W, float sigma) {
    if (sigma <= 0.05f) {
        memcpy(out, in, (size_t)H * (size_t)W * sizeof(float));
        return;
    }
    int rad = (int)ceilf(4.0f * sigma);
    if (rad > 64) rad = 64;
    int kw = 2 * rad + 1;
    float ker[129];
    float sum = 0.0f;
    float inv2s2 = 0.5f / (sigma * sigma);
    for (int k = -rad; k <= rad; k++) {
        float w = expf(-((float)(k * k)) * inv2s2);
        ker[k + rad] = w;
        sum += w;
    }
    float inv_sum = 1.0f / sum;
    for (int k = 0; k < kw; k++) ker[k] *= inv_sum;

    /* Horizontal */
    for (int y = 0; y < H; y++) {
        const float *row = in + (size_t)y * W;
        float *drow = tmp + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            float acc = 0.0f;
            if (x >= rad && x + rad < W) {
                const float *p = row + x - rad;
                for (int k = 0; k < kw; k++) acc += p[k] * ker[k];
            } else {
                for (int k = -rad; k <= rad; k++) acc += row[reflect_idx(x + k, W)] * ker[k + rad];
            }
            drow[x] = acc;
        }
    }
    /* Vertical */
    for (int y = 0; y < H; y++) {
        float *drow = out + (size_t)y * W;
        memset(drow, 0, (size_t)W * sizeof(float));
        for (int k = -rad; k <= rad; k++) {
            int yy = reflect_idx(y + k, H);
            float wk = ker[k + rad];
            const float *srow = tmp + (size_t)yy * W;
            for (int x = 0; x < W; x++) drow[x] += srow[x] * wk;
        }
    }
}

/* Exact Bessel-K1 threshold (computed in Python or passed in, plus C helper using asymptotic-accurate K1) */
static double bessel_k1_approx(double x) {
    /* High-accuracy Abramowitz-Stegun polynomial/asymptotic for x >= 2.0 (our range is x = 2*t^2 in [4, 72]) */
    if (x < 2.0) {
        double t = x / 3.75;
        double t2 = t * t;
        double i1 = x * (0.5 + t2 * (0.87890594 + t2 * (0.51498869 + t2 * (0.15084934 + t2 * (0.02658733 + t2 * (0.00301532 + t2 * 0.00032411))))));
        double y = 0.5 * x;
        double y2 = y * y;
        return (log(y) * i1) + (1.0 / x) * (1.0 + y2 * (0.15443144 + y2 * (-0.67278579 + y2 * (-0.18156897 + y2 * (-0.01919402 + y2 * (-0.00110404 - y2 * 0.00004686))))));
    }
    double u = 2.0 / x;
    double poly = 1.25331414 + u * (0.23498619 + u * (-0.03655620 + u * (0.01504268 + u * (-0.00780353 + u * (0.00325614 - u * 0.00068245)))));
    return (exp(-x) / sqrt(x)) * poly;
}

static double exact_bessel_k1_thr_c(double M_eff, double alpha_null, double safety) {
    double lo = 1.0, hi = 6.5;
    double target = alpha_null / (M_eff > 1.0 ? M_eff : 1.0);
    for (int it = 0; it < 44; it++) {
        double mid = 0.5 * (lo + hi);
        double x = 2.0 * mid * mid;
        double p_cell = 0.25 * x * bessel_k1_approx(x);
        if (p_cell > target) lo = mid;
        else hi = mid;
    }
    return hi * safety;
}

/* Outputs (10 floats/doubles):
 * out_stats[0] = z_joint
 * out_stats[1] = z_mean
 * out_stats[2] = z_mod
 * out_stats[3] = thr_joint
 * out_stats[4] = angle_deg
 * out_stats[5] = pitch_mm
 * out_stats[6] = cp_pm
 * out_stats[7] = cp_lr
 * out_stats[8] = stripe_rat
 * out_stats[9] = comb2
 */
VCT_API int vct_greek_column_comb_f32(
    const float *field_sq,  /* (L, L) float32 already resampled to eff_mm */
    int L,
    float eff_mm,
    float p_min_mm,
    float p_max_mm,
    int n_angles,
    float alpha_null,
    float safety_mult,
    double *out_stats
) {
    if (!field_sq || !out_stats || L < 32 || n_angles < 8 || n_angles > 180) return -1;
    const int N = L * L;
    float *tmp_a = (float *)malloc((size_t)N * sizeof(float));
    float *tmp_b = (float *)malloc((size_t)N * sizeof(float));
    float *wn = (float *)malloc((size_t)N * sizeof(float));
    float *whp = (float *)malloc((size_t)N * sizeof(float));
    float *wlo = (float *)malloc((size_t)N * sizeof(float));
    float *whi = (float *)malloc((size_t)N * sizeof(float));
    float *wst = (float *)malloc((size_t)N * sizeof(float));
    if (!tmp_a || !tmp_b || !wn || !whp || !wlo || !whi || !wst) {
        free(tmp_a); free(tmp_b); free(wn); free(whp); free(wlo); free(whi); free(wst);
        return -2;
    }

    /* 1. Robust median/MAD clamp [-5, +5] */
    float med = median_f32_copy(field_sq, N, tmp_a);
    for (int i = 0; i < N; i++) tmp_b[i] = fabsf(field_sq[i] - med);
    float mad = median_f32_copy(tmp_b, N, tmp_a) * 1.4826f + 1e-6f;
    float inv_mad = 1.0f / mad;
    for (int i = 0; i < N; i++) {
        float v = (field_sq[i] - med) * inv_mad;
        if (v < -5.0f) v = -5.0f;
        else if (v > 5.0f) v = 5.0f;
        wn[i] = v;
    }

    /* 2. High-pass (> 5.5 mm) & stroke bandpass (0.16.0.95 mm) */
    float sig_hp = 5.5f / eff_mm; if (sig_hp < 4.0f) sig_hp = 4.0f;
    float sig_lo = 0.16f / eff_mm; if (sig_lo < 0.55f) sig_lo = 0.55f;
    float sig_hi = 0.95f / eff_mm; if (sig_hi < 1.6f) sig_hi = 1.6f;
    gauss2d_f32(wn, tmp_b, tmp_a, L, L, sig_hp);
    for (int i = 0; i < N; i++) whp[i] = wn[i] - tmp_b[i];
    gauss2d_f32(whp, wlo, tmp_a, L, L, sig_lo);
    gauss2d_f32(whp, whi, tmp_a, L, L, sig_hi);
    for (int i = 0; i < N; i++) wst[i] = wlo[i] - whi[i];

    /* 3. Inscribed circular mask Radon dimensions */
    const float c = 0.5f * (float)(L - 1);
    const int R = (int)floorf(0.47f * (float)L);
    const int M = 2 * R + 1;
    int Nfft = 1;
    while (Nfft < 4 * M) Nfft <<= 1;
    const int K = Nfft / 2 + 1;

    float *han = (float *)malloc((size_t)M * sizeof(float));
    float *w_row = (float *)malloc((size_t)M * sizeof(float));
    float *w_L = (float *)malloc((size_t)M * sizeof(float));
    float *w_R = (float *)malloc((size_t)M * sizeof(float));
    unsigned char *valid_row = (unsigned char *)malloc((size_t)M);
    const float R2 = (float)(R * R) + 0.5f;
    for (int si = 0; si < M; si++) {
        float s = (float)(si - R);
        han[si] = (M > 1) ? (0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)si / (float)(M - 1))) : 1.0f;
        float wc_r = 0.0f, wl_r = 0.0f, wr_r = 0.0f;
        for (int ti = 0; ti < M; ti++) {
            float t = (float)(ti - R);
            if (s * s + t * t <= R2) {
                wc_r += 1.0f;
                if (t < 0.0f) wl_r += 1.0f;
                else if (t > 0.0f) wr_r += 1.0f;
            }
        }
        w_row[si] = (wc_r > 6.0f) ? wc_r : 6.0f;
        w_L[si] = (wl_r > 3.0f) ? wl_r : 3.0f;
        w_R[si] = (wr_r > 3.0f) ? wr_r : 3.0f;
        valid_row[si] = (w_row[si] > 0.35f * (float)M) ? 1 : 0;
    }

    /* 4. Allocate FFT buffers for (4 * n_angles) real 1D transforms of length Nfft */
    const int A = n_angles;
    float *prof_all = (float *)calloc((size_t)4 * A * Nfft, sizeof(float));
    /* layout: [0.A-1] = prof, [A.2A-1] = prof_L, [2A.3A-1] = prof_R, [3A.4A-1] = mod */
    float *stripe_rat = (float *)malloc((size_t)A * sizeof(float));
    if (!han || !w_row || !w_L || !w_R || !valid_row || !prof_all || !stripe_rat) {
        free(tmp_a); free(tmp_b); free(wn); free(whp); free(wlo); free(whi); free(wst);
        free(han); free(w_row); free(w_L); free(w_R); free(valid_row); free(prof_all); free(stripe_rat);
        return -3;
    }

    /* Precompute row half-extents for exact circle loop bounds */
    int *t_lim = (int *)malloc((size_t)M * sizeof(int));
    for (int si = 0; si < M; si++) {
        float s = (float)(si - R);
        float rem = R2 - s * s;
        t_lim[si] = (rem > 0.0f) ? (int)floorf(sqrtf(rem)) : -1;
    }

    #pragma omp parallel for schedule(static)
    for (int ai = 0; ai < A; ai++) {
        double th = M_PI * (double)ai / (double)A;
        float ct = (float)cos(th);
        float st = (float)sin(th);
        float p_loc[1024], pL_loc[1024], pR_loc[1024], m_loc[1024];
        float p_val[1024], m_val[1024], qtmp[1024];
        float s_row[1024];
        int nv = 0;
        double sum_p = 0.0, sum_p2 = 0.0, sum_av = 0.0;
        for (int si = 0; si < M; si++) {
            int tl = t_lim[si];
            if (tl < 0) {
                p_loc[si] = pL_loc[si] = pR_loc[si] = m_loc[si] = 0.0f;
                continue;
            }
            float s = (float)(si - R);
            float base_y = c + s * ct;
            float base_x = c + s * st;
            float sp = 0.0f, spL = 0.0f, spR = 0.0f, ss = 0.0f;
            int cnt = 0;
            for (int ti = -tl; ti <= tl; ti++) {
                float t = (float)ti;
                int yy = (int)floorf(base_y - t * st + 0.5f);
                int xx = (int)floorf(base_x + t * ct + 0.5f);
                if (yy < 0) yy = 0; else if (yy >= L) yy = L - 1;
                if (xx < 0) xx = 0; else if (xx >= L) xx = L - 1;
                int idx = yy * L + xx;
                float v = whp[idx];
                float vs = wst[idx];
                sp += v;
                if (ti < 0) spL += v;
                else if (ti > 0) spR += v;
                ss += vs;
                s_row[cnt++] = vs;
            }
            float wr = w_row[si];
            float p_i = sp / wr;
            float pL_i = spL / w_L[si];
            float pR_i = spR / w_R[si];
            float s_mean = ss / wr;
            float ab_s = 0.0f, sq_s = 0.0f;
            for (int j = 0; j < cnt; j++) {
                float dv = s_row[j] - s_mean;
                ab_s += fabsf(dv);
                sq_s += dv * dv;
            }
            float m_i = ab_s / wr;
            p_loc[si] = p_i; pL_loc[si] = pL_i; pR_loc[si] = pR_i; m_loc[si] = m_i;
            if (valid_row[si]) {
                p_val[nv] = p_i;
                m_val[nv] = m_i;
                nv++;
                sum_p += (double)p_i;
                sum_p2 += (double)p_i * (double)p_i;
                sum_av += (double)(sq_s / wr);
            }
        }
        float p_med = median_f32_copy(p_val, nv, qtmp);
        float m_med = median_f32_copy(m_val, nv, qtmp);
        double pm = (nv > 0) ? sum_p / (double)nv : 0.0;
        double pvar = (nv > 0) ? (sum_p2 / (double)nv - pm * pm) : 0.0;
        double avar = (nv > 0) ? (sum_av / (double)nv) + 1e-8 : 1e-8;
        stripe_rat[ai] = (float)(pvar / avar);

        float *op = prof_all + (size_t)ai * Nfft;
        float *opL = prof_all + (size_t)(A + ai) * Nfft;
        float *opR = prof_all + (size_t)(2 * A + ai) * Nfft;
        float *om = prof_all + (size_t)(3 * A + ai) * Nfft;
        for (int si = 0; si < M; si++) {
            float hw = han[si];
            op[si] = (p_loc[si] - p_med) * hw;
            opL[si] = (pL_loc[si] - p_med) * hw;
            opR[si] = (pR_loc[si] - p_med) * hw;
            om[si] = (m_loc[si] - m_med) * hw;
        }
    }
    free(t_lim);

    /* 5. Batched 1D real-to-complex FFT (oneMKL / FFTW3 / built-in portable backend) */
    const int n_batch = 4 * A;
    float *spec_c = (float *)malloc((size_t)n_batch * K * 2 * sizeof(float));
    int st = spec_c ? vct_fft_r2c_1d_batch(prof_all, spec_c, Nfft, n_batch) : -2;
    free(prof_all);
    if (st != 0 || !spec_c) {
        free(spec_c);
        free(tmp_a); free(tmp_b); free(wn); free(whp); free(wlo); free(whi); free(wst);
        free(han); free(w_row); free(w_L); free(w_R); free(valid_row); free(stripe_rat);
        return -4;
    }

    /* 6. Power spectra + exact rotation-marginalized null PSD + per-angle median filter (size=35) */
    double *Pp = (double *)malloc((size_t)A * K * sizeof(double));
    double *Pm = (double *)malloc((size_t)A * K * sizeof(double));
    double *bg_p = (double *)malloc((size_t)K * sizeof(double));
    double *bg_m = (double *)malloc((size_t)K * sizeof(double));
    double *bg_ps = (double *)malloc((size_t)K * sizeof(double));
    double *bg_ms = (double *)malloc((size_t)K * sizeof(double));
    for (int ai = 0; ai < A; ai++) {
        const float *fp = spec_c + (size_t)ai * K * 2;
        const float *fm = spec_c + (size_t)(3 * A + ai) * K * 2;
        double *dp = Pp + (size_t)ai * K;
        double *dm = Pm + (size_t)ai * K;
        for (int k = 0; k < K; k++) {
            double pr = fp[2 * k], pi = fp[2 * k + 1];
            double mr = fm[2 * k], mi = fm[2 * k + 1];
            dp[k] = pr * pr + pi * pi;
            dm[k] = mr * mr + mi * mi;
        }
    }

    const double inv_ln2 = 1.0 / log(2.0);
    double col_buf[256];
    double max_bgp = 0.0, max_bgm = 0.0;
    for (int k = 0; k < K; k++) {
        for (int ai = 0; ai < A; ai++) col_buf[ai] = Pp[(size_t)ai * K + k];
        double mp = median_f64_copy(col_buf, A, col_buf + A) * inv_ln2;
        bg_p[k] = mp; if (mp > max_bgp) max_bgp = mp;
        for (int ai = 0; ai < A; ai++) col_buf[ai] = Pm[(size_t)ai * K + k];
        double mm = median_f64_copy(col_buf, A, col_buf + A) * inv_ln2;
        bg_m[k] = mm; if (mm > max_bgm) max_bgm = mm;
    }
    double fl_p = 1e-8 * (max_bgp + 1e-12);
    double fl_m = 1e-8 * (max_bgm + 1e-12);
    for (int k = 0; k < K; k++) {
        double sp = 0.0, sm = 0.0;
        for (int d = -3; d <= 3; d++) {
            int kk = reflect_idx(k + d, K);
            sp += bg_p[kk];
            sm += bg_m[kk];
        }
        sp /= 7.0; sm /= 7.0;
        bg_ps[k] = (sp > fl_p) ? sp : fl_p;
        bg_ms[k] = (sm > fl_m) ? sm : fl_m;
    }

    /* Frequency band [f_lo, f_hi] */
    double f_lo = (double)eff_mm / (double)p_max_mm;
    double f_min2 = 1.8 / (double)M;
    if (f_min2 > f_lo) f_lo = f_min2;
    double f_hi = (double)eff_mm / (double)p_min_mm;
    if (f_hi > 0.42) f_hi = 0.42;

    int b_lo = -1, b_hi = -1;
    for (int k = 0; k < K; k++) {
        double f = (double)k / (double)Nfft;
        if (f >= f_lo && f <= f_hi) {
            if (b_lo < 0) b_lo = k;
            b_hi = k;
        }
    }
    int n_band = (b_lo >= 0) ? (b_hi - b_lo + 1) : 0;
    if (n_band < 4) {
        memset(out_stats, 0, 10 * sizeof(double));
        out_stats[3] = 4.5;
        free(spec_c); free(Pp); free(Pm); free(bg_p); free(bg_m); free(bg_ps); free(bg_ms);
        free(tmp_a); free(tmp_b); free(wn); free(whp); free(wlo); free(whi); free(wst);
        free(han); free(w_row); free(w_L); free(w_R); free(valid_row); free(stripe_rat);
        return 0;
    }

    /* Per-angle OpenMP parallel scan for best 3-lock geometric-mean score */
    double best_zj = 0.0, best_zm = 0.0, best_zmod = 0.0;
    double best_ang = 0.0, best_pitch = 0.0, best_cppm = 0.0, best_cplr = 0.0, best_sr = 0.0, best_c2 = 0.0;
    double *th_zj = (double *)calloc((size_t)A, sizeof(double));
    double *th_zm = (double *)calloc((size_t)A, sizeof(double));
    double *th_zmod = (double *)calloc((size_t)A, sizeof(double));
    double *th_pitch = (double *)calloc((size_t)A, sizeof(double));
    double *th_cppm = (double *)calloc((size_t)A, sizeof(double));
    double *th_cplr = (double *)calloc((size_t)A, sizeof(double));
    double *th_c2 = (double *)calloc((size_t)A, sizeof(double));
    /* Only compute median_filter on bins inside [b_lo.b_hi] and [2*b_lo.2*b_hi]. */
    int k2_hi = (2 * b_hi < K) ? (2 * b_hi) : (K - 1);
    #pragma omp parallel for schedule(static)
    for (int ai = 0; ai < A; ai++) {
        double win_buf[64];
        double *own_p_loc = (double *)malloc((size_t)K * sizeof(double));
        double *own_m_loc = (double *)malloc((size_t)K * sizeof(double));
        const double *dp = Pp + (size_t)ai * K;
        const double *dm = Pm + (size_t)ai * K;
        for (int k = b_lo; k <= k2_hi; k++) {
            for (int d = -17; d <= 17; d++) win_buf[d + 17] = dp[reflect_idx(k + d, K)];
            double op_k = qselect_f64(win_buf, 35, 17) * inv_ln2;
            own_p_loc[k] = (op_k > bg_ps[k]) ? op_k : bg_ps[k];
            if (k <= b_hi) {
                for (int d = -17; d <= 17; d++) win_buf[d + 17] = dm[reflect_idx(k + d, K)];
                double om_k = qselect_f64(win_buf, 35, 17) * inv_ln2;
                own_m_loc[k] = (om_k > bg_ms[k]) ? om_k : bg_ms[k];
            }
        }
        const float *fp = spec_c + (size_t)ai * K * 2;
        const float *fL = spec_c + (size_t)(A + ai) * K * 2;
        const float *fR = spec_c + (size_t)(2 * A + ai) * K * 2;
        const float *fm = spec_c + (size_t)(3 * A + ai) * K * 2;
        double sr = (double)stripe_rat[ai];
        double spen = (sr > 2.0) ? (2.0 / sr) : 1.0;
        double lzj = 0.0, lzm = 0.0, lzmod = 0.0, lpitch = 0.0, lcppm = 0.0, lcplr = 0.0, lc2 = 0.0;
        for (int k = b_lo; k <= b_hi; k++) {
            double fpr = fp[2 * k], fpi = fp[2 * k + 1];
            double flr = fL[2 * k], fli = fL[2 * k + 1];
            double frr = fR[2 * k], fri = fR[2 * k + 1];
            double fmr = fm[2 * k], fmi = fm[2 * k + 1];
            double ap = hypot(fpr, fpi);
            double am = hypot(fmr, fmi);
            double al = hypot(flr, fli);
            double ar = hypot(frr, fri);
            double zp1 = ap / (sqrt(own_p_loc[k]) + 1e-8);
            double zm1 = am / (sqrt(own_m_loc[k]) + 1e-8);
            double cp_pm = (fpr * fmr + fpi * fmi) / (ap * am + 1e-12);
            double cp_lr = (flr * frr + fli * fri) / (al * ar + 1e-12);
            double comb2 = 0.0;
            int k2 = 2 * k;
            if (k2 < K - 1) {
                double f2r = fp[2 * k2], f2i = fp[2 * k2 + 1];
                double a2 = hypot(f2r, f2i);
                double zp2 = a2 / (sqrt(own_p_loc[k2]) + 1e-8);
                double p2r = fpr * fpr - fpi * fpi;
                double p2i = 2.0 * fpr * fpi;
                double ph2 = (p2r * f2r + p2i * f2i) / (ap * ap * a2 + 1e-12);
                if (ph2 > 0.0) {
                    double cz = (zp2 < 5.0) ? zp2 : 5.0;
                    comb2 = ph2 * cz * 0.35;
                }
            }
            double gpm = (cp_pm > 0.0) ? cp_pm : 0.0;
            double glr = (cp_lr > 0.0) ? cp_lr : 0.0;
            double sgpm = sqrt(gpm);
            double sglr = sqrt(glr);
            double cap_p = 2.5 * zm1 + 1.5;
            double zp_eff = (zp1 < cap_p) ? zp1 : cap_p;
            double zj = (sqrt(zp_eff * zm1) + 0.4 * comb2 * sgpm) * sgpm * sglr * spen;
            double zmn = (zp1 + comb2) * sglr * spen;
            if (zj > lzj) {
                lzj = zj; lzm = zmn; lzmod = zm1;
                lpitch = (double)eff_mm * (double)Nfft / (double)k;
                lcppm = cp_pm; lcplr = cp_lr; lc2 = comb2;
            }
        }
        th_zj[ai] = lzj; th_zm[ai] = lzm; th_zmod[ai] = lzmod;
        th_pitch[ai] = lpitch; th_cppm[ai] = lcppm; th_cplr[ai] = lcplr; th_c2[ai] = lc2;
        free(own_p_loc); free(own_m_loc);
    }
    for (int ai = 0; ai < A; ai++) {
        if (th_zj[ai] > best_zj) {
            best_zj = th_zj[ai]; best_zm = th_zm[ai]; best_zmod = th_zmod[ai];
            best_ang = 180.0 * (double)ai / (double)A;
            best_pitch = th_pitch[ai]; best_cppm = th_cppm[ai]; best_cplr = th_cplr[ai];
            best_sr = (double)stripe_rat[ai]; best_c2 = th_c2[ai];
        }
    }
    free(th_zj); free(th_zm); free(th_zmod); free(th_pitch); free(th_cppm); free(th_cplr); free(th_c2);

    double M_eff = (double)A * ((double)n_band * 0.25);
    if (M_eff < 24.0) M_eff = 24.0;
    double thr_j = exact_bessel_k1_thr_c(M_eff, (double)alpha_null, (double)safety_mult);

    out_stats[0] = best_zj;
    out_stats[1] = best_zm;
    out_stats[2] = best_zmod;
    out_stats[3] = thr_j;
    out_stats[4] = best_ang;
    out_stats[5] = best_pitch;
    out_stats[6] = best_cppm;
    out_stats[7] = best_cplr;
    out_stats[8] = best_sr;
    out_stats[9] = best_c2;

    free(spec_c); free(Pp); free(Pm); free(bg_p); free(bg_m); free(bg_ps); free(bg_ms);
    free(tmp_a); free(tmp_b); free(wn); free(whp); free(wlo); free(whi); free(wst);
    free(han); free(w_row); free(w_L); free(w_R); free(valid_row); free(stripe_rat);
    return 0;
}
