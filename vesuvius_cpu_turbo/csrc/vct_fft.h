/*
 * vct_fft.h — Portable 3-backend single-precision FFT wrapper for vesuvius-cpu-turbo.
 *
 * Compile-time backend selection:
 *   - VCT_USE_MKL  : Intel oneMKL DFTI (fastest on x86-64 with oneAPI)
 *   - VCT_USE_FFTW : FFTW3 single-precision (-lfftw3f)
 *   - (default)    : Zero-dependency C99 + OpenMP Cooley-Tukey / Bluestein FFT
 */
#ifndef VCT_FFT_H
#define VCT_FFT_H

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    float real;
    float imag;
} vct_cpxf;

#ifndef VCT_FFT_PI
#define VCT_FFT_PI 3.14159265358979323846264338327950288
#endif

/* ============================================================================
 * Backend 1: Intel oneMKL DFTI
 * ============================================================================ */
#if defined(VCT_USE_MKL)

#include "mkl_dfti.h"

static inline int vct_fft_r2c_1d_batch(const float *in, float *out_ri, int N, int n_batch) {
    if (!in || !out_ri || N < 1 || n_batch < 1) return -1;
    const int K = N / 2 + 1;
    DFTI_DESCRIPTOR_HANDLE dh = NULL;
    MKL_LONG st = DftiCreateDescriptor(&dh, DFTI_SINGLE, DFTI_REAL, 1, (MKL_LONG)N);
    if (st == 0) st = DftiSetValue(dh, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
    if (st == 0) st = DftiSetValue(dh, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
    if (st == 0) st = DftiSetValue(dh, DFTI_NUMBER_OF_TRANSFORMS, (MKL_LONG)n_batch);
    if (st == 0) st = DftiSetValue(dh, DFTI_INPUT_DISTANCE, (MKL_LONG)N);
    if (st == 0) st = DftiSetValue(dh, DFTI_OUTPUT_DISTANCE, (MKL_LONG)K);
    if (st == 0) st = DftiCommitDescriptor(dh);
    if (st == 0) st = DftiComputeForward(dh, (float *)in, out_ri);
    if (dh) DftiFreeDescriptor(&dh);
    return (st == 0) ? 0 : -10;
}

static inline int vct_fft_r2c_3d(const float *in, float *out_ri, int D, int H, int W) {
    if (!in || !out_ri || D < 1 || H < 1 || W < 1) return -1;
    const int Wc = W / 2 + 1;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t HWC = (size_t)H * (size_t)Wc;
    MKL_LONG dims[3] = { (MKL_LONG)D, (MKL_LONG)H, (MKL_LONG)W };
    MKL_LONG rstr[4] = { 0, (MKL_LONG)HW, (MKL_LONG)W, 1 };
    MKL_LONG cstr[4] = { 0, (MKL_LONG)HWC, (MKL_LONG)Wc, 1 };
    DFTI_DESCRIPTOR_HANDLE dh = NULL;
    MKL_LONG st = DftiCreateDescriptor(&dh, DFTI_SINGLE, DFTI_REAL, 3, dims);
    if (st == 0) st = DftiSetValue(dh, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
    if (st == 0) st = DftiSetValue(dh, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
    if (st == 0) st = DftiSetValue(dh, DFTI_INPUT_STRIDES, rstr);
    if (st == 0) st = DftiSetValue(dh, DFTI_OUTPUT_STRIDES, cstr);
    if (st == 0) st = DftiCommitDescriptor(dh);
    if (st == 0) st = DftiComputeForward(dh, (float *)in, out_ri);
    if (dh) DftiFreeDescriptor(&dh);
    return (st == 0) ? 0 : -11;
}

static inline int vct_fft_c2r_3d(const float *in_ri, float *out, int D, int H, int W, float scale) {
    if (!in_ri || !out || D < 1 || H < 1 || W < 1) return -1;
    const int Wc = W / 2 + 1;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t HWC = (size_t)H * (size_t)Wc;
    MKL_LONG dims[3] = { (MKL_LONG)D, (MKL_LONG)H, (MKL_LONG)W };
    MKL_LONG cstr[4] = { 0, (MKL_LONG)HWC, (MKL_LONG)Wc, 1 };
    MKL_LONG rstr[4] = { 0, (MKL_LONG)HW, (MKL_LONG)W, 1 };
    DFTI_DESCRIPTOR_HANDLE dh = NULL;
    MKL_LONG st = DftiCreateDescriptor(&dh, DFTI_SINGLE, DFTI_REAL, 3, dims);
    if (st == 0) st = DftiSetValue(dh, DFTI_PLACEMENT, DFTI_NOT_INPLACE);
    if (st == 0) st = DftiSetValue(dh, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
    if (st == 0) st = DftiSetValue(dh, DFTI_INPUT_STRIDES, cstr);
    if (st == 0) st = DftiSetValue(dh, DFTI_OUTPUT_STRIDES, rstr);
    if (st == 0 && scale != 1.0f) st = DftiSetValue(dh, DFTI_BACKWARD_SCALE, scale);
    if (st == 0) st = DftiCommitDescriptor(dh);
    if (st == 0) st = DftiComputeBackward(dh, (float *)in_ri, out);
    if (dh) DftiFreeDescriptor(&dh);
    return (st == 0) ? 0 : -12;
}

static inline int vct_fft_c2c_2d(vct_cpxf *buf, int H, int W, int inverse) {
    if (!buf || H < 1 || W < 1) return -1;
    MKL_LONG d2[2] = { (MKL_LONG)H, (MKL_LONG)W };
    DFTI_DESCRIPTOR_HANDLE dh = NULL;
    MKL_LONG st = DftiCreateDescriptor(&dh, DFTI_SINGLE, DFTI_COMPLEX, 2, d2);
    if (st == 0) st = DftiCommitDescriptor(dh);
    if (st == 0) {
        st = inverse ? DftiComputeBackward(dh, buf) : DftiComputeForward(dh, buf);
    }
    if (dh) DftiFreeDescriptor(&dh);
    return (st == 0) ? 0 : -13;
}

/* ============================================================================
 * Backend 2: FFTW3 (single precision, -lfftw3f)
 * ============================================================================ */
#elif defined(VCT_USE_FFTW)

#include <fftw3.h>

static inline int vct_fft_r2c_1d_batch(const float *in, float *out_ri, int N, int n_batch) {
    if (!in || !out_ri || N < 1 || n_batch < 1) return -1;
    const int K = N / 2 + 1;
    const size_t total_in = (size_t)n_batch * (size_t)N;
    float *in_copy = (float *)malloc(total_in * sizeof(float));
    if (!in_copy) return -2;
    memcpy(in_copy, in, total_in * sizeof(float));
    int n_arr[1] = { N };
    fftwf_plan p = NULL;
    #pragma omp critical(vct_fftw_plan)
    {
        p = fftwf_plan_many_dft_r2c(
            1, n_arr, n_batch,
            in_copy, NULL, 1, N,
            (fftwf_complex *)out_ri, NULL, 1, K,
            FFTW_ESTIMATE
        );
    }
    if (!p) { free(in_copy); return -10; }
    fftwf_execute(p);
    #pragma omp critical(vct_fftw_plan)
    {
        fftwf_destroy_plan(p);
    }
    free(in_copy);
    return 0;
}

static inline int vct_fft_r2c_3d(const float *in, float *out_ri, int D, int H, int W) {
    if (!in || !out_ri || D < 1 || H < 1 || W < 1) return -1;
    const size_t n_in = (size_t)D * (size_t)H * (size_t)W;
    float *in_copy = (float *)malloc(n_in * sizeof(float));
    if (!in_copy) return -2;
    memcpy(in_copy, in, n_in * sizeof(float));
    fftwf_plan p = NULL;
    #pragma omp critical(vct_fftw_plan)
    {
        p = fftwf_plan_dft_r2c_3d(D, H, W, in_copy, (fftwf_complex *)out_ri, FFTW_ESTIMATE);
    }
    if (!p) { free(in_copy); return -11; }
    fftwf_execute(p);
    #pragma omp critical(vct_fftw_plan)
    {
        fftwf_destroy_plan(p);
    }
    free(in_copy);
    return 0;
}

static inline int vct_fft_c2r_3d(const float *in_ri, float *out, int D, int H, int W, float scale) {
    if (!in_ri || !out || D < 1 || H < 1 || W < 1) return -1;
    const int Wc = W / 2 + 1;
    const size_t n_c = (size_t)D * (size_t)H * (size_t)Wc;
    const size_t n_r = (size_t)D * (size_t)H * (size_t)W;
    fftwf_complex *c_copy = (fftwf_complex *)malloc(n_c * sizeof(fftwf_complex));
    if (!c_copy) return -2;
    memcpy(c_copy, in_ri, n_c * sizeof(fftwf_complex));
    fftwf_plan p = NULL;
    #pragma omp critical(vct_fftw_plan)
    {
        p = fftwf_plan_dft_c2r_3d(D, H, W, c_copy, out, FFTW_ESTIMATE);
    }
    if (!p) { free(c_copy); return -12; }
    fftwf_execute(p);
    #pragma omp critical(vct_fftw_plan)
    {
        fftwf_destroy_plan(p);
    }
    free(c_copy);
    if (scale != 1.0f) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_r; i++) out[i] *= scale;
    }
    return 0;
}

static inline int vct_fft_c2c_2d(vct_cpxf *buf, int H, int W, int inverse) {
    if (!buf || H < 1 || W < 1) return -1;
    const int sign = inverse ? FFTW_BACKWARD : FFTW_FORWARD;
    fftwf_plan p = NULL;
    #pragma omp critical(vct_fftw_plan)
    {
        p = fftwf_plan_dft_2d(H, W, (fftwf_complex *)buf, (fftwf_complex *)buf, sign, FFTW_ESTIMATE);
    }
    if (!p) return -13;
    fftwf_execute(p);
    #pragma omp critical(vct_fftw_plan)
    {
        fftwf_destroy_plan(p);
    }
    return 0;
}

/* ============================================================================
 * Backend 3: Zero-dependency portable C99 + OpenMP (Cooley-Tukey + Bluestein)
 * ============================================================================ */
#else

static inline int vct_fft__is_pow2(int n) {
    return n > 0 && ((n & (n - 1)) == 0);
}

static inline int vct_fft__next_pow2(int n) {
    int p = 1;
    while (p < n && p > 0) p <<= 1;
    return p;
}

static inline void vct_fft__radix2_d(double *re, double *im, int n, int inverse) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double sgn = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = sgn * (2.0 * VCT_FFT_PI / (double)len);
        const double wlr = cos(ang);
        const double wli = sin(ang);
        const int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; j++) {
                const int i0 = i + j;
                const int i1 = i0 + half;
                const double ur = re[i0], ui = im[i0];
                const double vr = re[i1] * wr - im[i1] * wi;
                const double vi = re[i1] * wi + im[i1] * wr;
                re[i0] = ur + vr;
                im[i0] = ui + vi;
                re[i1] = ur - vr;
                im[i1] = ui - vi;
                const double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

typedef struct {
    int n;
    int m;
    int is_p2;
    double *chirp_re;
    double *chirp_im;
    double *fb_re;
    double *fb_im;
} vct_fft_plan1d;

static inline int vct_fft__plan1d_init(vct_fft_plan1d *pl, int n) {
    memset(pl, 0, sizeof(*pl));
    pl->n = n;
    if (n <= 1) { pl->m = 1; pl->is_p2 = 1; return 0; }
    if (vct_fft__is_pow2(n)) {
        pl->m = n;
        pl->is_p2 = 1;
        return 0;
    }
    const int m = vct_fft__next_pow2(2 * n - 1);
    if (m <= 0) return -1;
    pl->m = m;
    pl->is_p2 = 0;
    pl->chirp_re = (double *)malloc((size_t)n * sizeof(double));
    pl->chirp_im = (double *)malloc((size_t)n * sizeof(double));
    pl->fb_re = (double *)calloc((size_t)m, sizeof(double));
    pl->fb_im = (double *)calloc((size_t)m, sizeof(double));
    if (!pl->chirp_re || !pl->chirp_im || !pl->fb_re || !pl->fb_im) {
        free(pl->chirp_re); free(pl->chirp_im); free(pl->fb_re); free(pl->fb_im);
        memset(pl, 0, sizeof(*pl));
        return -2;
    }
    for (int k = 0; k < n; k++) {
        const long long kk = (long long)k * (long long)k;
        const long long mod = kk % (2LL * (long long)n);
        const double ang = VCT_FFT_PI * (double)mod / (double)n;
        pl->chirp_re[k] = cos(ang);
        pl->chirp_im[k] = -sin(ang); /* forward chirp exp(-i*pi*k^2/n) */
    }
    pl->fb_re[0] = pl->chirp_re[0];
    pl->fb_im[0] = -pl->chirp_im[0]; /* b[k] = conj(chirp[k]) = exp(+i*pi*k^2/n) */
    for (int k = 1; k < n; k++) {
        const double cr = pl->chirp_re[k];
        const double ci = -pl->chirp_im[k];
        pl->fb_re[k] = cr;
        pl->fb_im[k] = ci;
        pl->fb_re[m - k] = cr;
        pl->fb_im[m - k] = ci;
    }
    vct_fft__radix2_d(pl->fb_re, pl->fb_im, m, 0);
    return 0;
}

static inline void vct_fft__plan1d_free(vct_fft_plan1d *pl) {
    free(pl->chirp_re);
    free(pl->chirp_im);
    free(pl->fb_re);
    free(pl->fb_im);
    memset(pl, 0, sizeof(*pl));
}

/* Executes forward (inverse=0) or unnormalized backward (inverse=1) 1D DFT.
 * `work_re`, `work_im` must each have length `pl->m`. */
static inline void vct_fft__exec1d(
    const vct_fft_plan1d *pl, double *re, double *im, int inverse,
    double *work_re, double *work_im
) {
    const int n = pl->n;
    if (n <= 1) return;
    if (pl->is_p2) {
        vct_fft__radix2_d(re, im, n, inverse);
        return;
    }
    const int m = pl->m;
    const double *cr = pl->chirp_re;
    const double *ci = pl->chirp_im;
    if (inverse) {
        /* Use IDFT(x) = conj(DFT(conj(x))) so a single precomputed chirp table suffices. */
        for (int k = 0; k < n; k++) {
            const double xr = re[k];
            const double xi = -im[k];
            work_re[k] = xr * cr[k] - xi * ci[k];
            work_im[k] = xr * ci[k] + xi * cr[k];
        }
    } else {
        for (int k = 0; k < n; k++) {
            const double xr = re[k];
            const double xi = im[k];
            work_re[k] = xr * cr[k] - xi * ci[k];
            work_im[k] = xr * ci[k] + xi * cr[k];
        }
    }
    memset(work_re + n, 0, (size_t)(m - n) * sizeof(double));
    memset(work_im + n, 0, (size_t)(m - n) * sizeof(double));
    vct_fft__radix2_d(work_re, work_im, m, 0);
    const double *fbr = pl->fb_re;
    const double *fbi = pl->fb_im;
    for (int k = 0; k < m; k++) {
        const double ar = work_re[k], ai = work_im[k];
        const double br = fbr[k], bi = fbi[k];
        work_re[k] = ar * br - ai * bi;
        work_im[k] = ar * bi + ai * br;
    }
    vct_fft__radix2_d(work_re, work_im, m, 1);
    const double inv_m = 1.0 / (double)m;
    if (inverse) {
        for (int k = 0; k < n; k++) {
            const double yr = (work_re[k] * cr[k] - work_im[k] * ci[k]) * inv_m;
            const double yi = (work_re[k] * ci[k] + work_im[k] * cr[k]) * inv_m;
            re[k] = yr;
            im[k] = -yi;
        }
    } else {
        for (int k = 0; k < n; k++) {
            re[k] = (work_re[k] * cr[k] - work_im[k] * ci[k]) * inv_m;
            im[k] = (work_re[k] * ci[k] + work_im[k] * cr[k]) * inv_m;
        }
    }
}

static inline int vct_fft_r2c_1d_batch(const float *in, float *out_ri, int N, int n_batch) {
    if (!in || !out_ri || N < 1 || n_batch < 1) return -1;
    const int K = N / 2 + 1;
    vct_fft_plan1d pl;
    if (vct_fft__plan1d_init(&pl, N) != 0) return -2;
    int rc = 0;
    #pragma omp parallel reduction(|:rc)
    {
        double *re = (double *)malloc((size_t)N * sizeof(double));
        double *im = (double *)malloc((size_t)N * sizeof(double));
        double *wr = pl.is_p2 ? NULL : (double *)malloc((size_t)pl.m * sizeof(double));
        double *wi = pl.is_p2 ? NULL : (double *)malloc((size_t)pl.m * sizeof(double));
        if (!re || !im || (!pl.is_p2 && (!wr || !wi))) {
            rc = 1;
        } else {
            #pragma omp for schedule(static)
            for (int b = 0; b < n_batch; b++) {
                const float *src = in + (size_t)b * (size_t)N;
                float *dst = out_ri + (size_t)b * (size_t)K * 2;
                for (int i = 0; i < N; i++) { re[i] = (double)src[i]; im[i] = 0.0; }
                vct_fft__exec1d(&pl, re, im, 0, wr, wi);
                for (int k = 0; k < K; k++) {
                    dst[2 * k] = (float)re[k];
                    dst[2 * k + 1] = (float)im[k];
                }
            }
        }
        free(re); free(im); free(wr); free(wi);
    }
    vct_fft__plan1d_free(&pl);
    return rc ? -3 : 0;
}

static inline int vct_fft_r2c_3d(const float *in, float *out_ri, int D, int H, int W) {
    if (!in || !out_ri || D < 1 || H < 1 || W < 1) return -1;
    const int Wc = W / 2 + 1;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t HWC = (size_t)H * (size_t)Wc;
    vct_fft_plan1d pl_w, pl_h, pl_d;
    if (vct_fft__plan1d_init(&pl_w, W) != 0) return -2;
    if (vct_fft__plan1d_init(&pl_h, H) != 0) { vct_fft__plan1d_free(&pl_w); return -2; }
    if (vct_fft__plan1d_init(&pl_d, D) != 0) {
        vct_fft__plan1d_free(&pl_w); vct_fft__plan1d_free(&pl_h); return -2;
    }

    int rc = 0;
    /* Pass 1: real 1D FFT along W, keeping [0 .. W/2] */
    #pragma omp parallel reduction(|:rc)
    {
        double *re = (double *)malloc((size_t)W * sizeof(double));
        double *im = (double *)malloc((size_t)W * sizeof(double));
        double *wr = pl_w.is_p2 ? NULL : (double *)malloc((size_t)pl_w.m * sizeof(double));
        double *wi = pl_w.is_p2 ? NULL : (double *)malloc((size_t)pl_w.m * sizeof(double));
        if (!re || !im || (!pl_w.is_p2 && (!wr || !wi))) {
            rc = 1;
        } else {
            #pragma omp for schedule(static)
            for (int z = 0; z < D; z++) {
                const float *in_z = in + (size_t)z * HW;
                float *out_z = out_ri + (size_t)z * HWC * 2;
                for (int y = 0; y < H; y++) {
                    const float *src = in_z + (size_t)y * (size_t)W;
                    float *dst = out_z + (size_t)y * (size_t)Wc * 2;
                    for (int x = 0; x < W; x++) { re[x] = (double)src[x]; im[x] = 0.0; }
                    vct_fft__exec1d(&pl_w, re, im, 0, wr, wi);
                    for (int kx = 0; kx < Wc; kx++) {
                        dst[2 * kx] = (float)re[kx];
                        dst[2 * kx + 1] = (float)im[kx];
                    }
                }
            }
        }
        free(re); free(im); free(wr); free(wi);
    }

    /* Pass 2: complex 1D FFT along H */
    if (!rc) {
        #pragma omp parallel reduction(|:rc)
        {
            double *re = (double *)malloc((size_t)H * sizeof(double));
            double *im = (double *)malloc((size_t)H * sizeof(double));
            double *wr = pl_h.is_p2 ? NULL : (double *)malloc((size_t)pl_h.m * sizeof(double));
            double *wi = pl_h.is_p2 ? NULL : (double *)malloc((size_t)pl_h.m * sizeof(double));
            if (!re || !im || (!pl_h.is_p2 && (!wr || !wi))) {
                rc = 1;
            } else {
                #pragma omp for schedule(static)
                for (int z = 0; z < D; z++) {
                    float *fp = out_ri + (size_t)z * HWC * 2;
                    for (int kx = 0; kx < Wc; kx++) {
                        for (int y = 0; y < H; y++) {
                            const size_t idx = ((size_t)y * (size_t)Wc + (size_t)kx) * 2;
                            re[y] = (double)fp[idx];
                            im[y] = (double)fp[idx + 1];
                        }
                        vct_fft__exec1d(&pl_h, re, im, 0, wr, wi);
                        for (int y = 0; y < H; y++) {
                            const size_t idx = ((size_t)y * (size_t)Wc + (size_t)kx) * 2;
                            fp[idx] = (float)re[y];
                            fp[idx + 1] = (float)im[y];
                        }
                    }
                }
            }
            free(re); free(im); free(wr); free(wi);
        }
    }

    /* Pass 3: complex 1D FFT along D */
    if (!rc) {
        #pragma omp parallel reduction(|:rc)
        {
            double *re = (double *)malloc((size_t)D * sizeof(double));
            double *im = (double *)malloc((size_t)D * sizeof(double));
            double *wr = pl_d.is_p2 ? NULL : (double *)malloc((size_t)pl_d.m * sizeof(double));
            double *wi = pl_d.is_p2 ? NULL : (double *)malloc((size_t)pl_d.m * sizeof(double));
            if (!re || !im || (!pl_d.is_p2 && (!wr || !wi))) {
                rc = 1;
            } else {
                #pragma omp for schedule(static)
                for (size_t i = 0; i < HWC; i++) {
                    for (int z = 0; z < D; z++) {
                        const size_t idx = ((size_t)z * HWC + i) * 2;
                        re[z] = (double)out_ri[idx];
                        im[z] = (double)out_ri[idx + 1];
                    }
                    vct_fft__exec1d(&pl_d, re, im, 0, wr, wi);
                    for (int z = 0; z < D; z++) {
                        const size_t idx = ((size_t)z * HWC + i) * 2;
                        out_ri[idx] = (float)re[z];
                        out_ri[idx + 1] = (float)im[z];
                    }
                }
            }
            free(re); free(im); free(wr); free(wi);
        }
    }

    vct_fft__plan1d_free(&pl_w);
    vct_fft__plan1d_free(&pl_h);
    vct_fft__plan1d_free(&pl_d);
    return rc ? -3 : 0;
}

static inline int vct_fft_c2r_3d(const float *in_ri, float *out, int D, int H, int W, float scale) {
    if (!in_ri || !out || D < 1 || H < 1 || W < 1) return -1;
    const int Wc = W / 2 + 1;
    const size_t HW = (size_t)H * (size_t)W;
    const size_t HWC = (size_t)H * (size_t)Wc;
    float *tmp = (float *)malloc((size_t)D * HWC * 2 * sizeof(float));
    if (!tmp) return -2;
    memcpy(tmp, in_ri, (size_t)D * HWC * 2 * sizeof(float));

    vct_fft_plan1d pl_w, pl_h, pl_d;
    if (vct_fft__plan1d_init(&pl_w, W) != 0) { free(tmp); return -2; }
    if (vct_fft__plan1d_init(&pl_h, H) != 0) { free(tmp); vct_fft__plan1d_free(&pl_w); return -2; }
    if (vct_fft__plan1d_init(&pl_d, D) != 0) {
        free(tmp); vct_fft__plan1d_free(&pl_w); vct_fft__plan1d_free(&pl_h); return -2;
    }

    int rc = 0;
    /* Pass 1: inverse complex 1D FFT along D */
    #pragma omp parallel reduction(|:rc)
    {
        double *re = (double *)malloc((size_t)D * sizeof(double));
        double *im = (double *)malloc((size_t)D * sizeof(double));
        double *wr = pl_d.is_p2 ? NULL : (double *)malloc((size_t)pl_d.m * sizeof(double));
        double *wi = pl_d.is_p2 ? NULL : (double *)malloc((size_t)pl_d.m * sizeof(double));
        if (!re || !im || (!pl_d.is_p2 && (!wr || !wi))) {
            rc = 1;
        } else {
            #pragma omp for schedule(static)
            for (size_t i = 0; i < HWC; i++) {
                for (int z = 0; z < D; z++) {
                    const size_t idx = ((size_t)z * HWC + i) * 2;
                    re[z] = (double)tmp[idx];
                    im[z] = (double)tmp[idx + 1];
                }
                vct_fft__exec1d(&pl_d, re, im, 1, wr, wi);
                for (int z = 0; z < D; z++) {
                    const size_t idx = ((size_t)z * HWC + i) * 2;
                    tmp[idx] = (float)re[z];
                    tmp[idx + 1] = (float)im[z];
                }
            }
        }
        free(re); free(im); free(wr); free(wi);
    }

    /* Pass 2: inverse complex 1D FFT along H */
    if (!rc) {
        #pragma omp parallel reduction(|:rc)
        {
            double *re = (double *)malloc((size_t)H * sizeof(double));
            double *im = (double *)malloc((size_t)H * sizeof(double));
            double *wr = pl_h.is_p2 ? NULL : (double *)malloc((size_t)pl_h.m * sizeof(double));
            double *wi = pl_h.is_p2 ? NULL : (double *)malloc((size_t)pl_h.m * sizeof(double));
            if (!re || !im || (!pl_h.is_p2 && (!wr || !wi))) {
                rc = 1;
            } else {
                #pragma omp for schedule(static)
                for (int z = 0; z < D; z++) {
                    float *fp = tmp + (size_t)z * HWC * 2;
                    for (int kx = 0; kx < Wc; kx++) {
                        for (int y = 0; y < H; y++) {
                            const size_t idx = ((size_t)y * (size_t)Wc + (size_t)kx) * 2;
                            re[y] = (double)fp[idx];
                            im[y] = (double)fp[idx + 1];
                        }
                        vct_fft__exec1d(&pl_h, re, im, 1, wr, wi);
                        for (int y = 0; y < H; y++) {
                            const size_t idx = ((size_t)y * (size_t)Wc + (size_t)kx) * 2;
                            fp[idx] = (float)re[y];
                            fp[idx + 1] = (float)im[y];
                        }
                    }
                }
            }
            free(re); free(im); free(wr); free(wi);
        }
    }

    /* Pass 3: expand Hermitian half-spectrum along W, inverse 1D FFT, scale to real */
    if (!rc) {
        const int sym_end = (W + 1) / 2;
        #pragma omp parallel reduction(|:rc)
        {
            double *re = (double *)malloc((size_t)W * sizeof(double));
            double *im = (double *)malloc((size_t)W * sizeof(double));
            double *wr = pl_w.is_p2 ? NULL : (double *)malloc((size_t)pl_w.m * sizeof(double));
            double *wi = pl_w.is_p2 ? NULL : (double *)malloc((size_t)pl_w.m * sizeof(double));
            if (!re || !im || (!pl_w.is_p2 && (!wr || !wi))) {
                rc = 1;
            } else {
                #pragma omp for schedule(static)
                for (int z = 0; z < D; z++) {
                    const float *in_z = tmp + (size_t)z * HWC * 2;
                    float *out_z = out + (size_t)z * HW;
                    for (int y = 0; y < H; y++) {
                        const float *src = in_z + (size_t)y * (size_t)Wc * 2;
                        float *dst = out_z + (size_t)y * (size_t)W;
                        for (int kx = 0; kx < Wc; kx++) {
                            re[kx] = (double)src[2 * kx];
                            im[kx] = (double)src[2 * kx + 1];
                        }
                        for (int kx = 1; kx < sym_end; kx++) {
                            re[W - kx] = re[kx];
                            im[W - kx] = -im[kx];
                        }
                        vct_fft__exec1d(&pl_w, re, im, 1, wr, wi);
                        for (int x = 0; x < W; x++) dst[x] = (float)(re[x] * (double)scale);
                    }
                }
            }
            free(re); free(im); free(wr); free(wi);
        }
    }

    free(tmp);
    vct_fft__plan1d_free(&pl_w);
    vct_fft__plan1d_free(&pl_h);
    vct_fft__plan1d_free(&pl_d);
    return rc ? -3 : 0;
}

static inline int vct_fft_c2c_2d(vct_cpxf *buf, int H, int W, int inverse) {
    if (!buf || H < 1 || W < 1) return -1;
    vct_fft_plan1d pl_w, pl_h;
    if (vct_fft__plan1d_init(&pl_w, W) != 0) return -2;
    if (vct_fft__plan1d_init(&pl_h, H) != 0) { vct_fft__plan1d_free(&pl_w); return -2; }

    int rc = 0;
    #pragma omp parallel reduction(|:rc)
    {
        double *re = (double *)malloc((size_t)W * sizeof(double));
        double *im = (double *)malloc((size_t)W * sizeof(double));
        double *wr = pl_w.is_p2 ? NULL : (double *)malloc((size_t)pl_w.m * sizeof(double));
        double *wi = pl_w.is_p2 ? NULL : (double *)malloc((size_t)pl_w.m * sizeof(double));
        if (!re || !im || (!pl_w.is_p2 && (!wr || !wi))) {
            rc = 1;
        } else {
            #pragma omp for schedule(static)
            for (int y = 0; y < H; y++) {
                vct_cpxf *row = buf + (size_t)y * (size_t)W;
                for (int x = 0; x < W; x++) { re[x] = (double)row[x].real; im[x] = (double)row[x].imag; }
                vct_fft__exec1d(&pl_w, re, im, inverse, wr, wi);
                for (int x = 0; x < W; x++) { row[x].real = (float)re[x]; row[x].imag = (float)im[x]; }
            }
        }
        free(re); free(im); free(wr); free(wi);
    }

    if (!rc) {
        #pragma omp parallel reduction(|:rc)
        {
            double *re = (double *)malloc((size_t)H * sizeof(double));
            double *im = (double *)malloc((size_t)H * sizeof(double));
            double *wr = pl_h.is_p2 ? NULL : (double *)malloc((size_t)pl_h.m * sizeof(double));
            double *wi = pl_h.is_p2 ? NULL : (double *)malloc((size_t)pl_h.m * sizeof(double));
            if (!re || !im || (!pl_h.is_p2 && (!wr || !wi))) {
                rc = 1;
            } else {
                #pragma omp for schedule(static)
                for (int x = 0; x < W; x++) {
                    for (int y = 0; y < H; y++) {
                        const vct_cpxf v = buf[(size_t)y * (size_t)W + (size_t)x];
                        re[y] = (double)v.real;
                        im[y] = (double)v.imag;
                    }
                    vct_fft__exec1d(&pl_h, re, im, inverse, wr, wi);
                    for (int y = 0; y < H; y++) {
                        buf[(size_t)y * (size_t)W + (size_t)x].real = (float)re[y];
                        buf[(size_t)y * (size_t)W + (size_t)x].imag = (float)im[y];
                    }
                }
            }
            free(re); free(im); free(wr); free(wi);
        }
    }

    vct_fft__plan1d_free(&pl_w);
    vct_fft__plan1d_free(&pl_h);
    return rc ? -3 : 0;
}

#endif /* backend selection */

#endif /* VCT_FFT_H */
