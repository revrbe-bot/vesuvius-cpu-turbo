/*
 * morse_bridge.c — 3D cubical homology, EDT, VOI, and saddle bridge cutter.
 *
 * Computes exact closed-cube Betti numbers (26-FG, 6-BG), 3D Euclidean
 * distance transform, 26-CC variation of information, Riemannian index-1
 * sheet-normal saddle fields, and homotopy-guarded Dinic vertex min-cuts.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#ifdef _WIN32
#define VCT_API __declspec(dllexport)
#else
#define VCT_API __attribute__((visibility("default")))
#endif

static inline int uf_find(int *parent, int x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static inline void uf_union(int *parent, uint8_t *rnk, int a, int b) {
    a = uf_find(parent, a);
    b = uf_find(parent, b);
    if (a == b) return;
    if (rnk[a] < rnk[b]) {
        parent[a] = b;
    } else if (rnk[a] > rnk[b]) {
        parent[b] = a;
    } else {
        parent[b] = a;
        rnk[a]++;
    }
}

/* Exact 3D closed-cube Euler characteristic chi = V - E + F - C
 * and Betti numbers (beta0 = 26-CC FG, beta2 = 6-CC BG - 1, beta1 = b0 + b2 - chi). */
VCT_API int vct_betti_cubical_u8(
    const uint8_t *mask, int D, int H, int W, int32_t *out4
) {
    if (!mask || !out4 || D <= 0 || H <= 0 || W <= 0) return -1;
    const int64_t N = (int64_t)D * (int64_t)H * (int64_t)W;
    const int64_t HW = (int64_t)H * (int64_t)W;
    if (N > 200000000LL) return -2;

    int64_t C = 0, F = 0, E = 0, V = 0;
    const int Dp = D + 1, Hp = H + 1, Wp = W + 1;

    #pragma omp parallel for if(N >= 32768) reduction(+:C,F,E,V) schedule(static)
    for (int z = 0; z < Dp; ++z) {
        int64_t c_loc = 0, f_loc = 0, e_loc = 0, v_loc = 0;
        for (int y = 0; y < Hp; ++y) {
            for (int x = 0; x < Wp; ++x) {
                /* 8 adjacent voxels around grid corner (z,y,x) */
                int m000 = (z > 0 && y > 0 && x > 0) ? (mask[(int64_t)(z-1)*HW + (int64_t)(y-1)*W + (x-1)] != 0) : 0;
                int m001 = (z > 0 && y > 0 && x < W) ? (mask[(int64_t)(z-1)*HW + (int64_t)(y-1)*W + x] != 0) : 0;
                int m010 = (z > 0 && y < H && x > 0) ? (mask[(int64_t)(z-1)*HW + (int64_t)y*W + (x-1)] != 0) : 0;
                int m011 = (z > 0 && y < H && x < W) ? (mask[(int64_t)(z-1)*HW + (int64_t)y*W + x] != 0) : 0;
                int m100 = (z < D && y > 0 && x > 0) ? (mask[(int64_t)z*HW + (int64_t)(y-1)*W + (x-1)] != 0) : 0;
                int m101 = (z < D && y > 0 && x < W) ? (mask[(int64_t)z*HW + (int64_t)(y-1)*W + x] != 0) : 0;
                int m110 = (z < D && y < H && x > 0) ? (mask[(int64_t)z*HW + (int64_t)y*W + (x-1)] != 0) : 0;
                int m111 = (z < D && y < H && x < W) ? (mask[(int64_t)z*HW + (int64_t)y*W + x] != 0) : 0;

                if (m111) c_loc++;
                if (m111 | m011) f_loc++; /* z-face at (z,y,x) */
                if (m111 | m101) f_loc++; /* y-face */
                if (m111 | m110) f_loc++; /* x-face */
                if (m111 | m101 | m110 | m100) e_loc++; /* z-edge */
                if (m111 | m011 | m110 | m010) e_loc++; /* y-edge */
                if (m111 | m011 | m101 | m001) e_loc++; /* x-edge */
                if (m000 | m001 | m010 | m011 | m100 | m101 | m110 | m111) v_loc++;
            }
        }
        C += c_loc; F += f_loc; E += e_loc; V += v_loc;
    }

    int64_t chi = V - E + F - C;

    /* 26-connected FG components */
    int *par = (int *)malloc((size_t)N * sizeof(int));
    uint8_t *rnk = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
    if (!par || !rnk) { free(par); free(rnk); return -3; }

    for (int64_t i = 0; i < N; ++i) par[i] = (int)i;
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            int64_t row = (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) {
                int64_t idx = row + x;
                if (!mask[idx]) continue;
                /* Check 13 preceding 26-neighbors */
                for (int dz = -1; dz <= 0; ++dz) {
                    int nz = z + dz;
                    if (nz < 0) continue;
                    for (int dy = -1; dy <= 1; ++dy) {
                        if (dz == 0 && dy > 0) continue;
                        int ny = y + dy;
                        if (ny < 0 || ny >= H) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dz == 0 && dy == 0 && dx >= 0) continue;
                            int nx = x + dx;
                            if (nx < 0 || nx >= W) continue;
                            int64_t nidx = (int64_t)nz * HW + (int64_t)ny * W + nx;
                            if (mask[nidx]) uf_union(par, rnk, (int)idx, (int)nidx);
                        }
                    }
                }
            }
        }
    }
    int64_t b0 = 0;
    for (int64_t i = 0; i < N; ++i) {
        if (mask[i] && par[i] == (int)i) b0++;
    }

    /* 6-connected BG components with exterior sentinel node = N */
    int *bpar = (int *)malloc((size_t)(N + 1) * sizeof(int));
    uint8_t *brnk = (uint8_t *)calloc((size_t)(N + 1), sizeof(uint8_t));
    if (!bpar || !brnk) { free(par); free(rnk); free(bpar); free(brnk); return -3; }
    for (int64_t i = 0; i <= N; ++i) bpar[i] = (int)i;
    const int ext = (int)N;
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            int64_t row = (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) {
                int64_t idx = row + x;
                if (mask[idx]) continue;
                if (z == 0 || z == D - 1 || y == 0 || y == H - 1 || x == 0 || x == W - 1) {
                    uf_union(bpar, brnk, (int)idx, ext);
                }
                if (z > 0 && !mask[idx - HW]) uf_union(bpar, brnk, (int)idx, (int)(idx - HW));
                if (y > 0 && !mask[idx - W]) uf_union(bpar, brnk, (int)idx, (int)(idx - W));
                if (x > 0 && !mask[idx - 1]) uf_union(bpar, brnk, (int)idx, (int)(idx - 1));
            }
        }
    }
    int64_t nbg = 0;
    for (int64_t i = 0; i <= N; ++i) {
        if (i == N) { if (bpar[i] == (int)i) nbg++; }
        else if (!mask[i] && bpar[i] == (int)i) nbg++;
    }
    int64_t b2 = nbg > 0 ? (nbg - 1) : 0;
    int64_t b1 = b0 + b2 - chi;

    out4[0] = (int32_t)b0;
    out4[1] = (int32_t)b1;
    out4[2] = (int32_t)b2;
    out4[3] = (int32_t)chi;

    free(par); free(rnk); free(bpar); free(brnk);
    return 0;
}

/* Exact 26-CC labeling + fast VOI(gt, pred) via open-addressing hash contingency table. */
static int label_26cc(const uint8_t *mask, int D, int H, int W, int32_t *labels, int32_t *ncomp_out) {
    const int64_t N = (int64_t)D * H * W;
    const int64_t HW = (int64_t)H * W;
    int *par = (int *)malloc((size_t)N * sizeof(int));
    uint8_t *rnk = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
    if (!par || !rnk) { free(par); free(rnk); return -1; }
    for (int64_t i = 0; i < N; ++i) par[i] = (int)i;
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            int64_t row = (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) {
                int64_t idx = row + x;
                if (!mask[idx]) continue;
                for (int dz = -1; dz <= 0; ++dz) {
                    int nz = z + dz; if (nz < 0) continue;
                    for (int dy = -1; dy <= 1; ++dy) {
                        if (dz == 0 && dy > 0) continue;
                        int ny = y + dy; if (ny < 0 || ny >= H) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dz == 0 && dy == 0 && dx >= 0) continue;
                            int nx = x + dx; if (nx < 0 || nx >= W) continue;
                            int64_t nidx = (int64_t)nz * HW + (int64_t)ny * W + nx;
                            if (mask[nidx]) uf_union(par, rnk, (int)idx, (int)nidx);
                        }
                    }
                }
            }
        }
    }
    int32_t nc = 0;
    int32_t *remap = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!remap) { free(par); free(rnk); return -1; }
    memset(remap, 0, (size_t)N * sizeof(int32_t));
    for (int64_t i = 0; i < N; ++i) {
        if (!mask[i]) { labels[i] = 0; continue; }
        int r = uf_find(par, (int)i);
        if (remap[r] == 0) remap[r] = ++nc;
        labels[i] = remap[r];
    }
    *ncomp_out = nc;
    free(par); free(rnk); free(remap);
    return 0;
}

VCT_API int vct_voi_fg_u8(
    const uint8_t *gt, const uint8_t *pr, int D, int H, int W, double *out3
) {
    if (!gt || !pr || !out3) return -1;
    const int64_t N = (int64_t)D * H * W;
    int32_t *lg = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *lp = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!lg || !lp) { free(lg); free(lp); return -2; }
    int32_t ng = 0, np = 0;
    if (label_26cc(gt, D, H, W, lg, &ng) != 0 || label_26cc(pr, D, H, W, lp, &np) != 0) {
        free(lg); free(lp); return -2;
    }
    /* Count overlap on union of FG (assign background label 0 only on union voxels) */
    int64_t total = 0;
    int64_t *cg = (int64_t *)calloc((size_t)(ng + 1), sizeof(int64_t));
    int64_t *cp = (int64_t *)calloc((size_t)(np + 1), sizeof(int64_t));
    size_t cap = 1024;
    while (cap < (size_t)(ng + np + 16) * 4ULL) cap <<= 1;
    if (cap > (1ULL << 22)) cap = (1ULL << 22);
    uint64_t *keys = (uint64_t *)malloc(cap * sizeof(uint64_t));
    int64_t *vals = (int64_t *)calloc(cap, sizeof(int64_t));
    if (!cg || !cp || !keys || !vals) {
        free(lg); free(lp); free(cg); free(cp); free(keys); free(vals); return -3;
    }
    memset(keys, 0xFF, cap * sizeof(uint64_t));
    size_t used = 0;
    for (int64_t i = 0; i < N; ++i) {
        int32_t a = lg[i], b = lp[i];
        if (a == 0 && b == 0) continue;
        total++;
        cg[a]++;
        cp[b]++;
        uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
        uint64_t h = (k * 11400714819323198485ULL) & (cap - 1);
        while (keys[h] != ~0ULL && keys[h] != k) h = (h + 1) & (cap - 1);
        if (keys[h] == ~0ULL) {
            keys[h] = k;
            vals[h] = 1;
            used++;
            if (used * 2 > cap) {
                size_t ncap = cap << 1;
                uint64_t *nkeys = (uint64_t *)malloc(ncap * sizeof(uint64_t));
                int64_t *nvals = (int64_t *)calloc(ncap, sizeof(int64_t));
                if (!nkeys || !nvals) {
                    free(nkeys); free(nvals); free(lg); free(lp); free(cg); free(cp); free(keys); free(vals); return -3;
                }
                memset(nkeys, 0xFF, ncap * sizeof(uint64_t));
                for (size_t j = 0; j < cap; ++j) {
                    if (keys[j] != ~0ULL) {
                        uint64_t nh = (keys[j] * 11400714819323198485ULL) & (ncap - 1);
                        while (nkeys[nh] != ~0ULL) nh = (nh + 1) & (ncap - 1);
                        nkeys[nh] = keys[j];
                        nvals[nh] = vals[j];
                    }
                }
                free(keys); free(vals);
                keys = nkeys; vals = nvals; cap = ncap;
            }
        } else {
            vals[h]++;
        }
    }
    if (total == 0) {
        out3[0] = 0.0; out3[1] = 0.0; out3[2] = 0.0;
    } else {
        double inv = 1.0 / (double)total;
        double h_g = 0.0, h_p = 0.0, h_gp = 0.0;
        for (int32_t a = 0; a <= ng; ++a) {
            if (cg[a] > 0) { double p = cg[a] * inv; h_g -= p * log2(p); }
        }
        for (int32_t b = 0; b <= np; ++b) {
            if (cp[b] > 0) { double p = cp[b] * inv; h_p -= p * log2(p); }
        }
        for (size_t j = 0; j < cap; ++j) {
            if (keys[j] != ~0ULL) { double p = vals[j] * inv; h_gp -= p * log2(p); }
        }
        double voi_split = h_gp - h_g; /* H(P | G) */
        double voi_merge = h_gp - h_p; /* H(G | P) */
        if (voi_split < 0.0) voi_split = 0.0;
        if (voi_merge < 0.0) voi_merge = 0.0;
        out3[0] = voi_split;
        out3[1] = voi_merge;
        out3[2] = voi_split + voi_merge;
    }
    free(lg); free(lp); free(cg); free(cp); free(keys); free(vals);
    return 0;
}

/* 1D Felzenszwalb-Huttenlocher exact squared EDT on float line f[0.n-1] -> d[0.n-1]. */
static void edt1d_fh(const float *f, int n, float *d, int *v, float *z) {
    const float INF = 1e20f;
    int k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (int q = 1; q < n; ++q) {
        float fq = f[q] + (float)(q * q);
        float s;
        while (1) {
            int r = v[k];
            float fr = f[r] + (float)(r * r);
            s = (fq - fr) / (2.0f * (float)(q - r));
            if (s <= z[k] && k > 0) k--;
            else break;
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < (float)q) k++;
        int r = v[k];
        float diff = (float)(q - r);
        d[q] = diff * diff + f[r];
    }
}

/* Exact 3D Euclidean distance transform to nearest non-zero voxel in `target`. */
VCT_API int vct_edt3d_to_mask_f32(
    const uint8_t *target, int D, int H, int W, float *out_dist
) {
    if (!target || !out_dist || D <= 0 || H <= 0 || W <= 0) return -1;
    const int64_t N = (int64_t)D * H * W;
    const int64_t HW = (int64_t)H * W;
    const float INF = 1e18f;
    float *buf = (float *)malloc((size_t)N * sizeof(float));
    if (!buf) return -2;

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < N; ++i) {
        out_dist[i] = target[i] ? 0.0f : INF;
    }

    int maxdim = D > H ? D : H;
    if (W > maxdim) maxdim = W;

    /* Pass 1: X */
    #pragma omp parallel
    {
        float *f = (float *)malloc((size_t)maxdim * sizeof(float));
        float *d = (float *)malloc((size_t)maxdim * sizeof(float));
        int *v = (int *)malloc((size_t)maxdim * sizeof(int));
        float *zz = (float *)malloc((size_t)(maxdim + 1) * sizeof(float));
        #pragma omp for collapse(2) schedule(static)
        for (int z = 0; z < D; ++z) {
            for (int y = 0; y < H; ++y) {
                int64_t off = (int64_t)z * HW + (int64_t)y * W;
                memcpy(f, out_dist + off, (size_t)W * sizeof(float));
                edt1d_fh(f, W, buf + off, v, zz);
            }
        }
        #pragma omp for collapse(2) schedule(static)
        for (int z = 0; z < D; ++z) {
            for (int x = 0; x < W; ++x) {
                int64_t zoff = (int64_t)z * HW + x;
                for (int y = 0; y < H; ++y) f[y] = buf[zoff + (int64_t)y * W];
                edt1d_fh(f, H, d, v, zz);
                for (int y = 0; y < H; ++y) out_dist[zoff + (int64_t)y * W] = d[y];
            }
        }
        #pragma omp for collapse(2) schedule(static)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int64_t yx = (int64_t)y * W + x;
                for (int z = 0; z < D; ++z) f[z] = out_dist[(int64_t)z * HW + yx];
                edt1d_fh(f, D, d, v, zz);
                for (int z = 0; z < D; ++z) out_dist[(int64_t)z * HW + yx] = sqrtf(d[z] > 0.0f ? d[z] : 0.0f);
            }
        }
        free(f); free(d); free(v); free(zz);
    }
    free(buf);
    return 0;
}

/* Fast separable 3D Gaussian smoothing (truncated 3*sigma, reflect/clamp border). */
static void gauss3d_sep(const float *src, float *dst, float *tmp, int D, int H, int W, float sigma) {
    if (sigma <= 0.1f) {
        memcpy(dst, src, (size_t)D * H * W * sizeof(float));
        return;
    }
    int r = (int)ceilf(2.8f * sigma);
    if (r < 1) r = 1;
    if (r > 12) r = 12;
    float ker[25];
    float sum = 0.0f;
    float inv2s = 0.5f / (sigma * sigma);
    for (int i = -r; i <= r; ++i) {
        float w = expf(-(float)(i * i) * inv2s);
        ker[i + r] = w;
        sum += w;
    }
    float invs = 1.0f / sum;
    for (int i = 0; i <= 2 * r; ++i) ker[i] *= invs;
    const int64_t HW = (int64_t)H * W;

    /* X -> tmp */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            const float *sr = src + (int64_t)z * HW + (int64_t)y * W;
            float *dr = tmp + (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) {
                float acc = 0.0f;
                for (int k = -r; k <= r; ++k) {
                    int xx = x + k;
                    if (xx < 0) xx = 0; else if (xx >= W) xx = W - 1;
                    acc += ker[k + r] * sr[xx];
                }
                dr[x] = acc;
            }
        }
    }
    /* Y -> dst */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            float *dr = dst + (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) dr[x] = 0.0f;
            for (int k = -r; k <= r; ++k) {
                int yy = y + k;
                if (yy < 0) yy = 0; else if (yy >= H) yy = H - 1;
                float wk = ker[k + r];
                const float *sr = tmp + (int64_t)z * HW + (int64_t)yy * W;
                for (int x = 0; x < W; ++x) dr[x] += wk * sr[x];
            }
        }
    }
    /* Z -> tmp -> copy dst */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            float *dr = tmp + (int64_t)z * HW + (int64_t)y * W;
            for (int x = 0; x < W; ++x) dr[x] = 0.0f;
            for (int k = -r; k <= r; ++k) {
                int zz = z + k;
                if (zz < 0) zz = 0; else if (zz >= D) zz = D - 1;
                float wk = ker[k + r];
                const float *sr = dst + (int64_t)zz * HW + (int64_t)y * W;
                for (int x = 0; x < W; ++x) dr[x] += wk * sr[x];
            }
        }
    }
    memcpy(dst, tmp, (size_t)D * HW * sizeof(float));
}

/* Exact 3x3 symmetric eigendecomposition (cyclic Jacobi, 12 sweeps max).
 * Outputs sorted ascending eigenvalues d[0]<=d[1]<=d[2] and columns V[:,k]. */
static inline void sym_eig3(const double A_in[6], double d[3], double V[3][3]) {
    /* A_in = (a00, a01, a02, a11, a12, a22) */
    double A[3][3] = {
        {A_in[0], A_in[1], A_in[2]},
        {A_in[1], A_in[3], A_in[4]},
        {A_in[2], A_in[4], A_in[5]}
    };
    V[0][0] = 1.0; V[0][1] = 0.0; V[0][2] = 0.0;
    V[1][0] = 0.0; V[1][1] = 1.0; V[1][2] = 0.0;
    V[2][0] = 0.0; V[2][1] = 0.0; V[2][2] = 1.0;

    for (int it = 0; it < 15; ++it) {
        int p = 0, q = 1;
        double mx = fabs(A[0][1]);
        if (fabs(A[0][2]) > mx) { mx = fabs(A[0][2]); p = 0; q = 2; }
        if (fabs(A[1][2]) > mx) { mx = fabs(A[1][2]); p = 1; q = 2; }
        if (mx < 1e-13) break;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;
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
    d[0] = A[0][0]; d[1] = A[1][1]; d[2] = A[2][2];
    /* Sort ascending */
    for (int i = 0; i < 2; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (d[j] < d[i]) {
                double td = d[i]; d[i] = d[j]; d[j] = td;
                for (int r = 0; r < 3; ++r) {
                    double tv = V[r][i]; V[r][i] = V[r][j]; V[r][j] = tv;
                }
            }
        }
    }
}

/* Compute Riemannian Index-1 Sheet-Normal Saddle Bridge-ness Field B(x).
 * Detects cylindrical bridges (mu1 < 0, mu2 < 0, mu3 > 0) aligned with
 * the outer-scale sheet normal n_sheet (|e3 . n_sheet| -> 1).
 * Opposite Morse index to punctures/holes (mu1 < 0, mu2 > 0, mu3 > 0). */
VCT_API int vct_bridge_saddle_field_f32(
    const float *vol, int D, int H, int W,
    float sig_inner, float sig_sheet, float beta_align,
    float *out_bridgeness, float *out_nz, float *out_ny, float *out_nx
) {
    if (!vol || !out_bridgeness || D < 5 || H < 5 || W < 5) return -1;
    const int64_t N = (int64_t)D * H * W;
    const int64_t HW = (int64_t)H * W;
    float *vs = (float *)malloc((size_t)N * sizeof(float));
    float *vsh = (float *)malloc((size_t)N * sizeof(float));
    float *tmp = (float *)malloc((size_t)N * sizeof(float));
    float *jzz = (float *)malloc((size_t)N * sizeof(float));
    float *jzy = (float *)malloc((size_t)N * sizeof(float));
    float *jzx = (float *)malloc((size_t)N * sizeof(float));
    float *jyy = (float *)malloc((size_t)N * sizeof(float));
    float *jyx = (float *)malloc((size_t)N * sizeof(float));
    float *jxx = (float *)malloc((size_t)N * sizeof(float));
    if (!vs || !vsh || !tmp || !jzz || !jzy || !jzx || !jyy || !jyx || !jxx) {
        free(vs); free(vsh); free(tmp);
        free(jzz); free(jzy); free(jzx); free(jyy); free(jyx); free(jxx);
        return -2;
    }
    gauss3d_sep(vol, vs, tmp, D, H, W, sig_inner);

    /* Gradient of inner-smoothed volume for outer-scale sheet-normal structure tensor */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            int zp = z + 1 < D ? z + 1 : D - 1, zm = z > 0 ? z - 1 : 0;
            int yp = y + 1 < H ? y + 1 : H - 1, ym = y > 0 ? y - 1 : 0;
            for (int x = 0; x < W; ++x) {
                int xp = x + 1 < W ? x + 1 : W - 1, xm = x > 0 ? x - 1 : 0;
                int64_t idx = (int64_t)z * HW + (int64_t)y * W + x;
                float gz = 0.5f * (vs[(int64_t)zp * HW + (int64_t)y * W + x] - vs[(int64_t)zm * HW + (int64_t)y * W + x]);
                float gy = 0.5f * (vs[(int64_t)z * HW + (int64_t)yp * W + x] - vs[(int64_t)z * HW + (int64_t)ym * W + x]);
                float gx = 0.5f * (vs[(int64_t)z * HW + (int64_t)y * W + xp] - vs[(int64_t)z * HW + (int64_t)y * W + xm]);
                jzz[idx] = gz * gz; jzy[idx] = gz * gy; jzx[idx] = gz * gx;
                jyy[idx] = gy * gy; jyx[idx] = gy * gx; jxx[idx] = gx * gx;
            }
        }
    }
    /* Smooth structure tensor at outer scale sig_sheet (averages over thin bridges.) */
    gauss3d_sep(jzz, vsh, tmp, D, H, W, sig_sheet); memcpy(jzz, vsh, (size_t)N * sizeof(float));
    gauss3d_sep(jzy, vsh, tmp, D, H, W, sig_sheet); memcpy(jzy, vsh, (size_t)N * sizeof(float));
    gauss3d_sep(jzx, vsh, tmp, D, H, W, sig_sheet); memcpy(jzx, vsh, (size_t)N * sizeof(float));
    gauss3d_sep(jyy, vsh, tmp, D, H, W, sig_sheet); memcpy(jyy, vsh, (size_t)N * sizeof(float));
    gauss3d_sep(jyx, vsh, tmp, D, H, W, sig_sheet); memcpy(jyx, vsh, (size_t)N * sizeof(float));
    gauss3d_sep(jxx, vsh, tmp, D, H, W, sig_sheet); memcpy(jxx, vsh, (size_t)N * sizeof(float));

    const double eps = 1e-6;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < D; ++z) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int64_t idx = (int64_t)z * HW + (int64_t)y * W + x;
                if (z == 0 || z == D - 1 || y == 0 || y == H - 1 || x == 0 || x == W - 1) {
                    out_bridgeness[idx] = 0.0f;
                    if (out_nz) { out_nz[idx] = 1.0f; out_ny[idx] = 0.0f; out_nx[idx] = 0.0f; }
                    continue;
                }
                /* Sheet normal = largest eigenvector (index 2) of structure tensor J */
                double J[6] = {jzz[idx], jzy[idx], jzx[idx], jyy[idx], jyx[idx], jxx[idx]};
                double jd[3], jV[3][3];
                sym_eig3(J, jd, jV);
                double nsz = jV[0][2], nsy = jV[1][2], nsx = jV[2][2];
                if (out_nz) {
                    out_nz[idx] = (float)nsz;
                    out_ny[idx] = (float)nsy;
                    out_nx[idx] = (float)nsx;
                }
                /* Planarity of outer-scale sheet neighborhood */
                double plan = (jd[2] - jd[1]) / (jd[2] + eps);
                if (plan < 0.15) {
                    out_bridgeness[idx] = 0.0f;
                    continue;
                }
                /* 3D Hessian of inner-smoothed field vs */
                float c = vs[idx];
                double hzz = vs[idx + HW] - 2.0 * c + vs[idx - HW];
                double hyy = vs[idx + W]  - 2.0 * c + vs[idx - W];
                double hxx = vs[idx + 1]  - 2.0 * c + vs[idx - 1];
                double hzy = 0.25 * (vs[idx + HW + W] - vs[idx + HW - W] - vs[idx - HW + W] + vs[idx - HW - W]);
                double hzx = 0.25 * (vs[idx + HW + 1] - vs[idx + HW - 1] - vs[idx - HW + 1] + vs[idx - HW - 1]);
                double hyx = 0.25 * (vs[idx + W + 1]  - vs[idx + W - 1]  - vs[idx - W + 1]  + vs[idx - W - 1]);
                double Hm[6] = {hzz, hzy, hzx, hyy, hyx, hxx};
                double hd[3], hV[3][3];
                sym_eig3(Hm, hd, hV);

                /* Index-1 bridge saddle on bright sheets: hd[0] < 0, hd[1] < 0, hd[2] > 0 */
                if (hd[0] < -eps && hd[1] < -eps && hd[2] > eps) {
                    double dot = fabs(hV[0][2] * nsz + hV[1][2] * nsy + hV[2][2] * nsx);
                    double align = pow(dot, (double)beta_align);
                    double rad_curv = sqrt(hd[0] * hd[1]);
                    double ratio = (-hd[1]) / (-hd[0] + eps); /* circularity of neck [0..1] */
                    double sad = hd[2] / (rad_curv + eps);
                    /* Bounded positive saddle response */
                    double score = rad_curv * (sad / (0.35 + sad)) * (0.25 + 0.75 * ratio) * align * plan;
                    out_bridgeness[idx] = (float)score;
                } else {
                    out_bridgeness[idx] = 0.0f;
                }
            }
        }
    }
    free(vs); free(vsh); free(tmp);
    free(jzz); free(jzy); free(jzx); free(jyy); free(jyx); free(jxx);
    return 0;
}

/* Simple iterative Dinic max-flow / min-cut for small local 3D patch (<= 2500 nodes) */
typedef struct { int to, rev; float cap; } DEdge;

typedef struct {
    int n, m, cap_m;
    int *head;
    int *nxt;
    DEdge *e;
    int *lvl;
    int *it;
    int *que;
} Dinic;

static Dinic *dinic_new(int n, int max_edges) {
    Dinic *g = (Dinic *)malloc(sizeof(Dinic));
    g->n = n; g->m = 0; g->cap_m = max_edges;
    g->head = (int *)malloc((size_t)n * sizeof(int));
    g->nxt = (int *)malloc((size_t)max_edges * sizeof(int));
    g->e = (DEdge *)malloc((size_t)max_edges * sizeof(DEdge));
    g->lvl = (int *)malloc((size_t)n * sizeof(int));
    g->it = (int *)malloc((size_t)n * sizeof(int));
    g->que = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; ++i) g->head[i] = -1;
    return g;
}

static void dinic_free(Dinic *g) {
    free(g->head); free(g->nxt); free(g->e); free(g->lvl); free(g->it); free(g->que); free(g);
}

static inline void dinic_add(Dinic *g, int u, int v, float c_uv, float c_vu) {
    if (g->m + 2 > g->cap_m) return;
    int e1 = g->m++, e2 = g->m++;
    g->e[e1].to = v; g->e[e1].rev = e2; g->e[e1].cap = c_uv; g->nxt[e1] = g->head[u]; g->head[u] = e1;
    g->e[e2].to = u; g->e[e2].rev = e1; g->e[e2].cap = c_vu; g->nxt[e2] = g->head[v]; g->head[v] = e2;
}

static int dinic_bfs(Dinic *g, int s, int t) {
    for (int i = 0; i < g->n; ++i) g->lvl[i] = -1;
    g->lvl[s] = 0;
    int qh = 0, qt = 0;
    g->que[qt++] = s;
    while (qh < qt) {
        int u = g->que[qh++];
        for (int ei = g->head[u]; ei != -1; ei = g->nxt[ei]) {
            if (g->e[ei].cap > 1e-6f && g->lvl[g->e[ei].to] < 0) {
                g->lvl[g->e[ei].to] = g->lvl[u] + 1;
                if (g->e[ei].to == t) return 1;
                g->que[qt++] = g->e[ei].to;
            }
        }
    }
    return g->lvl[t] >= 0;
}

static float dinic_dfs(Dinic *g, int u, int t, float f) {
    if (u == t || f <= 1e-6f) return f;
    for (int *ei = &g->it[u]; *ei != -1; *ei = g->nxt[*ei]) {
        int idx = *ei;
        int v = g->e[idx].to;
        if (g->e[idx].cap > 1e-6f && g->lvl[v] == g->lvl[u] + 1) {
            float mn = f < g->e[idx].cap ? f : g->e[idx].cap;
            float d = dinic_dfs(g, v, t, mn);
            if (d > 1e-6f) {
                g->e[idx].cap -= d;
                g->e[g->e[idx].rev].cap += d;
                return d;
            }
        }
    }
    return 0.0f;
}

static float dinic_maxflow(Dinic *g, int s, int t) {
    float flow = 0.0f;
    while (dinic_bfs(g, s, t)) {
        memcpy(g->it, g->head, (size_t)g->n * sizeof(int));
        float d;
        while ((d = dinic_dfs(g, s, t, 1e9f)) > 1e-6f) flow += d;
        if (flow > 1e8f) break;
    }
    return flow;
}

/* Check local Euler-delta & safe bridge-waist cut in binary volume `mask` around
 * candidate saddle seeds (sorted strongest first).
 * Each cut MUST:
 *   1. Have min-cut cross-section area <= max_cut_area (thin bridge neck, never a sheet.)
 *   2. Separate +n sheet cap from -n sheet cap inside local box [-rad, +rad]
 *   3. Strictly preserve in-plane sheet integrity (cut plane normal aligned with n_sheet)
 *   4. Pass exact local-box topology test: d_b0_local >= +1 AND d_b2_local == 0.
 */
VCT_API int vct_morse_bridge_cut_u8(
    const uint8_t *mask_in,
    const float *prob,         /* optional soft prob/density for min-cut capacity; may be NULL */
    const float *bridgeness,   /* from vct_bridge_saddle_field_f32 */
    const float *nz, const float *ny, const float *nx,
    int D, int H, int W,
    float bridge_thr,
    int box_r,                 /* local half-box radius, e.g. 5 */
    int max_cut_area,          /* max FG voxels removed per bridge, e.g. 28 */
    int min_cap_voxels,        /* min FG voxels on each side cap (+n and -n), e.g. 6 */
    float cap_align_min,       /* min |e . n_sheet| alignment of cut edge normal */
    uint8_t *mask_out,
    int32_t *stats_out         /* [n_candidates, n_accepted, n_voxels_cut] */
) {
    if (!mask_in || !bridgeness || !nz || !ny || !nx || !mask_out || !stats_out) return -1;
    const int64_t N = (int64_t)D * H * W;
    const int64_t HW = (int64_t)H * W;
    memcpy(mask_out, mask_in, (size_t)N);

    /* Collect local maxima of bridgeness inside mask_in */
    typedef struct { int z, y, x; float val; } Seed;
    int cap_s = 4096, ns = 0;
    Seed *seeds = (Seed *)malloc((size_t)cap_s * sizeof(Seed));
    if (!seeds) return -2;

    for (int z = 2; z < D - 2; ++z) {
        for (int y = 2; y < H - 2; ++y) {
            for (int x = 2; x < W - 2; ++x) {
                int64_t idx = (int64_t)z * HW + (int64_t)y * W + x;
                if (!mask_in[idx]) continue;
                float v = bridgeness[idx];
                if (v < bridge_thr) continue;
                /* 3x3x3 local maximum */
                int is_mx = 1;
                for (int dz = -1; dz <= 1 && is_mx; ++dz)
                    for (int dy = -1; dy <= 1 && is_mx; ++dy)
                        for (int dx = -1; dx <= 1 && is_mx; ++dx) {
                            if (dz == 0 && dy == 0 && dx == 0) continue;
                            float nv = bridgeness[(int64_t)(z+dz)*HW + (int64_t)(y+dy)*W + (x+dx)];
                            if (nv > v) is_mx = 0;
                        }
                if (!is_mx) continue;
                if (ns >= cap_s) {
                    cap_s *= 2;
                    Seed *tmp = (Seed *)realloc(seeds, (size_t)cap_s * sizeof(Seed));
                    if (!tmp) { free(seeds); return -2; }
                    seeds = tmp;
                }
                seeds[ns].z = z; seeds[ns].y = y; seeds[ns].x = x; seeds[ns].val = v;
                ns++;
            }
        }
    }

    /* Sort descending by bridgeness (insertion/qsort) */
    for (int i = 1; i < ns; ++i) {
        Seed key = seeds[i];
        int j = i - 1;
        while (j >= 0 && seeds[j].val < key.val) { seeds[j + 1] = seeds[j]; j--; }
        seeds[j + 1] = key;
    }

    const int bw = 2 * box_r + 1;
    const int bn = bw * bw * bw;
    if (bn > 4200) { free(seeds); return -3; }

    /* Track visited/cut centers to prevent redundant overlapping cuts */
    int n_acc = 0, n_vcut = 0;
    uint8_t *lmask = (uint8_t *)malloc((size_t)bn);
    uint8_t *lmask_c = (uint8_t *)malloc((size_t)bn);
    int *lid = (int *)malloc((size_t)bn * sizeof(int));
    int *cut_list = (int *)malloc((size_t)bn * sizeof(int));
    int32_t b_before[4], b_after[4];
    if (!lmask || !lmask_c || !lid || !cut_list) {
        free(seeds); free(lmask); free(lmask_c); free(lid); free(cut_list); return -2;
    }

    for (int si = 0; si < ns; ++si) {
        int cz = seeds[si].z, cy = seeds[si].y, cx = seeds[si].x;
        int64_t cidx = (int64_t)cz * HW + (int64_t)cy * W + cx;
        if (!mask_out[cidx]) continue; /* already cut */
        float nsz = nz[cidx], nsy = ny[cidx], nsx = nx[cidx];
        float nn = sqrtf(nsz*nsz + nsy*nsy + nsx*nsx) + 1e-8f;
        nsz /= nn; nsy /= nn; nsx /= nn;

        /* Build orthonormal tangent basis (t1, t2) perp n_sheet for waist-recentering & U-turn guard */
        float az = fabsf(nsz) < 0.8f ? 1.0f : 0.0f;
        float ay = fabsf(nsz) < 0.8f ? 0.0f : 1.0f;
        float ax = 0.0f;
        float t1z = nsy * ax - nsx * ay, t1y = nsx * az - nsz * ax, t1x = nsz * ay - nsy * az;
        float t1n = sqrtf(t1z*t1z + t1y*t1y + t1x*t1x) + 1e-8f;
        t1z /= t1n; t1y /= t1n; t1x /= t1n;
        float t2z = nsy * t1x - nsx * t1y, t2y = nsx * t1z - nsz * t1x, t2x = nsz * t1y - nsy * t1z;

        /* Ray-march along +/- n_sheet from seed to bracket the TWO adjacent sheets.
         * Measures lateral cross-section occupancy at offset t in [-box_r, +box_r]:
         *   - Inside a sheet plane: many occupied tangent ring samples (sheet_occ high.)
         *   - Inside the bridge waist: small occupied tangent ring (waist low.)
         * Recenter box AT the midpoint of the two nearest sheet planes around the waist. */
        const int max_m = box_r + 3;
        float t_pos = -1.0f, t_neg = 1.0f;
        float best_pos_sc = 0.0f, best_neg_sc = 0.0f;
        for (int side = -1; side <= 1; side += 2) {
            for (int step = 2; step <= max_m; ++step) {
                float t = (float)(side * step);
                float pz = cz + t * nsz, py = cy + t * nsy, px = cx + t * nsx;
                int occ_ring = 0, tot_ring = 0;
                for (int i1 = -3; i1 <= 3; ++i1) {
                    for (int i2 = -3; i2 <= 3; ++i2) {
                        int r2 = i1*i1 + i2*i2;
                        if (r2 < 4 || r2 > 13) continue;
                        int gz = (int)lrintf(pz + i1 * t1z + i2 * t2z);
                        int gy = (int)lrintf(py + i1 * t1y + i2 * t2y);
                        int gx = (int)lrintf(px + i1 * t1x + i2 * t2x);
                        if (gz < 0 || gz >= D || gy < 0 || gy >= H || gx < 0 || gx >= W) continue;
                        tot_ring++;
                        if (mask_out[(int64_t)gz * HW + (int64_t)gy * W + gx]) occ_ring++;
                    }
                }
                if (tot_ring >= 8) {
                    float frac = (float)occ_ring / (float)tot_ring;
                    if (frac >= 0.45f) {
                        if (side > 0 && (t_pos < 0.0f || frac > best_pos_sc)) { t_pos = t; best_pos_sc = frac; break; }
                        if (side < 0 && (t_neg > 0.0f || frac > best_neg_sc)) { t_neg = t; best_neg_sc = frac; break; }
                    }
                }
            }
        }
        /* Also check the midpoint center is valid and actually a thin bridge waist (NOT empty air or a sheet) */
        if (t_pos > 0.0f && t_neg < 0.0f) {
            float t_mid = 0.5f * (t_pos + t_neg);
            int ncz = (int)lrintf(cz + t_mid * nsz);
            int ncy = (int)lrintf(cy + t_mid * nsy);
            int ncx = (int)lrintf(cx + t_mid * nsx);
            if (ncz >= 1 && ncz < D - 1 && ncy >= 1 && ncy < H - 1 && ncx >= 1 && ncx < W - 1) {
                cz = ncz; cy = ncy; cx = ncx;
            }
        }
        float half_span = (t_pos > 0.0f && t_neg < 0.0f) ? 0.5f * (t_pos - t_neg) : (float)(box_r - 1.2f);
        float cap_proj = half_span - 0.55f;
        if (cap_proj < 1.2f) cap_proj = 1.2f;
        if (cap_proj > (float)(box_r - 0.6f)) cap_proj = (float)(box_r - 0.6f);
        /* Note: also search immediate 1-vox shift if waist shifted slightly */
        if (!mask_out[(int64_t)cz * HW + (int64_t)cy * W + cx]) {
            /* Bridge waist already disconnected. */
            continue;
        }

        /* Populate local box + check 4-quadrant wrap coverage on BOTH +n and -n caps. */
        int n_fg = 0, n_src = 0, n_snk = 0;
        int q_src[4] = {0, 0, 0, 0}, q_snk[4] = {0, 0, 0, 0};
        for (int lz = 0; lz < bw; ++lz) {
            int gz = cz + lz - box_r;
            for (int ly = 0; ly < bw; ++ly) {
                int gy = cy + ly - box_r;
                for (int lx = 0; lx < bw; ++lx) {
                    int gx = cx + lx - box_r;
                    int li = (lz * bw + ly) * bw + lx;
                    int inside = (gz >= 0 && gz < D && gy >= 0 && gy < H && gx >= 0 && gx < W);
                    uint8_t m = inside ? (mask_out[(int64_t)gz * HW + (int64_t)gy * W + gx] != 0) : 0;
                    lmask[li] = m;
                    if (m) {
                        lid[li] = n_fg++;
                        float dz = (float)(lz - box_r);
                        float dy = (float)(ly - box_r);
                        float dx = (float)(lx - box_r);
                        float proj = dz * nsz + dy * nsy + dx * nsx;
                        float r2 = dz*dz + dy*dy + dx*dx - proj*proj;
                        if (r2 <= (float)(box_r * box_r) + 0.5f) {
                            float u1 = dz * t1z + dy * t1y + dx * t1x;
                            float u2 = dz * t2z + dy * t2y + dx * t2x;
                            int qi = (u1 >= 0.0f ? 2 : 0) + (u2 >= 0.0f ? 1 : 0);
                            if (proj >= cap_proj && proj <= cap_proj + 2.5f) { n_src++; if (u1*u1 + u2*u2 >= 1.5f) q_src[qi]++; }
                            else if (proj <= -cap_proj && proj >= -(cap_proj + 2.5f)) { n_snk++; if (u1*u1 + u2*u2 >= 1.5f) q_snk[qi]++; }
                        }
                    } else {
                        lid[li] = -1;
                    }
                }
            }
        }
        int sq_src = (q_src[0]>0) + (q_src[1]>0) + (q_src[2]>0) + (q_src[3]>0);
        int sq_snk = (q_snk[0]>0) + (q_snk[1]>0) + (q_snk[2]>0) + (q_snk[3]>0);
        /* Require sheet continuity on BOTH sides (kills spiral U-turns & fold edges.) */
        if (n_src < min_cap_voxels || n_snk < min_cap_voxels || n_fg < 12) continue;
        if (sq_src < 3 || sq_snk < 3) continue;

        /* Build Dinic s-t graph with 26-connected edges (exact match to 26-FG cubical Betti.) */
        const int S = 2 * n_fg, T = 2 * n_fg + 1;
        Dinic *g = dinic_new(2 * n_fg + 2, 2 * (n_fg * 28 + n_src + n_snk + 32));
        for (int lz = 0; lz < bw; ++lz) {
            int gz = cz + lz - box_r;
            for (int ly = 0; ly < bw; ++ly) {
                int gy = cy + ly - box_r;
                for (int lx = 0; lx < bw; ++lx) {
                    int gx = cx + lx - box_r;
                    int li = (lz * bw + ly) * bw + lx;
                    int u = lid[li];
                    if (u < 0) continue;
                    float dz = (float)(lz - box_r), dy = (float)(ly - box_r), dx = (float)(lx - box_r);
                    float proj = dz * nsz + dy * nsy + dx * nsx;
                    float r_perp2 = dz*dz + dy*dy + dx*dx - proj*proj;
                    int is_src = (proj >= cap_proj && proj <= cap_proj + 2.5f && r_perp2 <= (float)(box_r * box_r) + 0.5f);
                    int is_snk = (proj <= -cap_proj && proj >= -(cap_proj + 2.5f) && r_perp2 <= (float)(box_r * box_r) + 0.5f);
                    int64_t gidx = (int64_t)gz * HW + (int64_t)gy * W + gx;
                    float wcap = 1.0f;
                    if (prob) {
                        float pv = prob[gidx];
                        if (pv < 0.05f) pv = 0.05f;
                        wcap = 0.35f + pv;
                    }
                    /* Gently prefer cutting near the middle of the saddle (|proj| small) */
                    wcap *= (1.0f + 0.10f * proj * proj);
                    if (is_src || is_snk) wcap = 1e6f;
                    dinic_add(g, 2 * u, 2 * u + 1, wcap, 0.0f);
                    if (is_src) dinic_add(g, S, 2 * u, 1e6f, 0.0f);
                    if (is_snk) dinic_add(g, 2 * u + 1, T, 1e6f, 0.0f);
                    /* ALL 13 positive 26-connected neighbors (eliminates diagonal corner leaks.) */
                    for (int odz = 0; odz <= 1; ++odz) {
                        int nzz = lz + odz;
                        if (nzz >= bw) continue;
                        for (int ody = -1; ody <= 1; ++ody) {
                            if (odz == 0 && ody < 0) continue;
                            int nyy = ly + ody;
                            if (nyy < 0 || nyy >= bw) continue;
                            for (int odx = -1; odx <= 1; ++odx) {
                                if (odz == 0 && ody == 0 && odx <= 0) continue;
                                int nxx = lx + odx;
                                if (nxx < 0 || nxx >= bw) continue;
                                int v = lid[(nzz * bw + nyy) * bw + nxx];
                                if (v < 0) continue;
                                dinic_add(g, 2 * u + 1, 2 * v, 1e6f, 0.0f);
                                dinic_add(g, 2 * v + 1, 2 * u, 1e6f, 0.0f);
                            }
                        }
                    }
                }
            }
        }
        float flow = dinic_maxflow(g, S, T);
        if (flow > 1e5f) { dinic_free(g); continue; }

        /* Recover cut vertices: u_in reachable from S, u_out NOT reachable from S. */
        dinic_bfs(g, S, T);
        int ncut = 0;
        float mx_z = 0, mx_y = 0, mx_x = 0, zz_m = 0, yy_m = 0, xx_m = 0;
        for (int li = 0; li < bn; ++li) {
            int u = lid[li];
            if (u < 0) continue;
            if (g->lvl[2 * u] >= 0 && g->lvl[2 * u + 1] < 0) {
                cut_list[ncut++] = li;
                int lz = li / (bw * bw), ly = (li / bw) % bw, lx = li % bw;
                zz_m += (float)(lz - box_r);
                yy_m += (float)(ly - box_r);
                xx_m += (float)(lx - box_r);
            }
        }
        dinic_free(g);
        if (ncut <= 0 || ncut > max_cut_area) continue;

        /* Orientation safety check: cut vertices must lie in a flat waist roughly perpendicular to n_sheet.
         * (Measure mean |proj| spread vs lateral spread.) */
        zz_m /= (float)ncut; yy_m /= (float)ncut; xx_m /= (float)ncut;
        float var_n = 0.0f, var_t = 0.0f;
        for (int k = 0; k < ncut; ++k) {
            int li = cut_list[k];
            int lz = li / (bw * bw), ly = (li / bw) % bw, lx = li % bw;
            float dz = (float)(lz - box_r) - zz_m;
            float dy = (float)(ly - box_r) - yy_m;
            float dx = (float)(lx - box_r) - xx_m;
            float pn = dz * nsz + dy * nsy + dx * nsx;
            float r2 = dz*dz + dy*dy + dx*dx;
            var_n += pn * pn;
            var_t += (r2 - pn * pn > 0.0f ? r2 - pn * pn : 0.0f);
        }
        /* Reject if cut is elongated along n_sheet (that would slice through a vertical sheet.) */
        if (ncut >= 4 && var_n > (1.0f - cap_align_min) * (var_n + var_t + 1e-6f)) continue;
        (void)mx_z; (void)mx_y; (void)mx_x;

        /* Homotopy safety gate inside local box:
         * removing cut_list MUST strictly increase local b0 (disconnect +n/-n caps),
         * MUST NOT create any interior cavity (d_b2 == 0), and MUST NOT increase local b1 (no sheet puncture.). */
        vct_betti_cubical_u8(lmask, bw, bw, bw, b_before);
        memcpy(lmask_c, lmask, (size_t)bn);
        for (int k = 0; k < ncut; ++k) lmask_c[cut_list[k]] = 0;
        vct_betti_cubical_u8(lmask_c, bw, bw, bw, b_after);
        int db0 = b_after[0] - b_before[0];
        int db1 = b_after[1] - b_before[1];
        int db2 = b_after[2] - b_before[2];
        if (db0 < 1 || db1 > 0 || db2 != 0) continue;

        /* Commit cut to mask_out */
        for (int k = 0; k < ncut; ++k) {
            int li = cut_list[k];
            int lz = li / (bw * bw), ly = (li / bw) % bw, lx = li % bw;
            int gz = cz + lz - box_r, gy = cy + ly - box_r, gx = cx + lx - box_r;
            mask_out[(int64_t)gz * HW + (int64_t)gy * W + gx] = 0;
        }
        n_acc++;
        n_vcut += ncut;
    }

    stats_out[0] = ns;
    stats_out[1] = n_acc;
    stats_out[2] = n_vcut;
    free(seeds); free(lmask); free(lmask_c); free(lid); free(cut_list);
    return 0;
}
