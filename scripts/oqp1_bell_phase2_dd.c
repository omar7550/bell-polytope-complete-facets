/* Exact Double Description (Fukuda-Prodon) over Z using GMP + up to 768-bit incidence bitsets.
 *
 * Enumerates all extreme rays of a pointed cone { y in R^d : A y >= 0 }
 * where A is an m x d integer matrix (m <= 768, d <= 64) of full column rank d.
 * Supports OpenMP parallelism capped at 3 threads for the combinatorial adjacency test.
 */
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <gmp.h>
#ifdef _OPENMP
#include <omp.h>
#endif

_Static_assert(sizeof(long) >= sizeof(int64_t), "LP64 required for GMP signed long conversion");

#define MAX_ROWS 768
#define MAX_DIM 64
#define MAX_WORDS 12

#define ABORT_NONE    0
#define ABORT_TIMEOUT 1
#define ABORT_RAY_CAP 2
#define ABORT_ERROR   4

typedef struct {
    uint64_t z[MAX_WORDS];
    int z_pop;
    int fits_i64;
    uint64_t max_abs_r64;
    int64_t r64[MAX_DIM];
    mpz_t *r;
} Ray;

typedef struct {
    int rp;
    int rn;
    uint64_t z[MAX_WORDS];
    int zpop;
} AdjPair;

static inline void set_bit(uint64_t *z, int b) {
    z[b >> 6] |= (1ULL << (b & 63));
}

static inline uint64_t abs_u64(int64_t x) {
    return (x < 0) ? (uint64_t)(-(x + 1)) + 1ULL : (uint64_t)x;
}

static inline uint64_t vec_max_abs_i64(const int64_t *v, int d) {
    uint64_t m = 0;
    for (int j = 0; j < d; j++) {
        uint64_t a = abs_u64(v[j]);
        if (a > m) m = a;
    }
    return m;
}

static inline unsigned __int128 int128_max_prod_per_term(int d) {
    if (d <= 0) return 0;
    const unsigned __int128 INT128_MAX_U = (((unsigned __int128)1) << 127) - 1;
    return INT128_MAX_U / (unsigned __int128)(unsigned int)d;
}

static void ray_init(Ray *ray, int d) {
    memset(ray->z, 0, sizeof(ray->z));
    ray->z_pop = 0;
    ray->fits_i64 = 0;
    ray->max_abs_r64 = UINT64_MAX;
    ray->r = (mpz_t *)malloc((size_t)d * sizeof(mpz_t));
    for (int j = 0; j < d; j++) mpz_init(ray->r[j]);
}

static void ray_clear(Ray *ray, int d) {
    if (ray->r) {
        for (int j = 0; j < d; j++) mpz_clear(ray->r[j]);
        free(ray->r);
        ray->r = NULL;
    }
}

static void ray_normalize_and_cache(Ray *ray, int d, mpz_t g) {
    mpz_set_ui(g, 0);
    for (int j = 0; j < d; j++) {
        if (mpz_sgn(ray->r[j]) != 0) {
            if (mpz_sgn(g) == 0) mpz_abs(g, ray->r[j]);
            else mpz_gcd(g, g, ray->r[j]);
            if (mpz_cmp_ui(g, 1) == 0) break;
        }
    }
    if (mpz_cmp_ui(g, 1) > 0) {
        for (int j = 0; j < d; j++) mpz_divexact(ray->r[j], ray->r[j], g);
    }
    int fits = 1;
    for (int j = 0; j < d; j++) {
        if (mpz_sizeinbase(ray->r[j], 2) > 50) {
            fits = 0;
            break;
        }
    }
    ray->fits_i64 = fits;
    if (fits) {
        uint64_t mr = 0;
        for (int j = 0; j < d; j++) {
            ray->r64[j] = (int64_t)mpz_get_si(ray->r[j]);
            uint64_t ar = abs_u64(ray->r64[j]);
            if (ar > mr) mr = ar;
        }
        ray->max_abs_r64 = mr;
    } else {
        ray->max_abs_r64 = UINT64_MAX;
    }
}

static int eval_row_sign(
    const int64_t *a_row,
    uint64_t a_max_abs,
    const Ray *ray,
    int d,
    unsigned __int128 max_prod,
    mpz_t tmp_sum,
    mpz_t tmp_prod
) {
    if (ray->fits_i64 &&
        ((unsigned __int128)a_max_abs * (unsigned __int128)ray->max_abs_r64 <= max_prod)) {
        __int128 acc = 0;
        for (int j = 0; j < d; j++) acc += (__int128)a_row[j] * (__int128)ray->r64[j];
        if (acc > 0) return 1;
        if (acc < 0) return -1;
        return 0;
    }
    mpz_set_ui(tmp_sum, 0);
    for (int j = 0; j < d; j++) {
        if (a_row[j] != 0) {
            mpz_mul_si(tmp_prod, ray->r[j], (long)a_row[j]);
            mpz_add(tmp_sum, tmp_sum, tmp_prod);
        }
    }
    return mpz_sgn(tmp_sum);
}

int dd_eval_row_sign_i64(const int64_t *a_row, const int64_t *r_row, int d) {
    if (d <= 0 || d > MAX_DIM) return 0;
    Ray ray;
    ray_init(&ray, d);
    ray.fits_i64 = 1;
    for (int j = 0; j < d; j++) {
        ray.r64[j] = r_row[j];
        mpz_set_si(ray.r[j], (long)r_row[j]);
    }
    ray.max_abs_r64 = vec_max_abs_i64(r_row, d);
    uint64_t a_max = vec_max_abs_i64(a_row, d);
    unsigned __int128 max_prod = int128_max_prod_per_term(d);
    mpz_t tmp_sum, tmp_prod;
    mpz_init(tmp_sum);
    mpz_init(tmp_prod);
    int s = eval_row_sign(a_row, a_max, &ray, d, max_prod, tmp_sum, tmp_prod);
    mpz_clear(tmp_sum);
    mpz_clear(tmp_prod);
    ray_clear(&ray, d);
    return s;
}

static void eval_row_mpz(const int64_t *a_row, const Ray *ray, int d, mpz_t out, mpz_t tmp) {
    mpz_set_ui(out, 0);
    for (int j = 0; j < d; j++) {
        if (a_row[j] != 0) {
            mpz_mul_si(tmp, ray->r[j], (long)a_row[j]);
            mpz_add(out, out, tmp);
        }
    }
}

static int find_initial_basis(const int64_t *A, int m, int d, int basis_rows[MAX_DIM], Ray *init_rays) {
    mpq_t **mat = (mpq_t **)malloc((size_t)d * sizeof(mpq_t *));
    mpq_t **inv = (mpq_t **)malloc((size_t)d * sizeof(mpq_t *));
    for (int i = 0; i < d; i++) {
        mat[i] = (mpq_t *)malloc((size_t)d * sizeof(mpq_t));
        inv[i] = (mpq_t *)malloc((size_t)d * sizeof(mpq_t));
        for (int j = 0; j < d; j++) {
            mpq_init(mat[i][j]);
            mpq_init(inv[i][j]);
        }
    }
    mpq_t *cand = (mpq_t *)malloc((size_t)d * sizeof(mpq_t));
    for (int j = 0; j < d; j++) mpq_init(cand[j]);

    int pivot_col[MAX_DIM];
    int rank = 0;
    mpq_t fac, tmp;
    mpq_init(fac);
    mpq_init(tmp);

    for (int i = 0; i < m && rank < d; i++) {
        for (int j = 0; j < d; j++) mpq_set_si(cand[j], (long)A[i * d + j], 1);
        for (int k = 0; k < rank; k++) {
            int pc = pivot_col[k];
            if (mpq_sgn(cand[pc]) != 0) {
                mpq_set(fac, cand[pc]);
                for (int j = 0; j < d; j++) {
                    mpq_mul(tmp, fac, mat[k][j]);
                    mpq_sub(cand[j], cand[j], tmp);
                }
            }
        }
        int pc = -1;
        for (int j = 0; j < d; j++) {
            if (mpq_sgn(cand[j]) != 0) { pc = j; break; }
        }
        if (pc >= 0) {
            basis_rows[rank] = i;
            pivot_col[rank] = pc;
            mpq_inv(fac, cand[pc]);
            for (int j = 0; j < d; j++) mpq_mul(mat[rank][j], cand[j], fac);
            rank++;
        }
    }

    int status = 0;
    if (rank < d) {
        status = -2;
    } else {
        for (int i = 0; i < d; i++) {
            int r = basis_rows[i];
            for (int j = 0; j < d; j++) {
                mpq_set_si(mat[i][j], (long)A[r * d + j], 1);
                mpq_set_si(inv[i][j], (i == j) ? 1 : 0, 1);
            }
        }
        for (int col = 0; col < d; col++) {
            int piv = -1;
            for (int i = col; i < d; i++) {
                if (mpq_sgn(mat[i][col]) != 0) { piv = i; break; }
            }
            if (piv < 0) { status = -2; break; }
            if (piv != col) {
                mpq_t *sw = mat[col]; mat[col] = mat[piv]; mat[piv] = sw;
                sw = inv[col]; inv[col] = inv[piv]; inv[piv] = sw;
            }
            mpq_inv(fac, mat[col][col]);
            for (int j = 0; j < d; j++) {
                mpq_mul(mat[col][j], mat[col][j], fac);
                mpq_mul(inv[col][j], inv[col][j], fac);
            }
            for (int i = 0; i < d; i++) {
                if (i != col && mpq_sgn(mat[i][col]) != 0) {
                    mpq_set(fac, mat[i][col]);
                    for (int j = 0; j < d; j++) {
                        mpq_mul(tmp, fac, mat[col][j]);
                        mpq_sub(mat[i][j], mat[i][j], tmp);
                        mpq_mul(tmp, fac, inv[col][j]);
                        mpq_sub(inv[i][j], inv[i][j], tmp);
                    }
                }
            }
        }
        if (status == 0) {
            mpz_t lcm_den, g, qtmp;
            mpz_init(lcm_den); mpz_init(g); mpz_init(qtmp);
            for (int k = 0; k < d; k++) {
                ray_init(&init_rays[k], d);
                mpz_set_ui(lcm_den, 1);
                for (int j = 0; j < d; j++) mpz_lcm(lcm_den, lcm_den, mpq_denref(inv[j][k]));
                for (int j = 0; j < d; j++) {
                    mpz_divexact(qtmp, lcm_den, mpq_denref(inv[j][k]));
                    mpz_mul(init_rays[k].r[j], mpq_numref(inv[j][k]), qtmp);
                }
                ray_normalize_and_cache(&init_rays[k], d, g);
                for (int i = 0; i < d; i++) {
                    if (i != k) set_bit(init_rays[k].z, basis_rows[i]);
                }
                init_rays[k].z_pop = d - 1;
            }
            mpz_clear(lcm_den); mpz_clear(g); mpz_clear(qtmp);
        }
    }

    mpq_clear(fac); mpq_clear(tmp);
    for (int j = 0; j < d; j++) mpq_clear(cand[j]);
    free(cand);
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) { mpq_clear(mat[i][j]); mpq_clear(inv[i][j]); }
        free(mat[i]); free(inv[i]);
    }
    free(mat); free(inv);
    return status;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int dd_enumerate_cone(
    const int64_t *A_in,
    int m,
    int d,
    int n_words,
    int max_rays,
    double time_limit,
    int *out_n_rays,
    uint64_t *out_z,
    int64_t *out_r64,
    int32_t *out_fits64,
    int *out_peak_rays
) {
    int req_words = (m + 63) >> 6;
    if (m > MAX_ROWS || d > MAX_DIM || d < 2 || m < d || n_words < req_words || n_words > MAX_WORDS) {
        return -2;
    }
    double t0 = now_sec();

    int basis_rows[MAX_DIM];
    int cap = max_rays + 1024;
    Ray *rays = (Ray *)calloc((size_t)cap, sizeof(Ray));
    int status = find_initial_basis(A_in, m, d, basis_rows, rays);
    if (status != 0) {
        free(rays);
        return status;
    }
    int n_rays = d;
    int peak_rays = d;

    int inserted[MAX_ROWS];
    memset(inserted, 0, sizeof(inserted));
    for (int i = 0; i < d; i++) inserted[basis_rows[i]] = 1;

    uint64_t row_max_abs[MAX_ROWS];
    for (int row = 0; row < m; row++) {
        row_max_abs[row] = vec_max_abs_i64(&A_in[(size_t)row * (size_t)d], d);
    }
    const unsigned __int128 max_prod = int128_max_prod_per_term(d);

    mpz_t tmp_sum, tmp_prod, s_pos, s_neg, abs_s_neg, g_tmp, t1, t2;
    mpz_init(tmp_sum); mpz_init(tmp_prod);
    mpz_init(s_pos); mpz_init(s_neg); mpz_init(abs_s_neg);
    mpz_init(g_tmp); mpz_init(t1); mpz_init(t2);

    int *signs = (int *)malloc((size_t)cap * sizeof(int));
    int *pos_idx = (int *)malloc((size_t)cap * sizeof(int));
    int *neg_idx = (int *)malloc((size_t)cap * sizeof(int));
    int *zero_idx = (int *)malloc((size_t)cap * sizeof(int));

    uint64_t *z_flat = (uint64_t *)malloc((size_t)cap * (size_t)n_words * sizeof(uint64_t));
    int *z_pops = (int *)malloc((size_t)cap * sizeof(int));
    int *row_counts = (int *)malloc(MAX_ROWS * sizeof(int));
    int **row_lists = (int **)calloc(MAX_ROWS, sizeof(int *));
    int *row_caps = (int *)calloc(MAX_ROWS, sizeof(int));

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
    if (max_threads > 3) max_threads = 3;
    if (max_threads < 1) max_threads = 1;
#endif

    int remaining = m - d;
    while (remaining > 0) {
        if (time_limit > 0.0 && (now_sec() - t0) > time_limit) {
            status = -3;
            break;
        }

        int best_row = -1;
        int64_t best_score = -1;
        int best_neg = -1;

        for (int row = 0; row < m; row++) {
            if (inserted[row]) continue;
            const int64_t *a_row = &A_in[(size_t)row * (size_t)d];
            uint64_t a_max = row_max_abs[row];
            int np = 0, nn = 0;
            for (int r = 0; r < n_rays; r++) {
                int s = eval_row_sign(a_row, a_max, &rays[r], d, max_prod, tmp_sum, tmp_prod);
                if (s > 0) np++;
                else if (s < 0) nn++;
            }
            if (nn == 0) {
                best_row = row;
                best_score = 0;
                best_neg = 0;
                break;
            }
            int64_t score = (int64_t)np * (int64_t)nn;
            if (best_row < 0 || score < best_score || (score == best_score && nn < best_neg)) {
                best_row = row;
                best_score = score;
                best_neg = nn;
            }
        }

        const int64_t *a_row = &A_in[(size_t)best_row * (size_t)d];
        uint64_t best_a_max = row_max_abs[best_row];
        int np = 0, nn = 0, nz = 0;
        for (int r = 0; r < n_rays; r++) {
            int s = eval_row_sign(a_row, best_a_max, &rays[r], d, max_prod, tmp_sum, tmp_prod);
            signs[r] = s;
            if (s > 0) pos_idx[np++] = r;
            else if (s < 0) neg_idx[nn++] = r;
            else zero_idx[nz++] = r;
        }

        inserted[best_row] = 1;
        remaining--;

        if (nn == 0) {
            for (int k = 0; k < nz; k++) {
                int r = zero_idx[k];
                set_bit(rays[r].z, best_row);
                rays[r].z_pop++;
            }
            continue;
        }

        memset(row_counts, 0, (size_t)m * sizeof(int));
        for (int r = 0; r < n_rays; r++) {
            uint64_t *zp = &z_flat[(size_t)r * (size_t)n_words];
            z_pops[r] = rays[r].z_pop;
            for (int w = 0; w < n_words; w++) {
                uint64_t word = rays[r].z[w];
                zp[w] = word;
                while (word) {
                    int bit = __builtin_ctzll(word);
                    row_counts[(w << 6) + bit]++;
                    word &= word - 1;
                }
            }
        }
        for (int row = 0; row < m; row++) {
            int cnt = row_counts[row];
            if (cnt > row_caps[row]) {
                row_caps[row] = cnt + 64;
                row_lists[row] = (int *)realloc(row_lists[row], (size_t)row_caps[row] * sizeof(int));
            }
            row_counts[row] = 0;
        }
        for (int r = 0; r < n_rays; r++) {
            for (int w = 0; w < n_words; w++) {
                uint64_t word = rays[r].z[w];
                while (word) {
                    int bit = __builtin_ctzll(word);
                    int idx = (w << 6) + bit;
                    row_lists[idx][row_counts[idx]++] = r;
                    word &= word - 1;
                }
            }
        }

        int min_z_req = d - 2;
        int max_new_allowed = max_rays - (np + nz);
        if (max_new_allowed < 0) max_new_allowed = 0;

        int use_threads = (np * (int64_t)nn > 50000 && max_threads > 1) ? max_threads : 1;
        AdjPair **t_bufs = (AdjPair **)calloc((size_t)use_threads, sizeof(AdjPair *));
        int *t_cnts = (int *)calloc((size_t)use_threads, sizeof(int));
        int *t_caps = (int *)calloc((size_t)use_threads, sizeof(int));
        for (int t = 0; t < use_threads; t++) {
            t_caps[t] = 1024;
            t_bufs[t] = (AdjPair *)malloc((size_t)t_caps[t] * sizeof(AdjPair));
        }
        _Atomic int abort_mask;
        atomic_init(&abort_mask, ABORT_NONE);

#pragma omp parallel for num_threads(use_threads) schedule(dynamic, 16)
        for (int ip = 0; ip < np; ip++) {
            if (atomic_load_explicit(&abort_mask, memory_order_relaxed) != ABORT_NONE) continue;
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            if ((ip & 31) == 0 && time_limit > 0.0 && (now_sec() - t0) > time_limit) {
                atomic_fetch_or_explicit(&abort_mask, ABORT_TIMEOUT, memory_order_relaxed);
                continue;
            }
            int rp = pos_idx[ip];
            const uint64_t *zp = &z_flat[(size_t)rp * (size_t)n_words];

            for (int in = 0; in < nn; in++) {
                if (atomic_load_explicit(&abort_mask, memory_order_relaxed) != ABORT_NONE) break;
                int rn = neg_idx[in];
                const uint64_t *zn = &z_flat[(size_t)rn * (size_t)n_words];
                uint64_t zw[MAX_WORDS];
                int zpop = 0;
                for (int w = 0; w < n_words; w++) {
                    uint64_t v = zp[w] & zn[w];
                    zw[w] = v;
                    zpop += __builtin_popcountll(v);
                }
                if (zpop < min_z_req) continue;

                int best_bit = -1;
                int best_cnt = n_rays + 1;
                for (int w = 0; w < n_words; w++) {
                    uint64_t word = zw[w];
                    while (word) {
                        int bit = __builtin_ctzll(word);
                        int idx = (w << 6) + bit;
                        int rc_cnt = row_counts[idx];
                        if (rc_cnt < best_cnt) {
                            best_cnt = rc_cnt;
                            best_bit = idx;
                        }
                        word &= word - 1;
                    }
                }

                int adj = 1;
                if (best_bit < 0) {
                    /* Empty common tight-row mask (possible when d == 2 and zpop == 0):
                     * every ray trivially contains the empty set, so (rp, rn) is adjacent
                     * iff no third ray exists (n_rays <= 2).
                     */
                    if (n_rays > 2) adj = 0;
                } else {
                    const int *list = row_lists[best_bit];
                    for (int t = 0; t < best_cnt; t++) {
                        int rc = list[t];
                        if (rc == rp || rc == rn) continue;
                        if (z_pops[rc] < zpop) continue;
                        const uint64_t *zc = &z_flat[(size_t)rc * (size_t)n_words];
                        int sup = 1;
                        for (int w = 0; w < n_words; w++) {
                            if ((zw[w] & ~zc[w]) != 0) {
                                sup = 0;
                                break;
                            }
                        }
                        if (sup) {
                            adj = 0;
                            break;
                        }
                    }
                }
                if (!adj) continue;

                int c = t_cnts[tid];
                if (c >= t_caps[tid]) {
                    int new_tcap = t_caps[tid] * 2;
                    AdjPair *nbuf = (AdjPair *)realloc(t_bufs[tid], (size_t)new_tcap * sizeof(AdjPair));
                    if (!nbuf) {
                        atomic_fetch_or_explicit(&abort_mask, ABORT_ERROR, memory_order_relaxed);
                        break;
                    }
                    t_bufs[tid] = nbuf;
                    t_caps[tid] = new_tcap;
                }
                AdjPair *ap = &t_bufs[tid][c];
                ap->rp = rp;
                ap->rn = rn;
                for (int w = 0; w < n_words; w++) ap->z[w] = zw[w];
                for (int w = n_words; w < MAX_WORDS; w++) ap->z[w] = 0;
                ap->zpop = zpop;
                t_cnts[tid] = c + 1;
                if (c + 1 > max_new_allowed) {
                    atomic_fetch_or_explicit(&abort_mask, ABORT_RAY_CAP, memory_order_relaxed);
                    break;
                }
            }
        }

        int final_abort = atomic_load_explicit(&abort_mask, memory_order_acquire);
        int total_pairs = 0;
        for (int t = 0; t < use_threads; t++) total_pairs += t_cnts[t];

        /* Deterministic abort precedence: error > ray-cap > timeout */
        if (final_abort & ABORT_ERROR) {
            status = -2;
        } else if ((final_abort & ABORT_RAY_CAP) || (np + nz + total_pairs > max_rays)) {
            status = -1;
        } else if (final_abort & ABORT_TIMEOUT) {
            status = -3;
        }

        if (status != 0) {
            for (int t = 0; t < use_threads; t++) free(t_bufs[t]);
            free(t_bufs); free(t_cnts); free(t_caps);
            break;
        }

        int new_cap = max_rays + 1024;
        Ray *new_rays = (Ray *)calloc((size_t)new_cap, sizeof(Ray));
        int n_new = 0;
        for (int k = 0; k < np; k++) {
            int r = pos_idx[k];
            new_rays[n_new++] = rays[r];
            rays[r].r = NULL;
        }
        for (int k = 0; k < nz; k++) {
            int r = zero_idx[k];
            set_bit(rays[r].z, best_row);
            rays[r].z_pop++;
            new_rays[n_new++] = rays[r];
            rays[r].r = NULL;
        }
        Ray **ray_ptr = (Ray **)malloc((size_t)n_rays * sizeof(Ray *));
        for (int k = 0; k < np; k++) ray_ptr[pos_idx[k]] = &new_rays[k];
        for (int k = 0; k < nz; k++) ray_ptr[zero_idx[k]] = &new_rays[np + k];
        for (int k = 0; k < nn; k++) ray_ptr[neg_idx[k]] = &rays[neg_idx[k]];

        for (int t = 0; t < use_threads; t++) {
            for (int c = 0; c < t_cnts[t]; c++) {
                AdjPair *ap = &t_bufs[t][c];
                Ray *Rp = ray_ptr[ap->rp];
                Ray *Rn = ray_ptr[ap->rn];
                Ray *Rnew = &new_rays[n_new++];
                ray_init(Rnew, d);
                eval_row_mpz(a_row, Rp, d, s_pos, tmp_prod);
                eval_row_mpz(a_row, Rn, d, s_neg, tmp_prod);
                mpz_abs(abs_s_neg, s_neg);
                for (int j = 0; j < d; j++) {
                    mpz_mul(t1, abs_s_neg, Rp->r[j]);
                    mpz_mul(t2, s_pos, Rn->r[j]);
                    mpz_add(Rnew->r[j], t1, t2);
                }
                ray_normalize_and_cache(Rnew, d, g_tmp);
                for (int w = 0; w < n_words; w++) Rnew->z[w] = ap->z[w];
                set_bit(Rnew->z, best_row);
                Rnew->z_pop = ap->zpop + 1;
            }
            free(t_bufs[t]);
        }
        free(t_bufs); free(t_cnts); free(t_caps);
        free(ray_ptr);

        for (int k = 0; k < nn; k++) ray_clear(&rays[neg_idx[k]], d);
        free(rays);
        rays = new_rays;
        n_rays = n_new;
        if (n_rays > peak_rays) peak_rays = n_rays;
    }

    *out_n_rays = n_rays;
    *out_peak_rays = peak_rays;

    if (status == 0) {
        for (int r = 0; r < n_rays; r++) {
            for (int w = 0; w < n_words; w++) out_z[(size_t)r * (size_t)n_words + w] = rays[r].z[w];
            out_fits64[r] = rays[r].fits_i64;
            if (rays[r].fits_i64) {
                for (int j = 0; j < d; j++) out_r64[(size_t)r * (size_t)d + j] = rays[r].r64[j];
            } else {
                for (int j = 0; j < d; j++) out_r64[(size_t)r * (size_t)d + j] = 0;
            }
        }
    }

    for (int r = 0; r < n_rays; r++) ray_clear(&rays[r], d);
    free(rays);
    free(signs); free(pos_idx); free(neg_idx); free(zero_idx);
    free(z_flat); free(z_pops);
    free(row_counts);
    for (int row = 0; row < MAX_ROWS; row++) free(row_lists[row]);
    free(row_lists); free(row_caps);
    mpz_clear(tmp_sum); mpz_clear(tmp_prod);
    mpz_clear(s_pos); mpz_clear(s_neg); mpz_clear(abs_s_neg);
    mpz_clear(g_tmp); mpz_clear(t1); mpz_clear(t2);
    return status;
}
