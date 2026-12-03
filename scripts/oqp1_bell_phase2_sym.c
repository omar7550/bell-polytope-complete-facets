/* Exact canonicalization, stabilizer counting, and stabilizer-subgroup construction
 * for general bipartite (X,Y,A,B) local facets, non-signalling vertices, and arbitrary
 * vertex-permutation subgroups (N <= 768, M <= 128, min(A^X, B^Y) <= 32, max(A^X, B^Y) <= 128).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_WORDS 12
#define MAX_X 5
#define MAX_A 5
#define MAX_NO 32
#define MAX_NI 128

static const int64_t FACT[6] = {1, 1, 2, 6, 24, 120};

static inline int get_bit(const uint64_t *z, int b) {
    return (int)((z[b >> 6] >> (b & 63)) & 1ULL);
}

static inline void set_bit(uint64_t *z, int b) {
    z[b >> 6] |= (1ULL << (b & 63));
}

int canon_under_subgroup_u16(
    const uint64_t *z,
    int n_words,
    const uint16_t *inv_perms,
    int n_perms,
    int N,
    uint64_t *out_best
) {
    uint64_t best[MAX_WORDS];
    memset(best, 0, sizeof(best));
    int has_best = 0;
    int stab = 0;

    for (int t = 0; t < n_perms; t++) {
        const uint16_t *p = &inv_perms[(size_t)t * (size_t)N];
        if (!has_best) {
            for (int i = 0; i < N; i++) {
                if (get_bit(z, p[i])) set_bit(best, i);
            }
            has_best = 1;
            stab = 1;
            continue;
        }
        int cmp = 0;
        int i = 0;
        for (; i < N; i++) {
            int b = get_bit(z, p[i]);
            int bb = get_bit(best, i);
            if (b != bb) { cmp = b - bb; break; }
        }
        if (cmp < 0) continue;
        if (cmp == 0) {
            stab++;
        } else {
            set_bit(best, i);
            for (int j = i + 1; j < N; j++) {
                if (get_bit(z, p[j])) best[j >> 6] |= (1ULL << (j & 63));
                else best[j >> 6] &= ~(1ULL << (j & 63));
            }
            stab = 1;
        }
    }
    for (int w = 0; w < n_words; w++) out_best[w] = best[w];
    return stab;
}

int filter_stabilizer_u16(
    const uint64_t *z,
    int n_words,
    const uint16_t *inv_perms,
    int n_perms,
    int N,
    int32_t *out_indices
) {
    (void)n_words;
    int cnt = 0;
    for (int t = 0; t < n_perms; t++) {
        const uint16_t *p = &inv_perms[(size_t)t * (size_t)N];
        int ok = 1;
        for (int i = 0; i < N; i++) {
            if (get_bit(z, p[i]) != get_bit(z, i)) { ok = 0; break; }
        }
        if (ok) out_indices[cnt++] = t;
    }
    return cnt;
}

static int next_perm(int *a, int n) {
    int i = n - 2;
    while (i >= 0 && a[i] >= a[i + 1]) i--;
    if (i < 0) return 0;
    int j = n - 1;
    while (a[j] <= a[i]) j--;
    int tmp = a[i]; a[i] = a[j]; a[j] = tmp;
    for (int l = i + 1, r = n - 1; l < r; l++, r--) {
        tmp = a[l]; a[l] = a[r]; a[r] = tmp;
    }
    return 1;
}

static int ipow(int base, int exp) {
    int r = 1;
    for (int i = 0; i < exp; i++) r *= base;
    return r;
}

static int64_t party_group_order_c(int X, int A) {
    int64_t r = FACT[X];
    for (int i = 0; i < X; i++) r *= FACT[A];
    return r;
}

static void sort_u32_desc(uint32_t *arr, int n) {
    for (int i = 1; i < n; i++) {
        uint32_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] < key) { arr[j + 1] = arr[j]; j--; }
        arr[j + 1] = key;
    }
}

static void sort_u8_desc(uint8_t *arr, int n) {
    for (int i = 1; i < n; i++) {
        uint8_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] < key) { arr[j + 1] = arr[j]; j--; }
        arr[j + 1] = key;
    }
}

/* -------------------------------------------------------------------------
 * General facet canonicalizer under G(X,Y,A,B)
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *M;
    int Xo, Ao, No;
    int Xi, Ai, Ni, n_rows_i;
    int o_pows[MAX_X];
    int i_pows[MAX_X];
    int pref_pows[MAX_X];
    uint8_t o_tuples[MAX_NO][MAX_X];
    uint8_t pref_tuples[MAX_NI][MAX_X];
    int permsAo[120][MAX_A];
    int nAo;
    int permsAi[120][MAX_A];
    int nAi;
    int permsAi_by_first[MAX_A][24][MAX_A];
    int nAi_first;
    uint8_t row_sums[MAX_NO];
    uint8_t best_rs[MAX_NO];
    int has_rs;
    uint32_t best_mat[MAX_NI];
    int has_mat;
    int64_t stab;
    /* scratch for inner recursion */
    uint32_t U_rows[MAX_NI][MAX_A];
    int cur_head[MAX_X];
    int cur_taus[MAX_X][MAX_A];
} FacetCanonCtx;

static void fc_eval_inner_leaf(FacetCanonCtx *ctx) {
    int Xi = ctx->Xi;
    int Ai = ctx->Ai;
    int n_rows = ctx->n_rows_i;
    int row_order[MAX_NI];
    for (int r = 0; r < n_rows; r++) {
        int idx = 0;
        for (int k = 0; k < Xi - 1; k++) {
            idx += ctx->cur_taus[k][ctx->pref_tuples[r][k]] * ctx->pref_pows[k];
        }
        row_order[r] = idx;
    }

    uint32_t cols[MAX_A][MAX_NI];
    for (int a = 0; a < Ai; a++) {
        for (int r = 0; r < n_rows; r++) {
            cols[a][r] = ctx->U_rows[row_order[r]][a];
        }
    }

    /* Sort the Ai columns in descending lexicographic order */
    for (int a = 1; a < Ai; a++) {
        uint32_t key[MAX_NI];
        memcpy(key, cols[a], (size_t)n_rows * sizeof(uint32_t));
        int k = a - 1;
        while (k >= 0) {
            int less = 0;
            for (int r = 0; r < n_rows; r++) {
                if (cols[k][r] != key[r]) { less = (cols[k][r] < key[r]); break; }
            }
            if (!less) break;
            memcpy(cols[k + 1], cols[k], (size_t)n_rows * sizeof(uint32_t));
            k--;
        }
        memcpy(cols[k + 1], key, (size_t)n_rows * sizeof(uint32_t));
    }

    int cmp = 0;
    if (!ctx->has_mat) {
        cmp = 1;
    } else {
        for (int r = 0; r < n_rows && cmp == 0; r++) {
            int base = r * Ai;
            for (int a = 0; a < Ai; a++) {
                uint32_t v = cols[a][r];
                uint32_t bv = ctx->best_mat[base + a];
                if (v != bv) { cmp = (v > bv) ? 1 : -1; break; }
            }
        }
    }
    if (cmp < 0) return;

    int64_t mult = 1;
    int run = 1;
    for (int a = 1; a < Ai; a++) {
        int eq = 1;
        for (int r = 0; r < n_rows; r++) {
            if (cols[a][r] != cols[a - 1][r]) { eq = 0; break; }
        }
        if (eq) run++;
        else { mult *= FACT[run]; run = 1; }
    }
    mult *= FACT[run];

    if (cmp > 0) {
        for (int r = 0; r < n_rows; r++) {
            int base = r * Ai;
            for (int a = 0; a < Ai; a++) ctx->best_mat[base + a] = cols[a][r];
        }
        ctx->has_mat = 1;
        ctx->stab = mult;
    } else {
        ctx->stab += mult;
    }
}

static void fc_rec_inner_taus(FacetCanonCtx *ctx, int k) {
    if (k >= ctx->Xi - 1 || k >= MAX_X) {
        fc_eval_inner_leaf(ctx);
        return;
    }
    int h = ctx->cur_head[k];
    for (int p = 0; p < ctx->nAi_first; p++) {
        for (int a = 0; a < ctx->Ai; a++) {
            ctx->cur_taus[k][a] = ctx->permsAi_by_first[h][p][a];
        }
        fc_rec_inner_taus(ctx, k + 1);
    }
}

static void fc_process_outer_perm(FacetCanonCtx *ctx, const uint8_t *perm_o) {
    int No = ctx->No;
    int Ni = ctx->Ni;
    int Xi = ctx->Xi;
    int Ai = ctx->Ai;
    int n_rows = ctx->n_rows_i;

    uint32_t col_ints[MAX_NI];
    memset(col_ints, 0, (size_t)Ni * sizeof(uint32_t));
    for (int r = 0; r < No; r++) {
        uint32_t w = 1U << (No - 1 - r);
        const uint8_t *mr = &ctx->M[(size_t)perm_o[r] * (size_t)Ni];
        for (int c = 0; c < Ni; c++) {
            if (mr[c]) col_ints[c] |= w;
        }
    }

    int sig[MAX_X];
    for (int k = 0; k < Xi; k++) sig[k] = k;
    do {
        int pows_sig[MAX_X];
        for (int k = 0; k < Xi; k++) pows_sig[k] = ctx->i_pows[sig[k]];
        int last_pow = pows_sig[Xi - 1];

        uint32_t sorted_rows[MAX_NI][MAX_A];
        uint32_t max_r0[MAX_A] = {0};
        for (int r = 0; r < n_rows; r++) {
            int base = 0;
            for (int k = 0; k < Xi - 1; k++) base += ctx->pref_tuples[r][k] * pows_sig[k];
            for (int a = 0; a < Ai; a++) {
                uint32_t v = col_ints[base + a * last_pow];
                ctx->U_rows[r][a] = v;
                sorted_rows[r][a] = v;
            }
            sort_u32_desc(sorted_rows[r], Ai);
            if (r == 0) {
                memcpy(max_r0, sorted_rows[0], (size_t)Ai * sizeof(uint32_t));
            } else {
                for (int a = 0; a < Ai; a++) {
                    if (sorted_rows[r][a] != max_r0[a]) {
                        if (sorted_rows[r][a] > max_r0[a]) {
                            memcpy(max_r0, sorted_rows[r], (size_t)Ai * sizeof(uint32_t));
                        }
                        break;
                    }
                }
            }
        }

        if (ctx->has_mat) {
            int lt = 0;
            for (int a = 0; a < Ai; a++) {
                if (max_r0[a] != ctx->best_mat[a]) {
                    lt = (max_r0[a] < ctx->best_mat[a]);
                    break;
                }
            }
            if (lt) continue;
        }

        for (int r = 0; r < n_rows; r++) {
            int eq = 1;
            for (int a = 0; a < Ai; a++) {
                if (sorted_rows[r][a] != max_r0[a]) { eq = 0; break; }
            }
            if (!eq) continue;
            for (int k = 0; k < Xi - 1; k++) ctx->cur_head[k] = ctx->pref_tuples[r][k];
            fc_rec_inner_taus(ctx, 0);
        }
    } while (next_perm(sig, Xi));
}

static void fc_rec_outer(
    FacetCanonCtx *ctx,
    const int *sig_o,
    int k,
    int cur_taus_o[MAX_X][MAX_A],
    int pass
) {
    if (k == ctx->Xo) {
        uint8_t perm_o[MAX_NO];
        int pows_sig[MAX_X];
        for (int i = 0; i < ctx->Xo; i++) pows_sig[i] = ctx->o_pows[sig_o[i]];
        for (int r = 0; r < ctx->No; r++) {
            int old_r = 0;
            for (int i = 0; i < ctx->Xo; i++) {
                old_r += cur_taus_o[i][ctx->o_tuples[r][i]] * pows_sig[i];
            }
            perm_o[r] = (uint8_t)old_r;
        }
        if (pass == 0) {
            if (!ctx->has_rs) {
                for (int r = 0; r < ctx->No; r++) ctx->best_rs[r] = ctx->row_sums[perm_o[r]];
                ctx->has_rs = 1;
            } else {
                int cmp = 0;
                for (int r = 0; r < ctx->No; r++) {
                    uint8_t v = ctx->row_sums[perm_o[r]];
                    if (v != ctx->best_rs[r]) { cmp = (v > ctx->best_rs[r]) ? 1 : -1; break; }
                }
                if (cmp > 0) {
                    for (int r = 0; r < ctx->No; r++) ctx->best_rs[r] = ctx->row_sums[perm_o[r]];
                }
            }
        } else {
            for (int r = 0; r < ctx->No; r++) {
                if (ctx->row_sums[perm_o[r]] != ctx->best_rs[r]) return;
            }
            fc_process_outer_perm(ctx, perm_o);
        }
        return;
    }
    for (int p = 0; p < ctx->nAo; p++) {
        for (int a = 0; a < ctx->Ao; a++) cur_taus_o[k][a] = ctx->permsAo[p][a];
        fc_rec_outer(ctx, sig_o, k + 1, cur_taus_o, pass);
    }
}

static int64_t canon_facet_oriented(
    const uint8_t *M,
    int Xo, int Ao,
    int Xi, int Ai,
    uint8_t *out_rs,
    uint32_t *out_mat
) {
    FacetCanonCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.M = M;
    ctx.Xo = Xo; ctx.Ao = Ao; ctx.No = ipow(Ao, Xo);
    ctx.Xi = Xi; ctx.Ai = Ai; ctx.Ni = ipow(Ai, Xi);
    ctx.n_rows_i = ipow(Ai, Xi - 1);

    for (int k = 0; k < Xo; k++) ctx.o_pows[k] = ipow(Ao, Xo - 1 - k);
    for (int k = 0; k < Xi; k++) ctx.i_pows[k] = ipow(Ai, Xi - 1 - k);
    for (int k = 0; k < Xi - 1; k++) ctx.pref_pows[k] = ipow(Ai, Xi - 2 - k);

    for (int r = 0; r < ctx.No; r++) {
        int tmp = r;
        for (int k = Xo - 1; k >= 0; k--) { ctx.o_tuples[r][k] = (uint8_t)(tmp % Ao); tmp /= Ao; }
        uint8_t s = 0;
        const uint8_t *mr = &M[(size_t)r * (size_t)ctx.Ni];
        for (int c = 0; c < ctx.Ni; c++) s += mr[c];
        ctx.row_sums[r] = s;
    }
    for (int r = 0; r < ctx.n_rows_i; r++) {
        int tmp = r;
        for (int k = Xi - 2; k >= 0; k--) { ctx.pref_tuples[r][k] = (uint8_t)(tmp % Ai); tmp /= Ai; }
    }

    int pa[MAX_A];
    for (int i = 0; i < Ao; i++) pa[i] = i;
    ctx.nAo = 0;
    do {
        for (int i = 0; i < Ao; i++) ctx.permsAo[ctx.nAo][i] = pa[i];
        ctx.nAo++;
    } while (next_perm(pa, Ao));

    int pb[MAX_A];
    for (int i = 0; i < Ai; i++) pb[i] = i;
    int counts_first[MAX_A] = {0};
    ctx.nAi = 0;
    do {
        for (int i = 0; i < Ai; i++) ctx.permsAi[ctx.nAi][i] = pb[i];
        int f = pb[0];
        int idx = counts_first[f]++;
        for (int i = 0; i < Ai; i++) ctx.permsAi_by_first[f][idx][i] = pb[i];
        ctx.nAi++;
    } while (next_perm(pb, Ai));
    ctx.nAi_first = counts_first[0];

    int sig_o[MAX_X];
    int cur_taus_o[MAX_X][MAX_A];
    for (int pass = 0; pass < 2; pass++) {
        for (int k = 0; k < Xo; k++) sig_o[k] = k;
        do {
            fc_rec_outer(&ctx, sig_o, 0, cur_taus_o, pass);
        } while (next_perm(sig_o, Xo));
    }

    memcpy(out_rs, ctx.best_rs, (size_t)ctx.No);
    memcpy(out_mat, ctx.best_mat, (size_t)ctx.Ni * sizeof(uint32_t));
    return ctx.stab;
}

int64_t canon_general_facet(
    const uint8_t *inc_bytes,
    int X, int Y, int A, int B,
    uint32_t *out_key,
    int *out_key_len
) {
    int NA = ipow(A, X);
    int NB = ipow(B, Y);
    int64_t gA = party_group_order_c(X, A);
    int64_t gB = party_group_order_c(Y, B);

    if (X == Y && A == B) {
        uint8_t rs0[MAX_NO], rs1[MAX_NO];
        uint32_t mat0[MAX_NI], mat1[MAX_NI];
        int64_t s0 = canon_facet_oriented(inc_bytes, X, A, Y, B, rs0, mat0);

        uint8_t MT[MAX_NO * MAX_NI] = {0};
        for (int r = 0; r < NA; r++)
            for (int c = 0; c < NB; c++)
                MT[c * NA + r] = inc_bytes[r * NB + c];
        int64_t s1 = canon_facet_oriented(MT, Y, B, X, A, rs1, mat1);

        int cmp = 0;
        for (int i = 0; i < NA && cmp == 0; i++)
            if (rs0[i] != rs1[i]) cmp = (rs0[i] > rs1[i]) ? 1 : -1;
        for (int i = 0; i < NB && cmp == 0; i++)
            if (mat0[i] != mat1[i]) cmp = (mat0[i] > mat1[i]) ? 1 : -1;
        *out_key_len = NA + NB;
        if (cmp > 0) {
            for (int i = 0; i < NA; i++) out_key[i] = rs0[i];
            for (int i = 0; i < NB; i++) out_key[NA + i] = mat0[i];
            return s0;
        } else if (cmp < 0) {
            for (int i = 0; i < NA; i++) out_key[i] = rs1[i];
            for (int i = 0; i < NB; i++) out_key[NA + i] = mat1[i];
            return s1;
        } else {
            for (int i = 0; i < NA; i++) out_key[i] = rs0[i];
            for (int i = 0; i < NB; i++) out_key[NA + i] = mat0[i];
            return s0 + s1;
        }
    }

    if (gA <= gB) {
        uint8_t rs0[MAX_NO];
        uint32_t mat0[MAX_NI];
        int64_t s0 = canon_facet_oriented(inc_bytes, X, A, Y, B, rs0, mat0);
        *out_key_len = NA + NB;
        for (int i = 0; i < NA; i++) out_key[i] = rs0[i];
        for (int i = 0; i < NB; i++) out_key[NA + i] = mat0[i];
        return s0;
    } else {
        uint8_t MT[MAX_NO * MAX_NI] = {0};
        for (int r = 0; r < NA; r++)
            for (int c = 0; c < NB; c++)
                MT[c * NA + r] = inc_bytes[r * NB + c];
        uint8_t rs0[MAX_NO];
        uint32_t mat0[MAX_NI];
        int64_t s0 = canon_facet_oriented(MT, Y, B, X, A, rs0, mat0);
        *out_key_len = NB + NA;
        for (int i = 0; i < NB; i++) out_key[i] = rs0[i];
        for (int i = 0; i < NA; i++) out_key[NB + i] = mat0[i];
        return s0;
    }
}

/* -------------------------------------------------------------------------
 * General NS positivity-zero mask canonicalizer under G(X,Y,A,B)
 * T has shape (X*A) x (Y*B).
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *T;
    int Xo, Ao, nR;
    int Xi, Ai, nC;
    uint8_t rs[MAX_NO];
    uint8_t best_rs[MAX_NO];
    int has_rs;
    int permsAo[120][MAX_A];
    int nAo;
    uint32_t best_c[MAX_NO];
    int has_c;
    int64_t stab;
} NsCanonCtx;

static void ns_eval_outer(NsCanonCtx *ctx, const uint8_t *perm_r) {
    int nR = ctx->nR;
    int nC = ctx->nC;
    int Xi = ctx->Xi;
    int Ai = ctx->Ai;

    uint32_t cints[MAX_NO];
    memset(cints, 0, (size_t)nC * sizeof(uint32_t));
    for (int r = 0; r < nR; r++) {
        uint32_t w = 1U << (nR - 1 - r);
        const uint8_t *tr = &ctx->T[(size_t)perm_r[r] * (size_t)nC];
        for (int c = 0; c < nC; c++) {
            if (tr[c]) cints[c] |= w;
        }
    }

    uint32_t blocks[MAX_X][MAX_A];
    int64_t intra_mult = 1;
    for (int y = 0; y < Xi; y++) {
        for (int b = 0; b < Ai; b++) blocks[y][b] = cints[y * Ai + b];
        sort_u32_desc(blocks[y], Ai);
        int run = 1;
        for (int b = 1; b < Ai; b++) {
            if (blocks[y][b] == blocks[y][b - 1]) run++;
            else { intra_mult *= FACT[run]; run = 1; }
        }
        intra_mult *= FACT[run];
    }

    /* Sort the Xi blocks in descending lexicographic order */
    for (int y = 1; y < Xi; y++) {
        uint32_t key[MAX_A];
        for (int b = 0; b < Ai; b++) key[b] = blocks[y][b];
        int k = y - 1;
        while (k >= 0) {
            int less = 0;
            for (int b = 0; b < Ai; b++) {
                if (blocks[k][b] != key[b]) { less = (blocks[k][b] < key[b]); break; }
            }
            if (!less) break;
            for (int b = 0; b < Ai; b++) blocks[k + 1][b] = blocks[k][b];
            k--;
        }
        for (int b = 0; b < Ai; b++) blocks[k + 1][b] = key[b];
    }

    uint32_t cand[MAX_NO];
    for (int y = 0; y < Xi; y++)
        for (int b = 0; b < Ai; b++)
            cand[y * Ai + b] = blocks[y][b];

    int cmp = 1;
    if (ctx->has_c) {
        cmp = 0;
        for (int i = 0; i < nC; i++) {
            if (cand[i] != ctx->best_c[i]) { cmp = (cand[i] > ctx->best_c[i]) ? 1 : -1; break; }
        }
    }
    if (cmp < 0) return;

    int64_t inter_mult = 1;
    int run = 1;
    for (int y = 1; y < Xi; y++) {
        int eq = 1;
        for (int b = 0; b < Ai; b++) {
            if (blocks[y][b] != blocks[y - 1][b]) { eq = 0; break; }
        }
        if (eq) run++;
        else { inter_mult *= FACT[run]; run = 1; }
    }
    inter_mult *= FACT[run];
    int64_t mult = intra_mult * inter_mult;

    if (cmp > 0) {
        memcpy(ctx->best_c, cand, (size_t)nC * sizeof(uint32_t));
        ctx->has_c = 1;
        ctx->stab = mult;
    } else {
        ctx->stab += mult;
    }
}

static void ns_rec_outer(
    NsCanonCtx *ctx,
    const int *sig_o,
    int k,
    uint8_t *perm_r
) {
    if (k == ctx->Xo) {
        ns_eval_outer(ctx, perm_r);
        return;
    }
    int off = sig_o[k] * ctx->Ao;
    for (int p = 0; p < ctx->nAo; p++) {
        int ok = 1;
        for (int a = 0; a < ctx->Ao; a++) {
            int src = off + ctx->permsAo[p][a];
            if (ctx->rs[src] != ctx->best_rs[k * ctx->Ao + a]) { ok = 0; break; }
            perm_r[k * ctx->Ao + a] = (uint8_t)src;
        }
        if (ok) ns_rec_outer(ctx, sig_o, k + 1, perm_r);
    }
}

static int64_t canon_ns_oriented(
    const uint8_t *T,
    int Xo, int Ao,
    int Xi, int Ai,
    uint8_t *out_rs,
    uint32_t *out_c
) {
    NsCanonCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.T = T;
    ctx.Xo = Xo; ctx.Ao = Ao; ctx.nR = Xo * Ao;
    ctx.Xi = Xi; ctx.Ai = Ai; ctx.nC = Xi * Ai;

    for (int r = 0; r < ctx.nR; r++) {
        uint8_t s = 0;
        for (int c = 0; c < ctx.nC; c++) s += T[r * ctx.nC + c];
        ctx.rs[r] = s;
    }

    int pa[MAX_A];
    for (int i = 0; i < Ao; i++) pa[i] = i;
    ctx.nAo = 0;
    do {
        for (int i = 0; i < Ao; i++) ctx.permsAo[ctx.nAo][i] = pa[i];
        ctx.nAo++;
    } while (next_perm(pa, Ao));

    /* Find canonical best_rs by sorting each outer block and sorting blocks descending */
    uint8_t blocks[MAX_X][MAX_A];
    for (int x = 0; x < Xo; x++) {
        for (int a = 0; a < Ao; a++) blocks[x][a] = ctx.rs[x * Ao + a];
        sort_u8_desc(blocks[x], Ao);
    }
    for (int x = 1; x < Xo; x++) {
        uint8_t key[MAX_A];
        for (int a = 0; a < Ao; a++) key[a] = blocks[x][a];
        int k = x - 1;
        while (k >= 0) {
            int less = 0;
            for (int a = 0; a < Ao; a++) {
                if (blocks[k][a] != key[a]) { less = (blocks[k][a] < key[a]); break; }
            }
            if (!less) break;
            for (int a = 0; a < Ao; a++) blocks[k + 1][a] = blocks[k][a];
            k--;
        }
        for (int a = 0; a < Ao; a++) blocks[k + 1][a] = key[a];
    }
    for (int x = 0; x < Xo; x++)
        for (int a = 0; a < Ao; a++)
            ctx.best_rs[x * Ao + a] = blocks[x][a];
    ctx.has_rs = 1;

    int sig_o[MAX_X];
    for (int k = 0; k < Xo; k++) sig_o[k] = k;
    uint8_t perm_r[MAX_NO];
    do {
        /* Quick check: sorted block sig_o[k] must equal best_rs block k */
        int ok = 1;
        for (int k = 0; k < Xo; k++) {
            uint8_t tmp[MAX_A];
            for (int a = 0; a < Ao; a++) tmp[a] = ctx.rs[sig_o[k] * Ao + a];
            sort_u8_desc(tmp, Ao);
            for (int a = 0; a < Ao; a++) {
                if (tmp[a] != ctx.best_rs[k * Ao + a]) { ok = 0; break; }
            }
            if (!ok) break;
        }
        if (ok) ns_rec_outer(&ctx, sig_o, 0, perm_r);
    } while (next_perm(sig_o, Xo));

    memcpy(out_rs, ctx.best_rs, (size_t)ctx.nR);
    memcpy(out_c, ctx.best_c, (size_t)ctx.nC * sizeof(uint32_t));
    return ctx.stab;
}

int64_t canon_general_ns_mask(
    const uint8_t *T,
    int X, int Y, int A, int B,
    uint32_t *out_key,
    int *out_key_len
) {
    int nR = X * A;
    int nC = Y * B;
    int64_t gA = party_group_order_c(X, A);
    int64_t gB = party_group_order_c(Y, B);

    if (X == Y && A == B) {
        uint8_t rs0[MAX_NO], rs1[MAX_NO];
        uint32_t c0[MAX_NO], c1[MAX_NO];
        int64_t s0 = canon_ns_oriented(T, X, A, Y, B, rs0, c0);
        uint8_t TT[MAX_NO * MAX_NO] = {0};
        for (int r = 0; r < nR; r++)
            for (int c = 0; c < nC; c++)
                TT[c * nR + r] = T[r * nC + c];
        int64_t s1 = canon_ns_oriented(TT, Y, B, X, A, rs1, c1);
        int cmp = 0;
        for (int i = 0; i < nR && cmp == 0; i++) if (rs0[i] != rs1[i]) cmp = (rs0[i] > rs1[i]) ? 1 : -1;
        for (int i = 0; i < nC && cmp == 0; i++) if (c0[i] != c1[i]) cmp = (c0[i] > c1[i]) ? 1 : -1;
        *out_key_len = nR + nC;
        if (cmp > 0) {
            for (int i = 0; i < nR; i++) out_key[i] = rs0[i];
            for (int i = 0; i < nC; i++) out_key[nR + i] = c0[i];
            return s0;
        } else if (cmp < 0) {
            for (int i = 0; i < nR; i++) out_key[i] = rs1[i];
            for (int i = 0; i < nC; i++) out_key[nR + i] = c1[i];
            return s1;
        } else {
            for (int i = 0; i < nR; i++) out_key[i] = rs0[i];
            for (int i = 0; i < nC; i++) out_key[nR + i] = c0[i];
            return s0 + s1;
        }
    }

    if (gA <= gB) {
        uint8_t rs0[MAX_NO];
        uint32_t c0[MAX_NO];
        int64_t s0 = canon_ns_oriented(T, X, A, Y, B, rs0, c0);
        *out_key_len = nR + nC;
        for (int i = 0; i < nR; i++) out_key[i] = rs0[i];
        for (int i = 0; i < nC; i++) out_key[nR + i] = c0[i];
        return s0;
    } else {
        uint8_t TT[MAX_NO * MAX_NO] = {0};
        for (int r = 0; r < nR; r++)
            for (int c = 0; c < nC; c++)
                TT[c * nR + r] = T[r * nC + c];
        uint8_t rs0[MAX_NO];
        uint32_t c0[MAX_NO];
        int64_t s0 = canon_ns_oriented(TT, Y, B, X, A, rs0, c0);
        *out_key_len = nC + nR;
        for (int i = 0; i < nC; i++) out_key[i] = rs0[i];
        for (int i = 0; i < nR; i++) out_key[nC + i] = c0[i];
        return s0;
    }
}

/* -------------------------------------------------------------------------
 * Exact Stabilizer Subgroup Builder (emits both vertex and positivity inv perms)
 * ------------------------------------------------------------------------- */

typedef struct {
    int X, Y, A, B;
    int NA, NB, N, M;
    int swap_orient; /* 0: outer=Alice, inner=Bob; 1: outer=Bob, inner=Alice */
    int p_swap;      /* 0: no party swap; 1: party swap (only when X==Y && A==B) */
    const uint8_t *M_src;  /* shape No x Ni: source matrix to be permuted */
    const uint8_t *M_tgt;  /* shape No x Ni: target matrix to match */
    int Xo, Ao, No;
    int Xi, Ai, Ni, n_rows_i;
    int o_pows[MAX_X];
    int i_pows[MAX_X];
    int pref_pows[MAX_X];
    uint8_t o_tuples[MAX_NO][MAX_X];
    uint8_t i_tuples[MAX_NI][MAX_X];
    uint8_t pref_tuples[MAX_NI][MAX_X];
    int permsAo[120][MAX_A];
    int nAo;
    int permsAi[120][MAX_A];
    int nAi;
    uint8_t rs_src[MAX_NO];
    uint8_t rs_tgt[MAX_NO];
    uint32_t tgt_cols[MAX_NI];
    uint32_t T_rows[MAX_NI][MAX_A];
    uint32_t sorted_T[MAX_NI][MAX_A];
    uint32_t U_rows[MAX_NI][MAX_A];
    uint32_t sorted_U[MAX_NI][MAX_A];
    /* current outer transform */
    int cur_sig_o[MAX_X];
    int cur_taus_o[MAX_X][MAX_A];
    uint8_t cur_perm_o[MAX_NO];
    /* current inner transform */
    int cur_sig_i[MAX_X];
    int cur_taus_i[MAX_X][MAX_A];
    /* output buffers */
    uint16_t *out_v;
    uint16_t *out_pos;
    int max_perms;
    int64_t count;
    int overflow;
} StabCtx;

static void stab_emit(StabCtx *ctx) {
    if (ctx->count >= ctx->max_perms) {
        ctx->overflow = 1;
        return;
    }
    int Xi = ctx->Xi, Ni = ctx->Ni;
    int pows_sig_i[MAX_X];
    for (int k = 0; k < Xi; k++) pows_sig_i[k] = ctx->i_pows[ctx->cur_sig_i[k]];
    uint8_t perm_i[MAX_NI];
    for (int c = 0; c < Ni; c++) {
        int old_c = 0;
        for (int k = 0; k < Xi; k++) {
            old_c += ctx->cur_taus_i[k][ctx->i_tuples[c][k]] * pows_sig_i[k];
        }
        perm_i[c] = (uint8_t)old_c;
    }

    uint16_t *vp = &ctx->out_v[(size_t)ctx->count * (size_t)ctx->N];
    uint16_t *pp = &ctx->out_pos[(size_t)ctx->count * (size_t)ctx->M];
    int X = ctx->X, Y = ctx->Y, A = ctx->A, B = ctx->B;
    int NA = ctx->NA, NB = ctx->NB;

    if (ctx->p_swap == 0) {
        const uint8_t *pA = ctx->swap_orient ? perm_i : ctx->cur_perm_o;
        const uint8_t *pB = ctx->swap_orient ? ctx->cur_perm_o : perm_i;
        const int *sA = ctx->swap_orient ? ctx->cur_sig_i : ctx->cur_sig_o;
        const int *sB = ctx->swap_orient ? ctx->cur_sig_o : ctx->cur_sig_i;
        int (*tA)[MAX_A] = ctx->swap_orient ? ctx->cur_taus_i : ctx->cur_taus_o;
        int (*tB)[MAX_A] = ctx->swap_orient ? ctx->cur_taus_o : ctx->cur_taus_i;

        for (int r = 0; r < NA; r++) {
            uint16_t base = (uint16_t)pA[r] * (uint16_t)NB;
            for (int c = 0; c < NB; c++) {
                vp[r * NB + c] = base + (uint16_t)pB[c];
            }
        }
        for (int x = 0; x < X; x++) {
            int ox = sA[x];
            for (int y = 0; y < Y; y++) {
                int oy = sB[y];
                int base_new = (x * Y + y) * A * B;
                int base_old = (ox * Y + oy) * A * B;
                for (int a = 0; a < A; a++) {
                    int oa = tA[x][a];
                    for (int b = 0; b < B; b++) {
                        int ob = tB[y][b];
                        pp[base_new + a * B + b] = (uint16_t)(base_old + oa * B + ob);
                    }
                }
            }
        }
    } else {
        /* Party swap (only when X==Y && A==B, swap_orient==0):
         * M_src = M^T, M_tgt = M, so M_src[p_o[r]][p_i[c]] == M[p_i[c]][p_o[r]] == M[r][c].
         * New Alice (row r, setting x, outcome a) pulls from old Bob (col p_o[r], s_o[x], t_o[x][a]).
         * New Bob   (col c, setting y, outcome b) pulls from old Alice (row p_i[c], s_i[y], t_i[y][b]).
         */
        const uint8_t *pB_from_a = ctx->cur_perm_o;
        const uint8_t *pA_from_b = perm_i;
        const int *sB_from_a = ctx->cur_sig_o;
        const int *sA_from_b = ctx->cur_sig_i;
        int (*tB_from_a)[MAX_A] = ctx->cur_taus_o;
        int (*tA_from_b)[MAX_A] = ctx->cur_taus_i;

        for (int r = 0; r < NA; r++) {
            for (int c = 0; c < NB; c++) {
                vp[r * NB + c] = (uint16_t)pA_from_b[c] * (uint16_t)NB + (uint16_t)pB_from_a[r];
            }
        }
        for (int x = 0; x < X; x++) {
            int oy = sB_from_a[x];
            for (int y = 0; y < Y; y++) {
                int ox = sA_from_b[y];
                int base_new = (x * Y + y) * A * B;
                int base_old = (ox * Y + oy) * A * B;
                for (int a = 0; a < A; a++) {
                    int ob = tB_from_a[x][a];
                    for (int b = 0; b < B; b++) {
                        int oa = tA_from_b[y][b];
                        pp[base_new + a * B + b] = (uint16_t)(base_old + oa * B + ob);
                    }
                }
            }
        }
    }
    ctx->count++;
}

static void stab_rec_inner_taus(StabCtx *ctx, int k) {
    if (ctx->overflow) return;
    int Xi = ctx->Xi;
    int Ai = ctx->Ai;
    if (k == Xi - 1) {
        /* Check sorted_U[mapped_r] == sorted_T[r] for all r, and match last axis tau_{Xi-1} */
        int n_rows = ctx->n_rows_i;
        int row_order[MAX_NI];
        for (int r = 0; r < n_rows; r++) {
            int idx = 0;
            for (int j = 0; j < Xi - 1; j++) {
                idx += ctx->cur_taus_i[j][ctx->pref_tuples[r][j]] * ctx->pref_pows[j];
            }
            for (int a = 0; a < Ai; a++) {
                if (ctx->sorted_U[idx][a] != ctx->sorted_T[r][a]) return;
            }
            row_order[r] = idx;
        }
        /* Match all tau_{Xi-1} in S_Ai */
        for (int p = 0; p < ctx->nAi; p++) {
            const int *tau_last = ctx->permsAi[p];
            int ok = 1;
            for (int r = 0; r < n_rows && ok; r++) {
                int src_r = row_order[r];
                for (int a = 0; a < Ai; a++) {
                    if (ctx->U_rows[src_r][tau_last[a]] != ctx->T_rows[r][a]) { ok = 0; break; }
                }
            }
            if (ok) {
                for (int a = 0; a < Ai; a++) ctx->cur_taus_i[Xi - 1][a] = tau_last[a];
                stab_emit(ctx);
                if (ctx->overflow) return;
            }
        }
        return;
    }

    /* Slice-multiset pruning on level k (especially strong for k==0) */
    if (k == 0 && Xi >= 2) {
        /* Precompute sorted multiset of slice_0 for each v in 0..Ai-1 */
        int slice_sz = ipow(Ai, Xi - 1);
        uint32_t sU[MAX_A][MAX_NI], sT[MAX_A][MAX_NI];
        int sub_rows = ipow(Ai, Xi - 2);
        for (int v = 0; v < Ai; v++) {
            int p_u = 0, p_t = 0;
            for (int sr = 0; sr < sub_rows; sr++) {
                int r = v * sub_rows + sr;
                for (int a = 0; a < Ai; a++) {
                    sU[v][p_u++] = ctx->U_rows[r][a];
                    sT[v][p_t++] = ctx->T_rows[r][a];
                }
            }
            sort_u32_desc(sU[v], slice_sz);
            sort_u32_desc(sT[v], slice_sz);
        }
        for (int p = 0; p < ctx->nAi; p++) {
            const int *tau0 = ctx->permsAi[p];
            int ok = 1;
            for (int v = 0; v < Ai && ok; v++) {
                if (memcmp(sU[tau0[v]], sT[v], (size_t)slice_sz * sizeof(uint32_t)) != 0) ok = 0;
            }
            if (!ok) continue;
            for (int a = 0; a < Ai; a++) ctx->cur_taus_i[0][a] = tau0[a];
            stab_rec_inner_taus(ctx, 1);
            if (ctx->overflow) return;
        }
        return;
    }

    if (k == 1 && Xi >= 3) {
        int sub_rows = ipow(Ai, Xi - 3);
        int slice_sz = sub_rows * Ai;
        int stride0 = ipow(Ai, Xi - 2);
        for (int p = 0; p < ctx->nAi; p++) {
            const int *tau1 = ctx->permsAi[p];
            int ok = 1;
            for (int v0 = 0; v0 < Ai && ok; v0++) {
                int sv0 = ctx->cur_taus_i[0][v0];
                for (int v1 = 0; v1 < Ai && ok; v1++) {
                    int sv1 = tau1[v1];
                    uint32_t bufU[MAX_NI], bufT[MAX_NI];
                    int pu = 0, pt = 0;
                    for (int sr = 0; sr < sub_rows; sr++) {
                        int rU = sv0 * stride0 + sv1 * sub_rows + sr;
                        int rT = v0 * stride0 + v1 * sub_rows + sr;
                        for (int a = 0; a < Ai; a++) {
                            bufU[pu++] = ctx->U_rows[rU][a];
                            bufT[pt++] = ctx->T_rows[rT][a];
                        }
                    }
                    sort_u32_desc(bufU, slice_sz);
                    sort_u32_desc(bufT, slice_sz);
                    if (memcmp(bufU, bufT, (size_t)slice_sz * sizeof(uint32_t)) != 0) ok = 0;
                }
            }
            if (!ok) continue;
            for (int a = 0; a < Ai; a++) ctx->cur_taus_i[1][a] = tau1[a];
            stab_rec_inner_taus(ctx, 2);
            if (ctx->overflow) return;
        }
        return;
    }

    for (int p = 0; p < ctx->nAi; p++) {
        for (int a = 0; a < Ai; a++) ctx->cur_taus_i[k][a] = ctx->permsAi[p][a];
        stab_rec_inner_taus(ctx, k + 1);
        if (ctx->overflow) return;
    }
}

static void stab_process_outer(StabCtx *ctx) {
    int No = ctx->No, Ni = ctx->Ni, Xi = ctx->Xi, Ai = ctx->Ai, n_rows = ctx->n_rows_i;
    uint32_t col_ints[MAX_NI];
    memset(col_ints, 0, (size_t)Ni * sizeof(uint32_t));
    for (int r = 0; r < No; r++) {
        uint32_t w = 1U << (No - 1 - r);
        const uint8_t *mr = &ctx->M_src[(size_t)ctx->cur_perm_o[r] * (size_t)Ni];
        for (int c = 0; c < Ni; c++) {
            if (mr[c]) col_ints[c] |= w;
        }
    }

    int sig[MAX_X];
    for (int k = 0; k < Xi; k++) sig[k] = k;
    do {
        for (int k = 0; k < Xi; k++) ctx->cur_sig_i[k] = sig[k];
        int pows_sig[MAX_X];
        for (int k = 0; k < Xi; k++) pows_sig[k] = ctx->i_pows[sig[k]];
        int last_pow = pows_sig[Xi - 1];

        for (int r = 0; r < n_rows; r++) {
            int base = 0;
            for (int k = 0; k < Xi - 1; k++) base += ctx->pref_tuples[r][k] * pows_sig[k];
            for (int a = 0; a < Ai; a++) {
                uint32_t v = col_ints[base + a * last_pow];
                ctx->U_rows[r][a] = v;
                ctx->sorted_U[r][a] = v;
            }
            sort_u32_desc(ctx->sorted_U[r], Ai);
        }
        stab_rec_inner_taus(ctx, 0);
        if (ctx->overflow) return;
    } while (next_perm(sig, Xi));
}

static void stab_rec_outer(StabCtx *ctx, int k) {
    if (ctx->overflow) return;
    if (k == ctx->Xo) {
        int pows_sig[MAX_X];
        for (int i = 0; i < ctx->Xo; i++) pows_sig[i] = ctx->o_pows[ctx->cur_sig_o[i]];
        for (int r = 0; r < ctx->No; r++) {
            int old_r = 0;
            for (int i = 0; i < ctx->Xo; i++) {
                old_r += ctx->cur_taus_o[i][ctx->o_tuples[r][i]] * pows_sig[i];
            }
            if (ctx->rs_src[old_r] != ctx->rs_tgt[r]) return;
            ctx->cur_perm_o[r] = (uint8_t)old_r;
        }
        stab_process_outer(ctx);
        return;
    }
    for (int p = 0; p < ctx->nAo; p++) {
        for (int a = 0; a < ctx->Ao; a++) ctx->cur_taus_o[k][a] = ctx->permsAo[p][a];
        stab_rec_outer(ctx, k + 1);
        if (ctx->overflow) return;
    }
}

static void stab_run_orientation(
    StabCtx *ctx,
    const uint8_t *M_src,
    const uint8_t *M_tgt,
    int Xo, int Ao,
    int Xi, int Ai,
    int swap_orient,
    int p_swap
) {
    ctx->M_src = M_src;
    ctx->M_tgt = M_tgt;
    ctx->Xo = Xo; ctx->Ao = Ao; ctx->No = ipow(Ao, Xo);
    ctx->Xi = Xi; ctx->Ai = Ai; ctx->Ni = ipow(Ai, Xi);
    ctx->n_rows_i = ipow(Ai, Xi - 1);
    ctx->swap_orient = swap_orient;
    ctx->p_swap = p_swap;

    for (int k = 0; k < Xo; k++) ctx->o_pows[k] = ipow(Ao, Xo - 1 - k);
    for (int k = 0; k < Xi; k++) ctx->i_pows[k] = ipow(Ai, Xi - 1 - k);
    for (int k = 0; k < Xi - 1; k++) ctx->pref_pows[k] = ipow(Ai, Xi - 2 - k);

    for (int r = 0; r < ctx->No; r++) {
        int tmp = r;
        for (int k = Xo - 1; k >= 0; k--) { ctx->o_tuples[r][k] = (uint8_t)(tmp % Ao); tmp /= Ao; }
        uint8_t ss = 0, st = 0;
        for (int c = 0; c < ctx->Ni; c++) {
            ss += M_src[r * ctx->Ni + c];
            st += M_tgt[r * ctx->Ni + c];
        }
        ctx->rs_src[r] = ss;
        ctx->rs_tgt[r] = st;
    }
    for (int c = 0; c < ctx->Ni; c++) {
        int tmp = c;
        for (int k = Xi - 1; k >= 0; k--) { ctx->i_tuples[c][k] = (uint8_t)(tmp % Ai); tmp /= Ai; }
    }
    for (int r = 0; r < ctx->n_rows_i; r++) {
        int tmp = r;
        for (int k = Xi - 2; k >= 0; k--) { ctx->pref_tuples[r][k] = (uint8_t)(tmp % Ai); tmp /= Ai; }
    }

    memset(ctx->tgt_cols, 0, (size_t)ctx->Ni * sizeof(uint32_t));
    for (int r = 0; r < ctx->No; r++) {
        uint32_t w = 1U << (ctx->No - 1 - r);
        for (int c = 0; c < ctx->Ni; c++) {
            if (M_tgt[r * ctx->Ni + c]) ctx->tgt_cols[c] |= w;
        }
    }
    for (int r = 0; r < ctx->n_rows_i; r++) {
        for (int a = 0; a < Ai; a++) {
            uint32_t v = ctx->tgt_cols[r * Ai + a];
            ctx->T_rows[r][a] = v;
            ctx->sorted_T[r][a] = v;
        }
        sort_u32_desc(ctx->sorted_T[r], Ai);
    }

    int pa[MAX_A];
    for (int i = 0; i < Ao; i++) pa[i] = i;
    ctx->nAo = 0;
    do {
        for (int i = 0; i < Ao; i++) ctx->permsAo[ctx->nAo][i] = pa[i];
        ctx->nAo++;
    } while (next_perm(pa, Ao));

    int pb[MAX_A];
    for (int i = 0; i < Ai; i++) pb[i] = i;
    ctx->nAi = 0;
    do {
        for (int i = 0; i < Ai; i++) ctx->permsAi[ctx->nAi][i] = pb[i];
        ctx->nAi++;
    } while (next_perm(pb, Ai));

    int sig_o[MAX_X];
    for (int k = 0; k < Xo; k++) sig_o[k] = k;
    do {
        for (int k = 0; k < Xo; k++) ctx->cur_sig_o[k] = sig_o[k];
        stab_rec_outer(ctx, 0);
        if (ctx->overflow) return;
    } while (next_perm(sig_o, Xo));
}

int64_t build_stabilizer_general(
    const uint8_t *inc_bytes,
    int X, int Y, int A, int B,
    uint16_t *out_v_perms,
    uint16_t *out_pos_perms,
    int max_perms
) {
    StabCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.X = X; ctx.Y = Y; ctx.A = A; ctx.B = B;
    ctx.NA = ipow(A, X);
    ctx.NB = ipow(B, Y);
    ctx.N = ctx.NA * ctx.NB;
    ctx.M = X * Y * A * B;
    ctx.out_v = out_v_perms;
    ctx.out_pos = out_pos_perms;
    ctx.max_perms = max_perms;

    int64_t gA = party_group_order_c(X, A);
    int64_t gB = party_group_order_c(Y, B);

    if (X == Y && A == B) {
        stab_run_orientation(&ctx, inc_bytes, inc_bytes, X, A, Y, B, 0, 0);
        if (ctx.overflow) return -1;
        uint8_t MT[MAX_NO * MAX_NI];
        for (int r = 0; r < ctx.NA; r++)
            for (int c = 0; c < ctx.NB; c++)
                MT[c * ctx.NA + r] = inc_bytes[r * ctx.NB + c];
        stab_run_orientation(&ctx, MT, inc_bytes, X, A, Y, B, 0, 1);
        if (ctx.overflow) return -1;
        return ctx.count;
    }

    if (gA <= gB) {
        stab_run_orientation(&ctx, inc_bytes, inc_bytes, X, A, Y, B, 0, 0);
    } else {
        uint8_t MT[MAX_NO * MAX_NI];
        for (int r = 0; r < ctx.NA; r++)
            for (int c = 0; c < ctx.NB; c++)
                MT[c * ctx.NA + r] = inc_bytes[r * ctx.NB + c];
        stab_run_orientation(&ctx, MT, MT, Y, B, X, A, 1, 0);
    }
    if (ctx.overflow) return -1;
    return ctx.count;
}

/* -------------------------------------------------------------------------
 * Fast exact __int128 NS ray-shooting + canonicalization (with automatic
 * fallback flag if any intermediate exceeds safe 60-bit range).
 * ------------------------------------------------------------------------- */

void batch_shoot_ns_face_rays(
    const int64_t *rays,
    int K,
    int dim,
    const int64_t *A_pos,
    const int64_t *slacks,
    const uint8_t *nonzero_pos,
    const uint8_t *z_mask,
    int M,
    int n_words_pos,
    const uint16_t *H_pos,
    int n_perms,
    uint64_t *out_keys,
    int32_t *out_stabs,
    int64_t *out_best_s,
    int64_t *out_best_u,
    int32_t *out_fallback
) {
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
    if (max_threads > 3) max_threads = 3;
    if (max_threads < 1) max_threads = 1;
#endif
    int use_threads = (K >= 64 && max_threads > 1) ? max_threads : 1;
    const int64_t SAFE_LIM = (1LL << 60);
    const unsigned __int128 INT128_MAX_U = (((unsigned __int128)1) << 127) - 1;
    const unsigned __int128 max_prod = (dim > 0) ? (INT128_MAX_U / (unsigned __int128)(unsigned int)dim) : 0;

    uint64_t a_row_max[128];
    for (int j = 0; j < M; j++) {
        uint64_t ma = 0;
        if (nonzero_pos[j]) {
            const int64_t *arow = &A_pos[(size_t)j * (size_t)dim];
            for (int c = 0; c < dim; c++) {
                uint64_t v = (arow[c] < 0) ? (uint64_t)(-(arow[c] + 1)) + 1ULL : (uint64_t)arow[c];
                if (v > ma) ma = v;
            }
        }
        a_row_max[j] = ma;
    }

#pragma omp parallel for num_threads(use_threads) schedule(dynamic, 32)
    for (int r = 0; r < K; r++) {
        const int64_t *dvec = &rays[(size_t)r * (size_t)dim];
        uint64_t d_max = 0;
        for (int c = 0; c < dim; c++) {
            uint64_t v = (dvec[c] < 0) ? (uint64_t)(-(dvec[c] + 1)) + 1ULL : (uint64_t)dvec[c];
            if (v > d_max) d_max = v;
        }
        int64_t dots[128];
        int fb = 0;
        int64_t best_s = 0;
        int64_t best_u = 0;
        int has_best = 0;

        for (int j = 0; j < M; j++) {
            if (!nonzero_pos[j]) { dots[j] = 0; continue; }
            if ((unsigned __int128)a_row_max[j] * (unsigned __int128)d_max > max_prod) { fb = 1; break; }
            const int64_t *arow = &A_pos[(size_t)j * (size_t)dim];
            __int128 acc = 0;
            for (int c = 0; c < dim; c++) acc += (__int128)arow[c] * (__int128)dvec[c];
            if (acc >= SAFE_LIM || acc <= -SAFE_LIM) { fb = 1; break; }
            int64_t dj = (int64_t)acc;
            dots[j] = dj;
            if (!z_mask[j] && dj > 0) {
                int64_t sj = slacks[j];
                if (sj >= SAFE_LIM || sj <= 0) { fb = 1; break; }
                if (!has_best || ((__int128)sj * (__int128)best_u < (__int128)best_s * (__int128)dj)) {
                    best_s = sj;
                    best_u = dj;
                    has_best = 1;
                }
            }
        }
        if (fb || !has_best) {
            out_fallback[r] = 1;
            out_stabs[r] = 0;
            out_best_s[r] = 0;
            out_best_u[r] = 0;
            continue;
        }
        uint64_t nz[MAX_WORDS];
        for (int w = 0; w < n_words_pos; w++) nz[w] = 0;
        for (int j = 0; j < M; j++) {
            if (!nonzero_pos[j]) continue;
            if (z_mask[j]) {
                if (dots[j] == 0) set_bit(nz, j);
            } else if (dots[j] > 0) {
                if ((__int128)slacks[j] * (__int128)best_u == (__int128)best_s * (__int128)dots[j]) {
                    set_bit(nz, j);
                }
            }
        }
        uint64_t best_key[MAX_WORDS];
        int st = canon_under_subgroup_u16(nz, n_words_pos, H_pos, n_perms, M, best_key);
        for (int w = 0; w < n_words_pos; w++) out_keys[(size_t)r * (size_t)n_words_pos + w] = best_key[w];
        out_stabs[r] = st;
        out_best_s[r] = best_s;
        out_best_u[r] = best_u;
        out_fallback[r] = 0;
    }
}

void batch_shoot_ns_global_rays(
    const int64_t *rays,
    int K,
    int dim,
    const int64_t *A_pos,
    const int64_t *slacks,
    const uint8_t *z_mask,
    const int32_t *pos_to_flat,
    int X, int Y, int A, int B,
    uint32_t *out_keys,
    int key_stride,
    int64_t *out_stabs,
    int64_t *out_best_s,
    int64_t *out_best_u,
    int32_t *out_fallback
) {
    int M = X * Y * A * B;
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
    if (max_threads > 3) max_threads = 3;
    if (max_threads < 1) max_threads = 1;
#endif
    int use_threads = (K >= 64 && max_threads > 1) ? max_threads : 1;
    const int64_t SAFE_LIM = (1LL << 60);
    const unsigned __int128 INT128_MAX_U = (((unsigned __int128)1) << 127) - 1;
    const unsigned __int128 max_prod = (dim > 0) ? (INT128_MAX_U / (unsigned __int128)(unsigned int)dim) : 0;

    uint64_t a_row_max[128];
    for (int j = 0; j < M; j++) {
        uint64_t ma = 0;
        const int64_t *arow = &A_pos[(size_t)j * (size_t)dim];
        for (int c = 0; c < dim; c++) {
            uint64_t v = (arow[c] < 0) ? (uint64_t)(-(arow[c] + 1)) + 1ULL : (uint64_t)arow[c];
            if (v > ma) ma = v;
        }
        a_row_max[j] = ma;
    }

#pragma omp parallel for num_threads(use_threads) schedule(dynamic, 32)
    for (int r = 0; r < K; r++) {
        const int64_t *dvec = &rays[(size_t)r * (size_t)dim];
        uint64_t d_max = 0;
        for (int c = 0; c < dim; c++) {
            uint64_t v = (dvec[c] < 0) ? (uint64_t)(-(dvec[c] + 1)) + 1ULL : (uint64_t)dvec[c];
            if (v > d_max) d_max = v;
        }
        int64_t dots[128];
        int fb = 0;
        int64_t best_s = 0;
        int64_t best_u = 0;
        int has_best = 0;

        for (int j = 0; j < M; j++) {
            if ((unsigned __int128)a_row_max[j] * (unsigned __int128)d_max > max_prod) { fb = 1; break; }
            const int64_t *arow = &A_pos[(size_t)j * (size_t)dim];
            __int128 acc = 0;
            for (int c = 0; c < dim; c++) acc += (__int128)arow[c] * (__int128)dvec[c];
            if (acc >= SAFE_LIM || acc <= -SAFE_LIM) { fb = 1; break; }
            int64_t dj = (int64_t)acc;
            dots[j] = dj;
            if (!z_mask[j] && dj > 0) {
                int64_t sj = slacks[j];
                if (sj >= SAFE_LIM || sj <= 0) { fb = 1; break; }
                if (!has_best || ((__int128)sj * (__int128)best_u < (__int128)best_s * (__int128)dj)) {
                    best_s = sj;
                    best_u = dj;
                    has_best = 1;
                }
            }
        }
        if (fb || !has_best) {
            out_fallback[r] = 1;
            out_stabs[r] = 0;
            out_best_s[r] = 0;
            out_best_u[r] = 0;
            continue;
        }
        uint8_t T[128];
        memset(T, 0, (size_t)M);
        for (int j = 0; j < M; j++) {
            int act = 0;
            if (z_mask[j]) {
                if (dots[j] == 0) act = 1;
            } else if (dots[j] > 0) {
                if ((__int128)slacks[j] * (__int128)best_u == (__int128)best_s * (__int128)dots[j]) {
                    act = 1;
                }
            }
            if (act) T[pos_to_flat[j]] = 1;
        }
        int klen = 0;
        int64_t st = canon_general_ns_mask(T, X, Y, A, B, &out_keys[(size_t)r * (size_t)key_stride], &klen);
        out_stabs[r] = st;
        out_best_s[r] = best_s;
        out_best_u[r] = best_u;
        out_fallback[r] = 0;
    }
}

/* -------------------------------------------------------------------------
 * Exact NS Stabilizer Builder (emits positivity inverse permutations uint16_t[M])
 * ------------------------------------------------------------------------- */

typedef struct {
    int X, Y, A, B, M;
    int Xo, Ao, nR;
    int Xi, Ai, nC;
    int swap_orient;
    int p_swap;
    const uint8_t *T_src;
    uint8_t rs_src[MAX_NO];
    uint8_t rs_tgt[MAX_NO];
    uint32_t tgt_cints[MAX_NO];
    int permsAo[120][MAX_A];
    int nAo;
    int permsAi[120][MAX_A];
    int nAi;
    int cur_sig_o[MAX_X];
    int cur_taus_o[MAX_X][MAX_A];
    uint8_t cur_perm_r[MAX_NO];
    int cur_sig_i[MAX_X];
    int cur_taus_i[MAX_X][MAX_A];
    int blk_matches[MAX_X][120];
    int blk_nmatch[MAX_X];
    uint16_t *out_pos;
    int max_perms;
    int64_t count;
    int overflow;
} NsStabCtx;

static void ns_stab_emit(NsStabCtx *ctx) {
    if (ctx->count >= ctx->max_perms) {
        ctx->overflow = 1;
        return;
    }
    uint16_t *pp = &ctx->out_pos[(size_t)ctx->count * (size_t)ctx->M];
    int X = ctx->X, Y = ctx->Y, A = ctx->A, B = ctx->B;
    if (ctx->p_swap == 0) {
        const int *sA = ctx->swap_orient ? ctx->cur_sig_i : ctx->cur_sig_o;
        const int *sB = ctx->swap_orient ? ctx->cur_sig_o : ctx->cur_sig_i;
        int (*tA)[MAX_A] = ctx->swap_orient ? ctx->cur_taus_i : ctx->cur_taus_o;
        int (*tB)[MAX_A] = ctx->swap_orient ? ctx->cur_taus_o : ctx->cur_taus_i;
        for (int x = 0; x < X; x++) {
            int ox = sA[x];
            for (int y = 0; y < Y; y++) {
                int oy = sB[y];
                int bn = (x * Y + y) * A * B;
                int bo = (ox * Y + oy) * A * B;
                for (int a = 0; a < A; a++) {
                    int oa = tA[x][a];
                    for (int b = 0; b < B; b++) {
                        pp[bn + a * B + b] = (uint16_t)(bo + oa * B + tB[y][b]);
                    }
                }
            }
        }
    } else {
        const int *sB_from_a = ctx->cur_sig_o;
        const int *sA_from_b = ctx->cur_sig_i;
        int (*tB_from_a)[MAX_A] = ctx->cur_taus_o;
        int (*tA_from_b)[MAX_A] = ctx->cur_taus_i;
        for (int x = 0; x < X; x++) {
            int oy = sB_from_a[x];
            for (int y = 0; y < Y; y++) {
                int ox = sA_from_b[y];
                int bn = (x * Y + y) * A * B;
                int bo = (ox * Y + oy) * A * B;
                for (int a = 0; a < A; a++) {
                    int ob = tB_from_a[x][a];
                    for (int b = 0; b < B; b++) {
                        pp[bn + a * B + b] = (uint16_t)(bo + tA_from_b[y][b] * B + ob);
                    }
                }
            }
        }
    }
    ctx->count++;
}

static void ns_stab_rec_inner(NsStabCtx *ctx, int k) {
    if (ctx->overflow) return;
    if (k >= ctx->Xi || k >= MAX_X) {
        ns_stab_emit(ctx);
        return;
    }
    for (int m = 0; m < ctx->blk_nmatch[k]; m++) {
        int p = ctx->blk_matches[k][m];
        for (int b = 0; b < ctx->Ai; b++) ctx->cur_taus_i[k][b] = ctx->permsAi[p][b];
        ns_stab_rec_inner(ctx, k + 1);
        if (ctx->overflow) return;
    }
}

static void ns_stab_process_outer(NsStabCtx *ctx) {
    int nR = ctx->nR, nC = ctx->nC, Xi = ctx->Xi, Ai = ctx->Ai;
    uint32_t cints[MAX_NO];
    memset(cints, 0, (size_t)nC * sizeof(uint32_t));
    for (int r = 0; r < nR; r++) {
        uint32_t w = 1U << (nR - 1 - r);
        const uint8_t *tr = &ctx->T_src[(size_t)ctx->cur_perm_r[r] * (size_t)nC];
        for (int c = 0; c < nC; c++) if (tr[c]) cints[c] |= w;
    }
    int sig[MAX_X];
    for (int k = 0; k < Xi; k++) sig[k] = k;
    do {
        int all_ok = 1;
        for (int k = 0; k < Xi; k++) {
            int off_src = sig[k] * Ai;
            int off_tgt = k * Ai;
            int nm = 0;
            for (int p = 0; p < ctx->nAi; p++) {
                int ok = 1;
                for (int b = 0; b < Ai; b++) {
                    if (cints[off_src + ctx->permsAi[p][b]] != ctx->tgt_cints[off_tgt + b]) { ok = 0; break; }
                }
                if (ok) ctx->blk_matches[k][nm++] = p;
            }
            ctx->blk_nmatch[k] = nm;
            if (nm == 0) { all_ok = 0; break; }
        }
        if (all_ok) {
            for (int k = 0; k < Xi; k++) ctx->cur_sig_i[k] = sig[k];
            ns_stab_rec_inner(ctx, 0);
            if (ctx->overflow) return;
        }
    } while (next_perm(sig, Xi));
}

static void ns_stab_rec_outer(NsStabCtx *ctx, int k) {
    if (ctx->overflow) return;
    if (k >= ctx->Xo || k >= MAX_X) {
        ns_stab_process_outer(ctx);
        return;
    }
    int off_src = ctx->cur_sig_o[k] * ctx->Ao;
    int off_tgt = k * ctx->Ao;
    for (int p = 0; p < ctx->nAo; p++) {
        int ok = 1;
        for (int a = 0; a < ctx->Ao; a++) {
            int src = off_src + ctx->permsAo[p][a];
            if (ctx->rs_src[src] != ctx->rs_tgt[off_tgt + a]) { ok = 0; break; }
            ctx->cur_perm_r[off_tgt + a] = (uint8_t)src;
            ctx->cur_taus_o[k][a] = ctx->permsAo[p][a];
        }
        if (ok) {
            ns_stab_rec_outer(ctx, k + 1);
            if (ctx->overflow) return;
        }
    }
}

static void ns_stab_run_orient(
    NsStabCtx *ctx,
    const uint8_t *T_src,
    const uint8_t *T_tgt,
    int Xo, int Ao,
    int Xi, int Ai,
    int swap_orient,
    int p_swap
) {
    ctx->T_src = T_src;
    ctx->Xo = Xo; ctx->Ao = Ao; ctx->nR = Xo * Ao;
    ctx->Xi = Xi; ctx->Ai = Ai; ctx->nC = Xi * Ai;
    ctx->swap_orient = swap_orient;
    ctx->p_swap = p_swap;

    for (int r = 0; r < ctx->nR; r++) {
        uint8_t ss = 0, st = 0;
        for (int c = 0; c < ctx->nC; c++) {
            ss += T_src[r * ctx->nC + c];
            st += T_tgt[r * ctx->nC + c];
        }
        ctx->rs_src[r] = ss;
        ctx->rs_tgt[r] = st;
    }
    memset(ctx->tgt_cints, 0, (size_t)ctx->nC * sizeof(uint32_t));
    for (int r = 0; r < ctx->nR; r++) {
        uint32_t w = 1U << (ctx->nR - 1 - r);
        for (int c = 0; c < ctx->nC; c++) {
            if (T_tgt[r * ctx->nC + c]) ctx->tgt_cints[c] |= w;
        }
    }
    int pa[MAX_A];
    for (int i = 0; i < Ao; i++) pa[i] = i;
    ctx->nAo = 0;
    do {
        for (int i = 0; i < Ao; i++) ctx->permsAo[ctx->nAo][i] = pa[i];
        ctx->nAo++;
    } while (next_perm(pa, Ao));

    int pb[MAX_A];
    for (int i = 0; i < Ai; i++) pb[i] = i;
    ctx->nAi = 0;
    do {
        for (int i = 0; i < Ai; i++) ctx->permsAi[ctx->nAi][i] = pb[i];
        ctx->nAi++;
    } while (next_perm(pb, Ai));

    int sig_o[MAX_X];
    for (int k = 0; k < Xo; k++) sig_o[k] = k;
    do {
        for (int k = 0; k < Xo; k++) ctx->cur_sig_o[k] = sig_o[k];
        ns_stab_rec_outer(ctx, 0);
        if (ctx->overflow) return;
    } while (next_perm(sig_o, Xo));
}

int64_t build_ns_stabilizer_general(
    const uint8_t *T,
    int X, int Y, int A, int B,
    uint16_t *out_pos_perms,
    int max_perms
) {
    NsStabCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.X = X; ctx.Y = Y; ctx.A = A; ctx.B = B;
    ctx.M = X * Y * A * B;
    ctx.out_pos = out_pos_perms;
    ctx.max_perms = max_perms;

    int nR = X * A, nC = Y * B;
    int64_t gA = party_group_order_c(X, A);
    int64_t gB = party_group_order_c(Y, B);

    if (X == Y && A == B) {
        ns_stab_run_orient(&ctx, T, T, X, A, Y, B, 0, 0);
        if (ctx.overflow) return -1;
        uint8_t TT[MAX_NO * MAX_NO] = {0};
        for (int r = 0; r < nR; r++)
            for (int c = 0; c < nC; c++)
                TT[c * nR + r] = T[r * nC + c];
        ns_stab_run_orient(&ctx, TT, T, X, A, Y, B, 0, 1);
        if (ctx.overflow) return -1;
        return ctx.count;
    }
    if (gA <= gB) {
        ns_stab_run_orient(&ctx, T, T, X, A, Y, B, 0, 0);
    } else {
        uint8_t TT[MAX_NO * MAX_NO] = {0};
        for (int r = 0; r < nR; r++)
            for (int c = 0; c < nC; c++)
                TT[c * nR + r] = T[r * nC + c];
        ns_stab_run_orient(&ctx, TT, TT, Y, B, X, A, 1, 0);
    }
    if (ctx.overflow) return -1;
    return ctx.count;
}
