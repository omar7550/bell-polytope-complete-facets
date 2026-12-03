/* Exact canonicalization and stabilizer computation for (2,2,A,B) local facets,
 * non-signalling vertices, and arbitrary vertex-permutation subgroups (N <= 256).
 */
#include <stdint.h>
#include <string.h>

#define WORDS 4

static inline int get_bit(const uint64_t z[WORDS], int b) {
    return (int)((z[b >> 6] >> (b & 63)) & 1ULL);
}

static inline void set_bit(uint64_t z[WORDS], int b) {
    z[b >> 6] |= (1ULL << (b & 63));
}

int canon_under_subgroup(
    const uint64_t z[WORDS],
    const uint8_t *inv_perms,
    int n_perms,
    int N,
    uint64_t out_best[WORDS]
) {
    uint64_t best[WORDS] = {0, 0, 0, 0};
    int has_best = 0;
    int stab = 0;

    for (int t = 0; t < n_perms; t++) {
        const uint8_t *p = &inv_perms[(size_t)t * (size_t)N];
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
    for (int w = 0; w < WORDS; w++) out_best[w] = best[w];
    return stab;
}

int filter_stabilizer(
    const uint64_t z[WORDS],
    const uint8_t *inv_perms,
    int n_perms,
    int N,
    int32_t *out_indices
) {
    int cnt = 0;
    for (int t = 0; t < n_perms; t++) {
        const uint8_t *p = &inv_perms[(size_t)t * (size_t)N];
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

static const int FACT[6] = {1, 1, 2, 6, 24, 120};

static int canon_22ab_oriented(
    const uint8_t *M,
    int A,
    int B,
    uint8_t *out_rs,
    uint32_t *out_mat
) {
    int A2 = A * A;
    int B2 = B * B;
    uint8_t row_sums[25];
    for (int r = 0; r < A2; r++) {
        uint8_t s = 0;
        const uint8_t *mr = &M[r * B2];
        for (int c = 0; c < B2; c++) s += mr[c];
        row_sums[r] = s;
    }

    int permsA[120][5];
    int nA = 0;
    int pa[5] = {0, 1, 2, 3, 4};
    do {
        for (int i = 0; i < A; i++) permsA[nA][i] = pa[i];
        nA++;
    } while (next_perm(pa, A));

    int permsB[120][5];
    int nB = 0;
    int pb[5] = {0, 1, 2, 3, 4};
    do {
        for (int i = 0; i < B; i++) permsB[nB][i] = pb[i];
        nB++;
    } while (next_perm(pb, B));

    uint8_t best_rs[25];
    int has_rs = 0;
    uint8_t best_gAs[2048][25];
    int n_best_gA = 0;

    for (int sw = 0; sw < 2; sw++) {
        uint8_t grid_rs[5][5];
        for (int a0 = 0; a0 < A; a0++)
            for (int a1 = 0; a1 < A; a1++)
                grid_rs[a0][a1] = sw == 0 ? row_sums[a0 * A + a1] : row_sums[a1 * A + a0];

        for (int i0 = 0; i0 < nA; i0++) {
            const int *p0 = permsA[i0];
            for (int i1 = 0; i1 < nA; i1++) {
                const int *p1 = permsA[i1];
                int cmp = 0;
                if (!has_rs) {
                    for (int a0 = 0; a0 < A; a0++)
                        for (int a1 = 0; a1 < A; a1++)
                            best_rs[a0 * A + a1] = grid_rs[p0[a0]][p1[a1]];
                    has_rs = 1;
                    for (int a0 = 0; a0 < A; a0++)
                        for (int a1 = 0; a1 < A; a1++)
                            best_gAs[0][a0 * A + a1] = (uint8_t)(sw == 0 ? (p0[a0] * A + p1[a1]) : (p1[a1] * A + p0[a0]));
                    n_best_gA = 1;
                    continue;
                }
                for (int a0 = 0; a0 < A && cmp == 0; a0++) {
                    for (int a1 = 0; a1 < A; a1++) {
                        uint8_t v = grid_rs[p0[a0]][p1[a1]];
                        uint8_t bv = best_rs[a0 * A + a1];
                        if (v != bv) { cmp = (int)v - (int)bv; break; }
                    }
                }
                if (cmp < 0) continue;
                if (cmp > 0) {
                    for (int a0 = 0; a0 < A; a0++)
                        for (int a1 = 0; a1 < A; a1++)
                            best_rs[a0 * A + a1] = grid_rs[p0[a0]][p1[a1]];
                    n_best_gA = 0;
                }
                if (n_best_gA < 2048) {
                    for (int a0 = 0; a0 < A; a0++)
                        for (int a1 = 0; a1 < A; a1++)
                            best_gAs[n_best_gA][a0 * A + a1] = (uint8_t)(sw == 0 ? (p0[a0] * A + p1[a1]) : (p1[a1] * A + p0[a0]));
                    n_best_gA++;
                }
            }
        }
    }
    memcpy(out_rs, best_rs, (size_t)A2);

    uint32_t best_mat[25];
    int has_mat = 0;
    int stab = 0;

    for (int g = 0; g < n_best_gA; g++) {
        const uint8_t *perm = best_gAs[g];
        uint32_t col_ints[25];
        memset(col_ints, 0, (size_t)B2 * sizeof(uint32_t));
        for (int r = 0; r < A2; r++) {
            uint32_t w = 1U << (A2 - 1 - r);
            const uint8_t *mr = &M[perm[r] * B2];
            for (int c = 0; c < B2; c++) {
                if (mr[c]) col_ints[c] |= w;
            }
        }

        for (int swB = 0; swB < 2; swB++) {
            uint32_t grid[5][5];
            uint32_t srows[5][5];
            for (int b0 = 0; b0 < B; b0++) {
                for (int b1 = 0; b1 < B; b1++) {
                    uint32_t v = swB == 0 ? col_ints[b0 * B + b1] : col_ints[b1 * B + b0];
                    grid[b0][b1] = v;
                    srows[b0][b1] = v;
                }
                for (int i = 1; i < B; i++) {
                    uint32_t key = srows[b0][i];
                    int j = i - 1;
                    while (j >= 0 && srows[b0][j] < key) { srows[b0][j + 1] = srows[b0][j]; j--; }
                    srows[b0][j + 1] = key;
                }
            }
            int best_r0 = 0;
            for (int r = 1; r < B; r++) {
                for (int j = 0; j < B; j++) {
                    if (srows[r][j] != srows[best_r0][j]) {
                        if (srows[r][j] > srows[best_r0][j]) best_r0 = r;
                        break;
                    }
                }
            }
            int is_max_r0[5];
            for (int r = 0; r < B; r++) {
                int eq = 1;
                for (int j = 0; j < B; j++) if (srows[r][j] != srows[best_r0][j]) { eq = 0; break; }
                is_max_r0[r] = eq;
            }

            for (int it0 = 0; it0 < nB; it0++) {
                const int *tau0 = permsB[it0];
                if (!is_max_r0[tau0[0]]) continue;

                uint32_t cols[5][5];
                for (int j = 0; j < B; j++)
                    for (int i = 0; i < B; i++)
                        cols[j][i] = grid[tau0[i]][j];

                for (int j = 1; j < B; j++) {
                    uint32_t key[5];
                    for (int i = 0; i < B; i++) key[i] = cols[j][i];
                    int k = j - 1;
                    while (k >= 0) {
                        int less = 0;
                        for (int i = 0; i < B; i++) {
                            if (cols[k][i] != key[i]) { less = (cols[k][i] < key[i]); break; }
                        }
                        if (!less) break;
                        for (int i = 0; i < B; i++) cols[k + 1][i] = cols[k][i];
                        k--;
                    }
                    for (int i = 0; i < B; i++) cols[k + 1][i] = key[i];
                }

                int cmp = 0;
                if (!has_mat) {
                    for (int i = 0; i < B; i++)
                        for (int j = 0; j < B; j++)
                            best_mat[i * B + j] = cols[j][i];
                    has_mat = 1;
                    cmp = 1;
                    stab = 0;
                } else {
                    for (int i = 0; i < B && cmp == 0; i++) {
                        for (int j = 0; j < B; j++) {
                            uint32_t v = cols[j][i];
                            uint32_t bv = best_mat[i * B + j];
                            if (v != bv) { cmp = (v > bv) ? 1 : -1; break; }
                        }
                    }
                }
                if (cmp < 0) continue;
                int mult = 1;
                int run = 1;
                for (int j = 1; j < B; j++) {
                    int eq = 1;
                    for (int i = 0; i < B; i++) if (cols[j][i] != cols[j - 1][i]) { eq = 0; break; }
                    if (eq) run++;
                    else { mult *= FACT[run]; run = 1; }
                }
                mult *= FACT[run];

                if (cmp > 0) {
                    for (int i = 0; i < B; i++)
                        for (int j = 0; j < B; j++)
                            best_mat[i * B + j] = cols[j][i];
                    stab = mult;
                } else {
                    stab += mult;
                }
            }
        }
    }
    memcpy(out_mat, best_mat, (size_t)B2 * sizeof(uint32_t));
    return stab;
}

int canon_22ab_facet(
    const uint8_t *inc_bytes,
    int A,
    int B,
    uint32_t *out_key
) {
    int A2 = A * A;
    int B2 = B * B;
    uint8_t rs0[25];
    uint32_t mat0[25];
    int s0 = canon_22ab_oriented(inc_bytes, A, B, rs0, mat0);

    if (A != B) {
        for (int i = 0; i < A2; i++) out_key[i] = rs0[i];
        for (int i = 0; i < B2; i++) out_key[A2 + i] = mat0[i];
        return s0;
    }

    uint8_t MT[256];
    for (int r = 0; r < A2; r++)
        for (int c = 0; c < B2; c++)
            MT[c * A2 + r] = inc_bytes[r * B2 + c];

    uint8_t rs1[25];
    uint32_t mat1[25];
    int s1 = canon_22ab_oriented(MT, A, B, rs1, mat1);

    int cmp = 0;
    for (int i = 0; i < A2 && cmp == 0; i++) {
        if (rs0[i] != rs1[i]) cmp = (rs0[i] > rs1[i]) ? 1 : -1;
    }
    for (int i = 0; i < B2 && cmp == 0; i++) {
        if (mat0[i] != mat1[i]) cmp = (mat0[i] > mat1[i]) ? 1 : -1;
    }
    if (cmp > 0) {
        for (int i = 0; i < A2; i++) out_key[i] = rs0[i];
        for (int i = 0; i < B2; i++) out_key[A2 + i] = mat0[i];
        return s0;
    } else if (cmp < 0) {
        for (int i = 0; i < A2; i++) out_key[i] = rs1[i];
        for (int i = 0; i < B2; i++) out_key[A2 + i] = mat1[i];
        return s1;
    } else {
        for (int i = 0; i < A2; i++) out_key[i] = rs0[i];
        for (int i = 0; i < B2; i++) out_key[A2 + i] = mat0[i];
        return s0 + s1;
    }
}

static int canon_ns_oriented(
    const uint8_t *T,
    int A,
    int B,
    uint8_t *out_rs,
    uint32_t *out_cols
) {
    int nR = 2 * A;
    int nC = 2 * B;
    uint8_t rs[10];
    for (int r = 0; r < nR; r++) {
        uint8_t s = 0;
        for (int c = 0; c < nC; c++) s += T[r * nC + c];
        rs[r] = s;
    }

    int permsA[120][5];
    int nA = 0;
    int pa[5] = {0, 1, 2, 3, 4};
    do {
        for (int i = 0; i < A; i++) permsA[nA][i] = pa[i];
        nA++;
    } while (next_perm(pa, A));

    uint8_t best_rs[10];
    int has_rs = 0;
    uint8_t best_gAs[2048][10];
    int n_best = 0;

    for (int sw = 0; sw < 2; sw++) {
        int off0 = sw == 0 ? 0 : A;
        int off1 = sw == 0 ? A : 0;
        uint8_t s0[5], s1[5];
        for (int i = 0; i < A; i++) { s0[i] = rs[off0 + i]; s1[i] = rs[off1 + i]; }
        for (int i = 1; i < A; i++) {
            uint8_t k = s0[i]; int j = i - 1;
            while (j >= 0 && s0[j] < k) { s0[j + 1] = s0[j]; j--; } s0[j + 1] = k;
        }
        for (int i = 1; i < A; i++) {
            uint8_t k = s1[i]; int j = i - 1;
            while (j >= 0 && s1[j] < k) { s1[j + 1] = s1[j]; j--; } s1[j + 1] = k;
        }
        uint8_t cur[10];
        for (int i = 0; i < A; i++) cur[i] = s0[i];
        for (int i = 0; i < A; i++) cur[A + i] = s1[i];

        int cmp = 1;
        if (has_rs) {
            cmp = 0;
            for (int i = 0; i < nR; i++) {
                if (cur[i] != best_rs[i]) { cmp = (cur[i] > best_rs[i]) ? 1 : -1; break; }
            }
        }
        if (cmp < 0) continue;
        if (cmp > 0) {
            memcpy(best_rs, cur, (size_t)nR);
            has_rs = 1;
            n_best = 0;
        }
        for (int i0 = 0; i0 < nA; i0++) {
            int ok0 = 1;
            for (int i = 0; i < A; i++) if (rs[off0 + permsA[i0][i]] != s0[i]) { ok0 = 0; break; }
            if (!ok0) continue;
            for (int i1 = 0; i1 < nA; i1++) {
                int ok1 = 1;
                for (int i = 0; i < A; i++) if (rs[off1 + permsA[i1][i]] != s1[i]) { ok1 = 0; break; }
                if (!ok1) continue;
                if (n_best < 2048) {
                    for (int i = 0; i < A; i++) best_gAs[n_best][i] = (uint8_t)(off0 + permsA[i0][i]);
                    for (int i = 0; i < A; i++) best_gAs[n_best][A + i] = (uint8_t)(off1 + permsA[i1][i]);
                    n_best++;
                }
            }
        }
    }
    memcpy(out_rs, best_rs, (size_t)nR);

    uint32_t best_c[10];
    int has_c = 0;
    int stab = 0;

    for (int g = 0; g < n_best; g++) {
        const uint8_t *perm = best_gAs[g];
        uint32_t cints[10];
        memset(cints, 0, (size_t)nC * sizeof(uint32_t));
        for (int r = 0; r < nR; r++) {
            uint32_t w = 1U << (nR - 1 - r);
            const uint8_t *tr = &T[perm[r] * nC];
            for (int c = 0; c < nC; c++) if (tr[c]) cints[c] |= w;
        }
        for (int ysw = 0; ysw < 2; ysw++) {
            uint32_t b0[5], b1[5];
            int o0 = ysw == 0 ? 0 : B;
            int o1 = ysw == 0 ? B : 0;
            for (int i = 0; i < B; i++) { b0[i] = cints[o0 + i]; b1[i] = cints[o1 + i]; }
            for (int i = 1; i < B; i++) {
                uint32_t k = b0[i]; int j = i - 1;
                while (j >= 0 && b0[j] < k) { b0[j + 1] = b0[j]; j--; } b0[j + 1] = k;
            }
            for (int i = 1; i < B; i++) {
                uint32_t k = b1[i]; int j = i - 1;
                while (j >= 0 && b1[j] < k) { b1[j + 1] = b1[j]; j--; } b1[j + 1] = k;
            }
            uint32_t cand[10];
            for (int i = 0; i < B; i++) cand[i] = b0[i];
            for (int i = 0; i < B; i++) cand[B + i] = b1[i];

            int cmp = 1;
            if (has_c) {
                cmp = 0;
                for (int i = 0; i < nC; i++) {
                    if (cand[i] != best_c[i]) { cmp = (cand[i] > best_c[i]) ? 1 : -1; break; }
                }
            }
            if (cmp < 0) continue;
            int m0 = 1, run = 1;
            for (int i = 1; i < B; i++) { if (b0[i] == b0[i - 1]) run++; else { m0 *= FACT[run]; run = 1; } }
            m0 *= FACT[run];
            int m1 = 1; run = 1;
            for (int i = 1; i < B; i++) { if (b1[i] == b1[i - 1]) run++; else { m1 *= FACT[run]; run = 1; } }
            m1 *= FACT[run];
            int mult = m0 * m1;

            if (cmp > 0) {
                memcpy(best_c, cand, (size_t)nC * sizeof(uint32_t));
                has_c = 1;
                stab = mult;
            } else {
                stab += mult;
            }
        }
    }
    memcpy(out_cols, best_c, (size_t)nC * sizeof(uint32_t));
    return stab;
}

int canon_22ab_ns_mask(const uint8_t *T, int A, int B, uint32_t *out_key) {
    int nR = 2 * A, nC = 2 * B;
    uint8_t rs0[10]; uint32_t c0[10];
    int s0 = canon_ns_oriented(T, A, B, rs0, c0);
    if (A != B) {
        for (int i = 0; i < nR; i++) out_key[i] = rs0[i];
        for (int i = 0; i < nC; i++) out_key[nR + i] = c0[i];
        return s0;
    }
    uint8_t TT[100];
    for (int r = 0; r < nR; r++)
        for (int c = 0; c < nC; c++)
            TT[c * nR + r] = T[r * nC + c];
    uint8_t rs1[10]; uint32_t c1[10];
    int s1 = canon_ns_oriented(TT, A, B, rs1, c1);
    int cmp = 0;
    for (int i = 0; i < nR && cmp == 0; i++) if (rs0[i] != rs1[i]) cmp = (rs0[i] > rs1[i]) ? 1 : -1;
    for (int i = 0; i < nC && cmp == 0; i++) if (c0[i] != c1[i]) cmp = (c0[i] > c1[i]) ? 1 : -1;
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
