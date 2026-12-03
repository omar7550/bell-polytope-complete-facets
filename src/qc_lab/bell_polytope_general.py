"""Exact polyhedral and algebraic-quantum oracle for general bipartite (X,Y,A,B) Bell polytopes.

Provides 100% exact (integer / Fraction / Q(sqrt(2))) verification of:
* deterministic vertices in Collins-Gisin (CG) coordinates and the X*Y*A*B positivity inequalities;
* exact facet certificates (primitivity, validity on all A^X * B^Y deterministic vertices,
  and exact affine rank D - 1 over Q);
* exact symmetry canonicalization, stabilizer order |G_f|, and orbit size |G| / |G_f| under
  G = (S_A^X rtimes S_X) x (S_B^Y rtimes S_Y) [rtimes S_2 when X == Y and A == B];
* exact unified ridge rotation f' = primitive(r + alpha* f);
* exact non-signalling (NS) extreme vertex verification;
* exact quantum violation certificates:
  1. two-qubit projective POVM strategies in Q(sqrt(2)) (via qc_lab.qsqrt2.QS2), and
  2. general d-dimensional rational projective strategies over Q via exact Cayley orthogonal
     matrices U = (I - S)(I + S)^{-1} (skew-symmetric S in Q^{d x d}) and integer pure states.

No floating-point arithmetic is used in any verification or decision in this module.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from fractions import Fraction
from typing import Sequence

from qc_lab.qsqrt2 import QS2, psd_ldl

__all__ = [
    "GeneralSymmetryCanonicalizer",
    "build_positivity_ineqs",
    "build_scenario",
    "cg_dimension",
    "effective_outcome_signature",
    "exact_cayley_orthogonal",
    "exact_nullspace_1d_int",
    "exact_rank_q",
    "exact_rotate_from_ridge_ineq",
    "find_two_qubit_violation_qs2_general",
    "group_order",
    "party_group_order",
    "two_qubit_projectors_qs2",
    "verify_facet_exact",
    "verify_ns_vertex_exact",
    "verify_rational_projective_violation",
    "verify_two_qubit_violation_qs2_general",
]


def cg_dimension(X: int, Y: int, A: int, B: int) -> int:
    """Affine Collins-Gisin dimension D = X(A-1) + Y(B-1) + XY(A-1)(B-1) for (X,Y,A,B)."""
    return X * (A - 1) + Y * (B - 1) + X * Y * (A - 1) * (B - 1)


def party_group_order(X: int, A: int) -> int:
    """Order of single-party relabeling group S_A^X rtimes S_X."""
    return math.factorial(X) * (math.factorial(A) ** X)


def group_order(X: int, Y: int, A: int, B: int) -> int:
    """Order of the full Bell relabeling symmetry group G(X,Y,A,B)."""
    g_a = party_group_order(X, A)
    g_b = party_group_order(Y, B)
    return g_a * g_b * (2 if (X == Y and A == B) else 1)


def build_scenario(
    X: int, Y: int, A: int, B: int
) -> tuple[list[tuple[int, ...]], list[tuple[tuple[int, ...], tuple[int, ...]]], int]:
    """Build all A^X * B^Y deterministic vertices in CG coordinates for (X,Y,A,B).

    Coordinate order:
      - Alice marginals: p_A(a|x) for x in {0..X-1}, a in {0..A-2}
      - Bob marginals:   p_B(b|y) for y in {0..Y-1}, b in {0..B-2}
      - Joint probs:     p(a,b|x,y) for x in {0..X-1}, y in {0..Y-1}, a in {0..A-2}, b in {0..B-2}

    Vertex order:
      r in {0..A^X-1} (base-A tuple a = (a_0, ..., a_{X-1})),
      c in {0..B^Y-1} (base-B tuple b = (b_0, ..., b_{Y-1})),
      vertex index = r * B^Y + c.
    """
    D = cg_dimension(X, Y, A, B)
    a_tuples = list(itertools.product(range(A), repeat=X))
    b_tuples = list(itertools.product(range(B), repeat=Y))
    verts: list[tuple[int, ...]] = []
    labels: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for a in a_tuples:
        a_marg = [1 if a[x] == oa else 0 for x in range(X) for oa in range(A - 1)]
        for b in b_tuples:
            b_marg = [1 if b[y] == ob else 0 for y in range(Y) for ob in range(B - 1)]
            joint = [
                1 if (a[x] == oa and b[y] == ob) else 0
                for x in range(X)
                for y in range(Y)
                for oa in range(A - 1)
                for ob in range(B - 1)
            ]
            vec = a_marg + b_marg + joint
            assert len(vec) == D
            verts.append(tuple(vec))
            labels.append((a, b))
    return verts, labels, D


def build_positivity_ineqs(
    X: int, Y: int, A: int, B: int
) -> tuple[list[tuple[int, ...]], list[int], list[tuple[int, int, int, int]]]:
    """Build exact positivity inequalities A_pos[i] . p <= b_pos[i] in CG coordinates.

    Returns (A_pos, b_pos, pos_coords) where pos_coords[i] = (x, y, a, b) corresponds to
    the non-negativity constraint p(a,b|x,y) >= 0 written as b_pos[i] - A_pos[i] . p >= 0.
    Order matches pos_idx = (((x * Y + y) * A + a) * B + b).
    """
    D = cg_dimension(X, Y, A, B)
    off_b = X * (A - 1)
    off_ab = X * (A - 1) + Y * (B - 1)

    def idx_a(x: int, oa: int) -> int:
        return x * (A - 1) + oa

    def idx_b(y: int, ob: int) -> int:
        return off_b + y * (B - 1) + ob

    def idx_ab(x: int, y: int, oa: int, ob: int) -> int:
        return off_ab + ((x * Y + y) * (A - 1) + oa) * (B - 1) + ob

    rows: list[tuple[int, ...]] = []
    rhs: list[int] = []
    coords: list[tuple[int, int, int, int]] = []
    for x in range(X):
        for y in range(Y):
            for a in range(A):
                for b in range(B):
                    row = [0] * D
                    if a < A - 1 and b < B - 1:
                        row[idx_ab(x, y, a, b)] = -1
                        r = 0
                    elif a < A - 1 and b == B - 1:
                        row[idx_a(x, a)] = -1
                        for ob in range(B - 1):
                            row[idx_ab(x, y, a, ob)] = 1
                        r = 0
                    elif a == A - 1 and b < B - 1:
                        row[idx_b(y, b)] = -1
                        for oa in range(A - 1):
                            row[idx_ab(x, y, oa, b)] = 1
                        r = 0
                    else:
                        for oa in range(A - 1):
                            row[idx_a(x, oa)] = 1
                        for ob in range(B - 1):
                            row[idx_b(y, ob)] = 1
                        for oa in range(A - 1):
                            for ob in range(B - 1):
                                row[idx_ab(x, y, oa, ob)] = -1
                        r = 1
                    rows.append(tuple(row))
                    rhs.append(r)
                    coords.append((x, y, a, b))
    return rows, rhs, coords


def exact_rank_q(rows: Sequence[Sequence[int]]) -> int:
    """Exact rank over Q using Fraction Gaussian elimination."""
    if not rows:
        return 0
    m = len(rows)
    n = len(rows[0])
    mat = [[Fraction(int(x)) for x in row] for row in rows]
    rank = 0
    for col in range(n):
        piv = None
        for i in range(rank, m):
            if mat[i][col] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != rank:
            mat[rank], mat[piv] = mat[piv], mat[rank]
        pv = mat[rank][col]
        row_r = [x / pv for x in mat[rank]]
        mat[rank] = row_r
        for i in range(rank + 1, m):
            fac = mat[i][col]
            if fac != 0:
                mat[i] = [mat[i][j] - fac * row_r[j] for j in range(n)]
        rank += 1
        if rank == m:
            break
    return rank


def exact_nullspace_1d_int(rows: Sequence[Sequence[int]]) -> list[int] | None:
    """Exact 1D right nullspace over Q, returned as a primitive integer vector (or None if dim != 1)."""
    if not rows:
        return None
    m = len(rows)
    n = len(rows[0])
    mat = [[Fraction(int(x)) for x in row] for row in rows]
    pivots: list[int] = []
    r = 0
    for col in range(n):
        piv = None
        for i in range(r, m):
            if mat[i][col] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][col]
        mat[r] = [x / pv for x in mat[r]]
        for i in range(m):
            if i != r and mat[i][col] != 0:
                fac = mat[i][col]
                mat[i] = [mat[i][j] - fac * mat[r][j] for j in range(n)]
        pivots.append(col)
        r += 1
    if len(pivots) != n - 1:
        return None
    free_col = (set(range(n)) - set(pivots)).pop()
    vec = [Fraction(0)] * n
    vec[free_col] = Fraction(1)
    for i, pc in enumerate(pivots):
        vec[pc] = -mat[i][free_col]
    lcm_den = 1
    for x in vec:
        lcm_den = math.lcm(lcm_den, x.denominator)
    ivec = [int(x * lcm_den) for x in vec]
    g = 0
    for x in ivec:
        g = math.gcd(g, abs(x))
    return [x // g for x in ivec]


def verify_facet_exact(
    verts: Sequence[Sequence[int]],
    c: Sequence[int],
    b: int,
) -> dict[str, int | bool | list[int]]:
    """Exact verification that c . v <= b defines a facet of conv(verts)."""
    if isinstance(b, bool) or not isinstance(b, int):
        raise TypeError("b must be an exact int")
    for x in c:
        if isinstance(x, bool) or not isinstance(x, int):
            raise TypeError("c entries must be exact ints")
    D = len(verts[0])
    if len(c) != D:
        raise ValueError(f"Expected c of length {D}, got {len(c)}")

    g = abs(b)
    for x in c:
        g = math.gcd(g, abs(x))
    primitive = (g == 1)

    sat_indices: list[int] = []
    max_val = None
    min_val = None
    for idx, v in enumerate(verts):
        val = sum(c[j] * v[j] for j in range(D))
        if max_val is None or val > max_val:
            max_val = val
        if min_val is None or val < min_val:
            min_val = val
        if val == b:
            sat_indices.append(idx)

    valid = (max_val == b) and (min_val < b)
    aff_rank = -1
    if valid and len(sat_indices) >= D:
        v0 = verts[sat_indices[0]]
        diffs = [[verts[i][j] - v0[j] for j in range(D)] for i in sat_indices[1:]]
        aff_rank = exact_rank_q(diffs)
    is_facet = bool(primitive and valid and aff_rank == D - 1)
    return {
        "is_facet": is_facet,
        "primitive": primitive,
        "valid": valid,
        "n_sat": len(sat_indices),
        "affine_rank": aff_rank,
        "dimension_D": D,
        "sat_indices": sat_indices,
    }


def verify_ns_vertex_exact(
    A_pos: Sequence[Sequence[int]],
    b_pos: Sequence[int],
    p_num: Sequence[int],
    p_den: int,
) -> dict[str, int | bool]:
    """Verify w = p_num / p_den is an exact extreme vertex of NS = {p : A_pos p <= b_pos}."""
    if isinstance(p_den, bool) or not isinstance(p_den, int) or p_den <= 0:
        raise ValueError("p_den must be a positive exact int")
    D = len(A_pos[0])
    active_rows: list[Sequence[int]] = []
    valid = True
    for row, rhs in zip(A_pos, b_pos, strict=True):
        lhs = sum(row[j] * p_num[j] for j in range(D))
        bound = rhs * p_den
        if lhs > bound:
            valid = False
            break
        if lhs == bound:
            active_rows.append(row)
    rank = exact_rank_q(active_rows) if valid else 0
    return {
        "is_extreme_vertex": bool(valid and rank == D),
        "valid": valid,
        "n_active_pos": len(active_rows),
        "active_rank": rank,
        "dimension_D": D,
    }


def exact_rotate_from_ridge_ineq(
    verts: Sequence[Sequence[int]],
    c: Sequence[int],
    b: int,
    inc_sat: Sequence[int],
    r_c_sub: Sequence[int],
    r_b: int,
    j_drop: int,
) -> tuple[tuple[int, ...], int, list[int]]:
    """Unified exact rational ridge rotation: f' = primitive(r + alpha* f)."""
    N = len(verts)
    D = len(c)
    r_c = [0] * D
    ptr = 0
    for col in range(D):
        if col != j_drop:
            r_c[col] = int(r_c_sub[ptr])
            ptr += 1

    alpha_star: Fraction | None = None
    for i in range(N):
        if inc_sat[i]:
            continue
        v = verts[i]
        tv = sum(r_c[col] * v[col] for col in range(D)) - r_b
        sv = b - sum(c[col] * v[col] for col in range(D))
        if sv <= 0:
            raise ValueError("Non-saturating vertex does not have strict slack in facet")
        q = Fraction(tv, sv)
        if alpha_star is None or q > alpha_star:
            alpha_star = q
    if alpha_star is None:
        raise ValueError("No vertices outside facet")
    num, den = alpha_star.numerator, alpha_star.denominator
    nc = [r_c[j] * den + num * c[j] for j in range(D)]
    nb = r_b * den + num * b
    g = abs(nb)
    for x in nc:
        g = math.gcd(g, abs(x))
    nc_t = tuple(x // g for x in nc)
    nb //= g
    inc_new = [0] * N
    for i in range(N):
        val = sum(nc_t[j] * verts[i][j] for j in range(D))
        if val > nb:
            raise AssertionError("Rotated inequality invalid")
        if val == nb:
            inc_new[i] = 1
    return nc_t, nb, inc_new


def effective_outcome_signature(
    X: int, Y: int, A: int, B: int, inc_mask: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute exact canonical effective-outcome signature ([e_a0..], [e_b0..]).

    For each setting x on Alice (resp. y on Bob), two outcomes are equivalent iff swapping
    them preserves the saturating vertex set V(f). Effective outcome count = 1 means that
    setting is completely unused (dummy lifting).
    """
    NA = A**X
    NB = B**Y
    assert len(inc_mask) == NA * NB

    # Reshape conceptually as (a_0, ..., a_{X-1}, b_0, ..., b_{Y-1})
    e_a: list[int] = []
    for x in range(X):
        stride = A ** (X - 1 - x)
        block = stride * A
        sigs = set()
        for val in range(A):
            sig: list[int] = []
            for base in range(0, NA, block):
                for off in range(stride):
                    r = base + val * stride + off
                    start = r * NB
                    sig.extend(inc_mask[start : start + NB])
            sigs.add(tuple(sig))
        e_a.append(len(sigs))

    e_b: list[int] = []
    for y in range(Y):
        stride = B ** (Y - 1 - y)
        block = stride * B
        sigs = set()
        for val in range(B):
            sig = []
            for r in range(NA):
                start = r * NB
                for base in range(0, NB, block):
                    for off in range(stride):
                        sig.append(inc_mask[start + base + val * stride + off])
            sigs.add(tuple(sig))
        e_b.append(len(sigs))

    pa = tuple(sorted(e_a))
    pb = tuple(sorted(e_b))
    if X == Y and A == B and pb < pa:
        return (pb, pa)
    return (pa, pb)


def _build_party_inv_perms(X: int, A: int) -> list[tuple[int, ...]]:
    """All X! * (A!)^X vertex-side inverse permutations for one party."""
    N = A**X
    base_pows = [A ** (X - 1 - k) for k in range(X)]
    tuples = list(itertools.product(range(A), repeat=X))
    perms_A = list(itertools.permutations(range(A)))
    out: list[tuple[int, ...]] = []
    for sigma in itertools.permutations(range(X)):
        for taus in itertools.product(perms_A, repeat=X):
            perm = [0] * N
            for idx, tup in enumerate(tuples):
                old_idx = 0
                for k in range(X):
                    old_idx += taus[k][tup[k]] * base_pows[sigma[k]]
                perm[idx] = old_idx
            out.append(tuple(perm))
    return out


class GeneralSymmetryCanonicalizer:
    """Pure-Python exact G(X,Y,A,B) canonicalizer and stabilizer counter for facet incidence masks."""

    def __init__(self, X: int, Y: int, A: int, B: int):
        self.X = X
        self.Y = Y
        self.A = A
        self.B = B
        self.NA = A**X
        self.NB = B**Y
        self.symmetric_parties = (X == Y and A == B)
        self.group_order = group_order(X, Y, A, B)
        self.gA_order = party_group_order(X, A)
        self.gB_order = party_group_order(Y, B)

        # Put smaller-group party on the outer loop for oriented canonicalization.
        if self.gA_order <= self.gB_order:
            self.swap_orient = False
            self.Xo, self.Ao = X, A
            self.Xi, self.Ai = Y, B
        else:
            self.swap_orient = True
            self.Xo, self.Ao = Y, B
            self.Xi, self.Ai = X, A

        self.No = self.Ao**self.Xo
        self.Ni = self.Ai**self.Xi
        self.Go = _build_party_inv_perms(self.Xo, self.Ao)
        self.perms_Ai = list(itertools.permutations(range(self.Ai)))
        self.perms_Xi = list(itertools.permutations(range(self.Xi)))
        self.i_tuples = list(itertools.product(range(self.Ai), repeat=self.Xi))
        self.i_pows = [self.Ai ** (self.Xi - 1 - k) for k in range(self.Xi)]
        self.i_prefix_tuples = list(itertools.product(range(self.Ai), repeat=self.Xi - 1))
        self.perms_Ai_by_first: list[list[tuple[int, ...]]] = [
            [p for p in self.perms_Ai if p[0] == v] for v in range(self.Ai)
        ]

    def _canon_oriented(
        self, M: list[list[int]]
    ) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], int]:
        No = self.No
        Ni = self.Ni
        Xi = self.Xi
        Ai = self.Ai
        n_rows_i = Ai ** (Xi - 1)

        row_sums = [sum(row) for row in M]
        best_rs: tuple[int, ...] | None = None
        best_gOs: list[tuple[int, ...]] = []
        for perm in self.Go:
            rs = tuple(row_sums[i] for i in perm)
            if best_rs is None or rs > best_rs:
                best_rs = rs
                best_gOs = [perm]
            elif rs == best_rs:
                best_gOs.append(perm)

        bit_weights = [1 << (No - 1 - r) for r in range(No)]
        best_mat: tuple[int, ...] | None = None
        stab = 0

        for perm in best_gOs:
            col_ints = [0] * Ni
            for r in range(No):
                w = bit_weights[r]
                row = M[perm[r]]
                for c in range(Ni):
                    if row[c]:
                        col_ints[c] |= w

            for sigma in self.perms_Xi:
                # Reorder axes by sigma: U_rows[p_idx][a_last] = col_ints[old_idx]
                # where old_idx has axis sigma[k] = coord[k] for k=0..Xi-1.
                pows_sig = [self.i_pows[sigma[k]] for k in range(Xi)]
                last_pow = pows_sig[Xi - 1]
                U_rows: list[list[int]] = []
                sorted_rows: list[tuple[int, ...]] = []
                for ptup in self.i_prefix_tuples:
                    base = 0
                    for k in range(Xi - 1):
                        base += ptup[k] * pows_sig[k]
                    rvals = [col_ints[base + a * last_pow] for a in range(Ai)]
                    U_rows.append(rvals)
                    sorted_rows.append(tuple(sorted(rvals, reverse=True)))

                max_r0 = max(sorted_rows)
                if best_mat is not None and max_r0 < best_mat[:Ai]:
                    continue

                # Only consider (tau_0[0], ..., tau_{Xi-2}[0]) achieving max_r0
                valid_heads = [
                    self.i_prefix_tuples[idx]
                    for idx, sr in enumerate(sorted_rows)
                    if sr == max_r0
                ]
                pref_pows = [Ai ** (Xi - 2 - k) for k in range(Xi - 1)]

                for head in valid_heads:
                    tau_choices = [self.perms_Ai_by_first[head[k]] for k in range(Xi - 1)]
                    for taus in itertools.product(*tau_choices):
                        # Build n_rows_i x Ai matrix and sort its Ai columns descending
                        row_order = []
                        for ptup in self.i_prefix_tuples:
                            ridx = 0
                            for k in range(Xi - 1):
                                ridx += taus[k][ptup[k]] * pref_pows[k]
                            row_order.append(ridx)
                        cols = [
                            tuple(U_rows[ridx][a] for ridx in row_order)
                            for a in range(Ai)
                        ]
                        cols.sort(reverse=True)
                        mat = tuple(cols[a][r] for r in range(n_rows_i) for a in range(Ai))
                        if best_mat is None or mat > best_mat:
                            best_mat = mat
                            mult = 1
                            for cnt in Counter(cols).values():
                                mult *= math.factorial(cnt)
                            stab = mult
                        elif mat == best_mat:
                            mult = 1
                            for cnt in Counter(cols).values():
                                mult *= math.factorial(cnt)
                            stab += mult

        assert best_rs is not None and best_mat is not None
        return (best_rs, best_mat), stab

    def canonicalize(
        self, inc_mask: Sequence[int]
    ) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], int, int]:
        """Return (canon_key, stab_order, orbit_size) for incidence mask of length A^X * B^Y."""
        NA = self.NA
        NB = self.NB
        M = [[int(inc_mask[r * NB + c]) for c in range(NB)] for r in range(NA)]
        if not self.symmetric_parties:
            if self.swap_orient:
                MT = [[M[r][c] for r in range(NA)] for c in range(NB)]
                k0, s0 = self._canon_oriented(MT)
            else:
                k0, s0 = self._canon_oriented(M)
            assert self.group_order % s0 == 0
            return k0, s0, self.group_order // s0

        k0, s0 = self._canon_oriented(M)
        MT = [[M[r][c] for r in range(NA)] for c in range(NB)]
        k1, s1 = self._canon_oriented(MT)
        if k0 > k1:
            k, s = k0, s0
        elif k1 > k0:
            k, s = k1, s1
        else:
            k, s = k0, s0 + s1
        assert self.group_order % s == 0
        return k, s, self.group_order // s


# ---------------------------------------------------------------------------------------------
# Exact Quantum Violation Oracles:
#   (A) Two-qubit projective POVMs over Q(sqrt(2)) (fast CHSH-family embeddings)
#   (B) General d-dimensional exact rational projective strategies over Q via Cayley SO(d, Q)
# ---------------------------------------------------------------------------------------------


def two_qubit_projectors_qs2() -> dict[str, list[list[list[QS2]]]]:
    """Exact rank-1 qubit projector bases in the XZ plane over Q(sqrt(2))."""
    z = QS2(0)
    one = QS2(1)
    half = QS2(Fraction(1, 2))
    nhalf = QS2(Fraction(-1, 2))
    s4 = QS2(0, Fraction(1, 4))
    ns4 = QS2(0, Fraction(-1, 4))
    p_plus = half + s4
    p_minus = half - s4
    return {
        "Z": [
            [[one, z], [z, z]],
            [[z, z], [z, one]],
        ],
        "X": [
            [[half, half], [half, half]],
            [[half, nhalf], [nhalf, half]],
        ],
        "D+": [
            [[p_plus, s4], [s4, p_minus]],
            [[p_minus, ns4], [ns4, p_plus]],
        ],
        "D-": [
            [[p_plus, ns4], [ns4, p_minus]],
            [[p_minus, s4], [s4, p_plus]],
        ],
    }


def _mat2_mul(X: list[list[QS2]], Y: list[list[QS2]]) -> list[list[QS2]]:
    return [
        [X[i][0] * Y[0][j] + X[i][1] * Y[1][j] for j in range(2)]
        for i in range(2)
    ]


def _mat2_tr(X: list[list[QS2]]) -> QS2:
    return X[0][0] + X[1][1]


def verify_two_qubit_violation_qs2_general(
    X: int,
    Y: int,
    A: int,
    B: int,
    c: Sequence[int],
    b: int,
    alice_spec: Sequence[dict[str, object]],
    bob_spec: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Verify an exact Q(sqrt(2)) two-qubit projective strategy on |Phi+> violates c . p <= b.

    Each entry in alice_spec (length X) and bob_spec (length Y) is either:
      - {"basis": "det", "outcome": k} -> POVM element I_2 on outcome k, 0 elsewhere; or
      - {"basis": name, "outcomes": [o0, o1]} with name in {"Z", "X", "D+", "D-"} and o0 != o1.
    """
    bases = two_qubit_projectors_qs2()
    one = QS2(1)
    z = QS2(0)
    eye = [[one, z], [z, one]]
    zero_mat = [[z, z], [z, z]]

    for basis_projs in bases.values():
        P0, P1 = basis_projs
        for P in (P0, P1):
            assert P[0][1] == P[1][0], "Projector not symmetric"
            assert _mat2_mul(P, P) == P, "Projector not idempotent"
            ok, msg = psd_ldl(P)
            assert ok, f"Projector not PSD: {msg}"
        assert [[P0[i][j] + P1[i][j] for j in range(2)] for i in range(2)] == eye

    assert len(alice_spec) == X and len(bob_spec) == Y
    A_povm = [[zero_mat for _ in range(A)] for _ in range(X)]
    for x, spec in enumerate(alice_spec):
        bname = str(spec["basis"])
        if bname == "det":
            out = int(spec["outcome"])
            assert 0 <= out < A
            A_povm[x][out] = eye
        else:
            assert bname in bases
            o0, o1 = int(spec["outcomes"][0]), int(spec["outcomes"][1])
            assert 0 <= o0 < A and 0 <= o1 < A and o0 != o1
            A_povm[x][o0] = bases[bname][0]
            A_povm[x][o1] = bases[bname][1]

    B_povm = [[zero_mat for _ in range(B)] for _ in range(Y)]
    for y, spec in enumerate(bob_spec):
        bname = str(spec["basis"])
        if bname == "det":
            out = int(spec["outcome"])
            assert 0 <= out < B
            B_povm[y][out] = eye
        else:
            assert bname in bases
            o0, o1 = int(spec["outcomes"][0]), int(spec["outcomes"][1])
            assert 0 <= o0 < B and 0 <= o1 < B and o0 != o1
            B_povm[y][o0] = bases[bname][0]
            B_povm[y][o1] = bases[bname][1]

    half = QS2(Fraction(1, 2))
    p_cg: list[QS2] = []
    for x in range(X):
        for oa in range(A - 1):
            p_cg.append(half * _mat2_tr(A_povm[x][oa]))
    for y in range(Y):
        for ob in range(B - 1):
            p_cg.append(half * _mat2_tr(B_povm[y][ob]))
    for x in range(X):
        for y in range(Y):
            for oa in range(A - 1):
                for ob in range(B - 1):
                    p_cg.append(half * _mat2_tr(_mat2_mul(A_povm[x][oa], B_povm[y][ob])))

    assert len(p_cg) == len(c)
    val = QS2(0)
    for ci, pi in zip(c, p_cg, strict=True):
        if ci:
            val = val + QS2(ci) * pi
    violation = val - QS2(b)
    return {
        "kind": "two_qubit_qs2",
        "violated": violation.sign() > 0,
        "quantum_value_a": str(val.a),
        "quantum_value_b_sqrt2": str(val.b),
        "violation_a": str(violation.a),
        "violation_b_sqrt2": str(violation.b),
        "alice_spec": list(alice_spec),
        "bob_spec": list(bob_spec),
    }


def find_two_qubit_violation_qs2_general(
    X: int,
    Y: int,
    A: int,
    B: int,
    c: Sequence[int],
    b: int,
) -> dict[str, object] | None:
    """Fast exact search for embedded CHSH-type two-qubit violations over Q(sqrt(2)).

    Tries all pairs of active settings (x0, x1) on Alice (measuring Z, X) and (y0, y1) on Bob
    (measuring D+, D-), with all remaining settings choosing optimal deterministic outcomes
    (which decouple per Bob setting!).
    """
    cA = [[0] * A for _ in range(X)]
    cB = [[0] * B for _ in range(Y)]
    cAB = [[[[0] * B for _ in range(A)] for _ in range(Y)] for _ in range(X)]
    ptr = 0
    for x in range(X):
        for oa in range(A - 1):
            cA[x][oa] = int(c[ptr])
            ptr += 1
    for y in range(Y):
        for ob in range(B - 1):
            cB[y][ob] = int(c[ptr])
            ptr += 1
    for x in range(X):
        for y in range(Y):
            for oa in range(A - 1):
                for ob in range(B - 1):
                    cAB[x][y][oa][ob] = int(c[ptr])
                    ptr += 1

    pairs_A = [(a0, a1) for a0 in range(A) for a1 in range(A) if a0 != a1]
    pairs_B = [(b0, b1) for b0 in range(B) for b1 in range(B) if b0 != b1]

    def _gt(r1: int, s1: int, r2: int, s2: int) -> bool:
        dr = r1 - r2
        ds = s1 - s2
        if ds == 0:
            return dr > 0
        if dr == 0:
            return ds > 0
        if (dr > 0) == (ds > 0):
            return dr > 0
        return (dr * dr > 2 * ds * ds) if dr > 0 else (2 * ds * ds > dr * dr)

    # All probabilities scaled by 8:
    # det(a) on x, det(b) on y -> 8*p = 8
    # proj(a0,a1) on x, det(b) on y -> 8*p(a0,b) = 4, 8*p(a1,b) = 4
    # det(a) on x, proj(b0,b1) on y -> 8*p(a,b0) = 4, 8*p(a,b1) = 4
    # proj Z/X on x0/x1, proj D+/D- on y0/y1 -> 8*p(u,v) = 2 + s*sqrt(2)
    best_r = 8 * b
    best_s = 0
    best_spec: tuple[list[dict[str, object]], list[dict[str, object]]] | None = None

    for x0, x1 in itertools.combinations(range(X), 2):
        other_x = [x for x in range(X) if x != x0 and x != x1]
        for y0, y1 in itertools.combinations(range(Y), 2):
            other_y = [y for y in range(Y) if y != y0 and y != y1]
            for det_a in itertools.product(range(A), repeat=len(other_x)):
                r_det_a = sum(8 * cA[ox][da] for ox, da in zip(other_x, det_a))
                for pa0 in pairs_A:
                    a00, a01 = pa0
                    r_a0 = r_det_a + 4 * (cA[x0][a00] + cA[x0][a01])
                    for pa1 in pairs_A:
                        a10, a11 = pa1
                        r_a = r_a0 + 4 * (cA[x1][a10] + cA[x1][a11])

                        # Optimize y0 (D+)
                        best_b0 = None
                        br0, bs0 = 0, 0
                        for pb0 in pairs_B:
                            b00, b01 = pb0
                            r0 = 4 * (cB[y0][b00] + cB[y0][b01])
                            for ox, da in zip(other_x, det_a):
                                r0 += 4 * (cAB[ox][y0][da][b00] + cAB[ox][y0][da][b01])
                            c00 = cAB[x0][y0][a00][b00]
                            c01 = cAB[x0][y0][a00][b01]
                            c10 = cAB[x0][y0][a01][b00]
                            c11 = cAB[x0][y0][a01][b01]
                            d00 = cAB[x1][y0][a10][b00]
                            d01 = cAB[x1][y0][a10][b01]
                            d10 = cAB[x1][y0][a11][b00]
                            d11 = cAB[x1][y0][a11][b01]
                            r0 += 2 * (c00 + c01 + c10 + c11 + d00 + d01 + d10 + d11)
                            s0 = (c00 - c01 - c10 + c11) + (d00 - d01 - d10 + d11)
                            if best_b0 is None or _gt(r0, s0, br0, bs0):
                                best_b0 = pb0
                                br0, bs0 = r0, s0

                        # Optimize y1 (D-)
                        best_b1 = None
                        br1, bs1 = 0, 0
                        for pb1 in pairs_B:
                            b10, b11 = pb1
                            r1 = 4 * (cB[y1][b10] + cB[y1][b11])
                            for ox, da in zip(other_x, det_a):
                                r1 += 4 * (cAB[ox][y1][da][b10] + cAB[ox][y1][da][b11])
                            c00 = cAB[x0][y1][a00][b10]
                            c01 = cAB[x0][y1][a00][b11]
                            c10 = cAB[x0][y1][a01][b10]
                            c11 = cAB[x0][y1][a01][b11]
                            d00 = cAB[x1][y1][a10][b10]
                            d01 = cAB[x1][y1][a10][b11]
                            d10 = cAB[x1][y1][a11][b10]
                            d11 = cAB[x1][y1][a11][b11]
                            r1 += 2 * (c00 + c01 + c10 + c11 + d00 + d01 + d10 + d11)
                            s1 = (c00 - c01 - c10 + c11) - (d00 - d01 - d10 + d11)
                            if best_b1 is None or _gt(r1, s1, br1, bs1):
                                best_b1 = pb1
                                br1, bs1 = r1, s1

                        # Optimize each remaining Bob setting oy independently (det)
                        r_oy = 0
                        best_oy_out: list[int] = []
                        for oy in other_y:
                            best_ob = 0
                            best_val_oy = None
                            for ob in range(B):
                                v_oy = 8 * cB[oy][ob]
                                v_oy += 4 * (cAB[x0][oy][a00][ob] + cAB[x0][oy][a01][ob])
                                v_oy += 4 * (cAB[x1][oy][a10][ob] + cAB[x1][oy][a11][ob])
                                for ox, da in zip(other_x, det_a):
                                    v_oy += 8 * cAB[ox][oy][da][ob]
                                if best_val_oy is None or v_oy > best_val_oy:
                                    best_val_oy = v_oy
                                    best_ob = ob
                            assert best_val_oy is not None
                            r_oy += best_val_oy
                            best_oy_out.append(best_ob)

                        tot_r = r_a + br0 + br1 + r_oy
                        tot_s = bs0 + bs1
                        if _gt(tot_r, tot_s, best_r, best_s):
                            best_r, best_s = tot_r, tot_s
                            a_spec: list[dict[str, object]] = [{} for _ in range(X)]
                            a_spec[x0] = {"basis": "Z", "outcomes": [pa0[0], pa0[1]]}
                            a_spec[x1] = {"basis": "X", "outcomes": [pa1[0], pa1[1]]}
                            for ox, da in zip(other_x, det_a):
                                a_spec[ox] = {"basis": "det", "outcome": int(da)}
                            b_spec: list[dict[str, object]] = [{} for _ in range(Y)]
                            assert best_b0 is not None and best_b1 is not None
                            b_spec[y0] = {"basis": "D+", "outcomes": [best_b0[0], best_b0[1]]}
                            b_spec[y1] = {"basis": "D-", "outcomes": [best_b1[0], best_b1[1]]}
                            for oy, db in zip(other_y, best_oy_out):
                                b_spec[oy] = {"basis": "det", "outcome": int(db)}
                            best_spec = (a_spec, b_spec)

    if best_spec is None:
        return None
    rep = verify_two_qubit_violation_qs2_general(X, Y, A, B, c, b, best_spec[0], best_spec[1])
    assert rep["violated"] is True
    return rep


# ---------------------------------------------------------------------------------------------
# Exact Rational Projective Measurement Verification via Cayley Transform U = (I-S)(I+S)^{-1}
# ---------------------------------------------------------------------------------------------


def _mat_inv_q(M: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(M)
    A = [[M[i][j] for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = None
        for i in range(col, n):
            if A[i][col] != 0:
                piv = i
                break
        if piv is None:
            raise ValueError("Matrix is singular over Q")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        A[col] = [x / pv for x in A[col]]
        for i in range(n):
            if i != col and A[i][col] != 0:
                fac = A[i][col]
                A[i] = [A[i][j] - fac * A[col][j] for j in range(2 * n)]
    return [row[n:] for row in A]


def exact_cayley_orthogonal(dim: int, skew_upper: Sequence[str | int | Fraction]) -> list[list[Fraction]]:
    """Construct exact U = (I - S)(I + S)^{-1} in SO(dim, Q) from upper-triangular entries of S."""
    expected = dim * (dim - 1) // 2
    if len(skew_upper) != expected:
        raise ValueError(f"Expected {expected} upper-triangular skew entries for dim={dim}")
    S = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
    idx = 0
    for i in range(dim):
        for j in range(i + 1, dim):
            val = Fraction(skew_upper[idx])
            S[i][j] = val
            S[j][i] = -val
            idx += 1
    I_plus_S = [[Fraction(1 if i == j else 0) + S[i][j] for j in range(dim)] for i in range(dim)]
    I_minus_S = [[Fraction(1 if i == j else 0) - S[i][j] for j in range(dim)] for i in range(dim)]
    inv = _mat_inv_q(I_plus_S)
    U = [
        [sum(I_minus_S[i][k] * inv[k][j] for k in range(dim)) for j in range(dim)]
        for i in range(dim)
    ]
    # Exact orthogonality certificate U^T U == I
    for i in range(dim):
        for j in range(dim):
            dot = sum(U[k][i] * U[k][j] for k in range(dim))
            assert dot == (Fraction(1) if i == j else Fraction(0))
    return U


def verify_rational_projective_violation(
    X: int,
    Y: int,
    A: int,
    B: int,
    c: Sequence[int],
    b: int,
    dim: int,
    psi_int: Sequence[int],
    alice_cayley: Sequence[Sequence[str | int | Fraction]],
    bob_cayley: Sequence[Sequence[str | int | Fraction]],
    alice_groups: Sequence[Sequence[int]],
    bob_groups: Sequence[Sequence[int]],
) -> dict[str, object]:
    """Verify an exact rational (Q) d-dimensional projective quantum strategy violates c . p <= b.

    - State: pure state |psi> = psi_int / ||psi_int|| in R^{dim x dim} (psi_int[i*dim + j] = <i,j|psi>).
    - For each Alice setting x (resp. Bob setting y):
      * U = (I - S)(I + S)^{-1} in SO(dim, Q) is exact orthogonal;
      * column k of U gives exact rank-1 projector |u_k><u_k|;
      * alice_groups[x][k] in {0..A-1} assigns basis vector k to outcome a (so projectors partition I_d).
    - All Born probabilities p(a,b|x,y) = sum_{k: grpA=a, l: grpB=b} (u_k^T Psi v_l)^2 / ||Psi||_F^2
      are computed in exact Fraction arithmetic over Q!
    """
    if dim < 2 or len(psi_int) != dim * dim:
        raise ValueError("Invalid dim or psi_int length")
    for x_val in psi_int:
        if isinstance(x_val, bool) or not isinstance(x_val, int):
            raise TypeError("psi_int must contain exact ints")
    Psi = [[Fraction(psi_int[i * dim + j]) for j in range(dim)] for i in range(dim)]
    norm_sq = sum(Psi[i][j] * Psi[i][j] for i in range(dim) for j in range(dim))
    if norm_sq <= 0:
        raise ValueError("State vector psi_int must be nonzero")

    assert len(alice_cayley) == X and len(alice_groups) == X
    assert len(bob_cayley) == Y and len(bob_groups) == Y

    UA = [exact_cayley_orthogonal(dim, s) for s in alice_cayley]
    UB = [exact_cayley_orthogonal(dim, s) for s in bob_cayley]

    for x in range(X):
        assert len(alice_groups[x]) == dim
        for g in alice_groups[x]:
            assert isinstance(g, int) and not isinstance(g, bool) and 0 <= g < A
    for y in range(Y):
        assert len(bob_groups[y]) == dim
        for g in bob_groups[y]:
            assert isinstance(g, int) and not isinstance(g, bool) and 0 <= g < B

    # Precompute marginals:
    # p_A(a|x) = sum_{k: grpA[x][k]==a} ||u_k^T Psi||^2 / norm_sq
    # p_B(b|y) = sum_{l: grpB[y][l]==b} ||Psi v_l||^2 / norm_sq
    # p(a,b|x,y) = sum_{k: grpA[x][k]==a, l: grpB[y][l]==b} (u_k^T Psi v_l)^2 / norm_sq
    p_cg: list[Fraction] = []
    # Alice marginals
    UA_Psi: list[list[list[Fraction]]] = []
    for x in range(X):
        # M[k][j] = (u_k^T Psi)_j = sum_i UA[x][i][k] * Psi[i][j]
        M_x = [
            [sum(UA[x][i][k] * Psi[i][j] for i in range(dim)) for j in range(dim)]
            for k in range(dim)
        ]
        UA_Psi.append(M_x)
        probs_a = [Fraction(0)] * A
        for k in range(dim):
            probs_a[alice_groups[x][k]] += sum(v * v for v in M_x[k]) / norm_sq
        assert sum(probs_a) == Fraction(1)
        p_cg.extend(probs_a[: A - 1])

    # Bob marginals
    for y in range(Y):
        probs_b = [Fraction(0)] * B
        for l in range(dim):
            vec = [sum(Psi[i][j] * UB[y][j][l] for j in range(dim)) for i in range(dim)]
            probs_b[bob_groups[y][l]] += sum(v * v for v in vec) / norm_sq
        assert sum(probs_b) == Fraction(1)
        p_cg.extend(probs_b[: B - 1])

    # Joint probabilities
    for x in range(X):
        M_x = UA_Psi[x]
        for y in range(Y):
            probs_ab = [[Fraction(0)] * B for _ in range(A)]
            for k in range(dim):
                ga = alice_groups[x][k]
                for l in range(dim):
                    gb = bob_groups[y][l]
                    amp = sum(M_x[k][j] * UB[y][j][l] for j in range(dim))
                    probs_ab[ga][gb] += (amp * amp) / norm_sq
            assert sum(probs_ab[a][b_i] for a in range(A) for b_i in range(B)) == Fraction(1)
            for oa in range(A - 1):
                for ob in range(B - 1):
                    p_cg.append(probs_ab[oa][ob])

    assert len(p_cg) == len(c)
    val = sum((Fraction(ci) * pi for ci, pi in zip(c, p_cg, strict=True)), Fraction(0))
    violation = val - Fraction(b)
    return {
        "kind": "rational_projective_q",
        "dim": int(dim),
        "violated": bool(violation > 0),
        "quantum_value": str(val),
        "violation": str(violation),
        "psi_int": [int(v) for v in psi_int],
        "alice_cayley": [[str(Fraction(v)) for v in row] for row in alice_cayley],
        "bob_cayley": [[str(Fraction(v)) for v in row] for row in bob_cayley],
        "alice_groups": [[int(g) for g in row] for row in alice_groups],
        "bob_groups": [[int(g) for g in row] for row in bob_groups],
    }
