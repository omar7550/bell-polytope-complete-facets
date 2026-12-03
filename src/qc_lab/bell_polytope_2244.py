"""Exact polyhedral and algebraic-quantum oracle for the (2,2,A,B) Bell polytopes.

Provides 100% exact (integer / Fraction / Q(sqrt(2))) verification of:
* deterministic vertices in Collins-Gisin (CG) coordinates and the 4AB positivity inequalities;
* exact facet certificates (primitivity, validity on all A^2 B^2 deterministic vertices,
  and exact affine rank D - 1 over Q);
* exact symmetry canonicalization, stabilizer order |G_f|, and orbit size |G| / |G_f| under
  G = (S_A^2 rtimes S_2) x (S_B^2 rtimes S_2) [rtimes S_2 when A == B];
* exact unified ridge rotation f' = primitive(r + alpha* f);
* exact non-signalling (NS) extreme vertex verification;
* exact two-qubit projective POVM quantum violations in Q(sqrt(2)) (via qc_lab.qsqrt2.QS2).

No floating-point arithmetic is used in any verification or decision in this module.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from fractions import Fraction
from typing import Sequence

from qc_lab.qsqrt2 import QS2, SQRT2, psd_ldl

__all__ = [
    "SymmetryCanonicalizer",
    "build_positivity_ineqs",
    "build_scenario",
    "cg_dimension",
    "effective_outcome_signature",
    "exact_nullspace_1d_int",
    "exact_rank_q",
    "exact_rotate_from_ridge_ineq",
    "find_two_qubit_violation_qs2",
    "group_order",
    "two_qubit_projectors_qs2",
    "verify_facet_exact",
    "verify_ns_vertex_exact",
    "verify_two_qubit_violation_qs2",
]


def cg_dimension(A: int, B: int) -> int:
    """Affine Collins-Gisin dimension D = 2(A-1) + 2(B-1) + 4(A-1)(B-1) for (2,2,A,B)."""
    return 2 * (A - 1) + 2 * (B - 1) + 4 * (A - 1) * (B - 1)


def group_order(A: int, B: int) -> int:
    """Order of the full Bell relabeling symmetry group G(2,2,A,B)."""
    g_a = 2 * (math.factorial(A) ** 2)
    g_b = 2 * (math.factorial(B) ** 2)
    return g_a * g_b * (2 if A == B else 1)


def build_scenario(A: int, B: int) -> tuple[list[tuple[int, ...]], list[tuple[int, int, int, int]], int]:
    """Build all A^2 * B^2 deterministic vertices in CG coordinates for (2,2,A,B).

    Coordinate order:
      - Alice marginals: p_A(a|x) for x in {0,1}, a in {0..A-2}
      - Bob marginals:   p_B(b|y) for y in {0,1}, b in {0..B-2}
      - Joint probs:     p(a,b|x,y) for x in {0,1}, y in {0,1}, a in {0..A-2}, b in {0..B-2}
    """
    D = cg_dimension(A, B)
    verts: list[tuple[int, ...]] = []
    labels: list[tuple[int, int, int, int]] = []
    for a0 in range(A):
        for a1 in range(A):
            for b0 in range(B):
                for b1 in range(B):
                    a = (a0, a1)
                    b = (b0, b1)
                    vec: list[int] = []
                    for x in range(2):
                        for oa in range(A - 1):
                            vec.append(1 if a[x] == oa else 0)
                    for y in range(2):
                        for ob in range(B - 1):
                            vec.append(1 if b[y] == ob else 0)
                    for x in range(2):
                        for y in range(2):
                            for oa in range(A - 1):
                                for ob in range(B - 1):
                                    vec.append(1 if (a[x] == oa and b[y] == ob) else 0)
                    assert len(vec) == D
                    verts.append(tuple(vec))
                    labels.append((a0, a1, b0, b1))
    return verts, labels, D


def build_positivity_ineqs(
    A: int, B: int
) -> tuple[list[tuple[int, ...]], list[int], list[tuple[int, int, int, int]]]:
    """Build exact positivity inequalities A_pos[i] . p <= b_pos[i] in CG coordinates.

    Returns (A_pos, b_pos, pos_coords) where pos_coords[i] = (x, y, a, b) corresponds to
    the non-negativity constraint p(a,b|x,y) >= 0 written as b_pos[i] - A_pos[i] . p >= 0.
    """
    D = cg_dimension(A, B)

    def idx_a(x: int, oa: int) -> int:
        return x * (A - 1) + oa

    def idx_b(y: int, ob: int) -> int:
        return 2 * (A - 1) + y * (B - 1) + ob

    def idx_ab(x: int, y: int, oa: int, ob: int) -> int:
        return 2 * (A - 1) + 2 * (B - 1) + ((x * 2 + y) * (A - 1) + oa) * (B - 1) + ob

    rows: list[tuple[int, ...]] = []
    rhs: list[int] = []
    coords: list[tuple[int, int, int, int]] = []
    for x in range(2):
        for y in range(2):
            for a in range(A - 1):
                for b in range(B - 1):
                    row = [0] * D
                    row[idx_ab(x, y, a, b)] = -1
                    rows.append(tuple(row))
                    rhs.append(0)
                    coords.append((x, y, a, b))
            for a in range(A - 1):
                row = [0] * D
                row[idx_a(x, a)] = -1
                for b in range(B - 1):
                    row[idx_ab(x, y, a, b)] = 1
                rows.append(tuple(row))
                rhs.append(0)
                coords.append((x, y, a, B - 1))
            for b in range(B - 1):
                row = [0] * D
                row[idx_b(y, b)] = -1
                for a in range(A - 1):
                    row[idx_ab(x, y, a, b)] = 1
                rows.append(tuple(row))
                rhs.append(0)
                coords.append((x, y, A - 1, b))
            row = [0] * D
            for a in range(A - 1):
                row[idx_a(x, a)] = 1
            for b in range(B - 1):
                row[idx_b(y, b)] = 1
            for a in range(A - 1):
                for b in range(B - 1):
                    row[idx_ab(x, y, a, b)] = -1
            rows.append(tuple(row))
            rhs.append(1)
            coords.append((x, y, A - 1, B - 1))
    return rows, rhs, coords


def exact_rank_q(rows: Sequence[Sequence[int]]) -> int:
    """Exact rank over Q using sparse-friendly Fraction Gaussian elimination."""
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
    """Exact verification that c . v <= b defines a facet of conv(verts).

    Checks primitivity, validity on all vertices, non-triviality (strictly slack on at least
    one vertex), and exact affine rank D - 1 over Q of the saturating vertex set.
    """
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
        # Affine rank of S equals rank([v - v0 for v in S]) = rank([v, 1]) - 1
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
    if p_den <= 0:
        raise ValueError("p_den must be positive")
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
    """Unified exact rational ridge rotation: f' = primitive(r + alpha* f).

    Here r = (r_c, r_b) has r_c[j_drop] = 0 and defines a facet (ridge) of F = conv(V(f)).
    alpha* = max_{v not in V(f)} (r_c . v - r_b) / (b - c . v) in Q.
    """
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


class SymmetryCanonicalizer:
    """Pure-Python exact G(2,2,A,B) canonicalizer and stabilizer counter for facet incidence masks."""

    def __init__(self, A: int, B: int):
        self.A = A
        self.B = B
        self.symmetric_parties = (A == B)
        self.perms_A = list(itertools.permutations(range(A)))
        self.perms_B = list(itertools.permutations(range(B)))
        self.GA: list[tuple[int, ...]] = []
        for swap in (0, 1):
            for p0 in self.perms_A:
                for p1 in self.perms_A:
                    if swap == 0:
                        perm = tuple(p0[a0] * A + p1[a1] for a0 in range(A) for a1 in range(A))
                    else:
                        perm = tuple(p0[a1] * A + p1[a0] for a0 in range(A) for a1 in range(A))
                    self.GA.append(perm)
        self.group_order = group_order(A, B)

    def _canon_oriented(
        self,
        M: list[list[int]],
        A: int,
        B: int,
        GA: list[tuple[int, ...]],
        perms_B: list[tuple[int, ...]],
    ) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], int]:
        A2 = A * A
        B2 = B * B
        row_sums = [sum(row) for row in M]
        best_rs: tuple[int, ...] | None = None
        best_gAs: list[tuple[int, ...]] = []
        for perm in GA:
            rs = tuple(row_sums[i] for i in perm)
            if best_rs is None or rs > best_rs:
                best_rs = rs
                best_gAs = [perm]
            elif rs == best_rs:
                best_gAs.append(perm)

        bit_weights = [1 << (A2 - 1 - r) for r in range(A2)]
        best_mat: tuple[int, ...] | None = None
        stab = 0
        for perm in best_gAs:
            col_ints = [0] * B2
            for r in range(A2):
                w = bit_weights[r]
                row = M[perm[r]]
                for c in range(B2):
                    if row[c]:
                        col_ints[c] |= w
            grid0 = [[col_ints[b0 * B + b1] for b1 in range(B)] for b0 in range(B)]
            grid1 = [[col_ints[b1 * B + b0] for b1 in range(B)] for b0 in range(B)]
            for grid in (grid0, grid1):
                sorted_rows = [tuple(sorted(grid[r], reverse=True)) for r in range(B)]
                max_r0 = max(sorted_rows)
                for tau0 in perms_B:
                    if sorted_rows[tau0[0]] != max_r0:
                        continue
                    cols = [tuple(grid[tau0[i]][j] for i in range(B)) for j in range(B)]
                    cols.sort(reverse=True)
                    mat = tuple(cols[j][i] for i in range(B) for j in range(B))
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

    def canonicalize(self, inc_mask: Sequence[int]) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], int, int]:
        """Return (canon_key, stab_order, orbit_size) for incidence mask of length A^2 * B^2."""
        A2 = self.A * self.A
        B2 = self.B * self.B
        M = [[int(inc_mask[r * B2 + c]) for c in range(B2)] for r in range(A2)]
        k0, s0 = self._canon_oriented(M, self.A, self.B, self.GA, self.perms_B)
        if not self.symmetric_parties:
            assert self.group_order % s0 == 0
            return k0, s0, self.group_order // s0
        MT = [[M[r][c] for r in range(A2)] for c in range(B2)]
        k1, s1 = self._canon_oriented(MT, self.A, self.B, self.GA, self.perms_B)
        if k0 > k1:
            k, s = k0, s0
        elif k1 > k0:
            k, s = k1, s1
        else:
            k, s = k0, s0 + s1
        assert self.group_order % s == 0
        return k, s, self.group_order // s


# ---------------------------------------------------------------------------------------------
# Exact two-qubit projective POVM verification over Q(sqrt(2))
# ---------------------------------------------------------------------------------------------


def two_qubit_projectors_qs2() -> tuple[list[list[list[list[QS2]]]], list[list[list[list[QS2]]]]]:
    """Exact rank-1 qubit projectors for CHSH-optimal measurements over Q(sqrt(2)).

    Alice: x=0 measures Z, x=1 measures X.
    Bob:   y=0 measures (Z+X)/sqrt(2), y=1 measures (Z-X)/sqrt(2).
    """
    z = QS2(0)
    one = QS2(1)
    half = QS2(Fraction(1, 2))
    nhalf = QS2(Fraction(-1, 2))
    s4 = QS2(0, Fraction(1, 4))  # sqrt(2)/4
    ns4 = QS2(0, Fraction(-1, 4))
    p_plus = half + s4  # (1 + 1/sqrt(2))/2
    p_minus = half - s4  # (1 - 1/sqrt(2))/2

    alice = [
        [
            [[one, z], [z, z]],
            [[z, z], [z, one]],
        ],
        [
            [[half, half], [half, half]],
            [[half, nhalf], [nhalf, half]],
        ],
    ]
    bob = [
        [
            [[p_plus, s4], [s4, p_minus]],
            [[p_minus, ns4], [ns4, p_plus]],
        ],
        [
            [[p_plus, ns4], [ns4, p_minus]],
            [[p_minus, s4], [s4, p_plus]],
        ],
    ]
    return alice, bob


def _mat2_mul(X: list[list[QS2]], Y: list[list[QS2]]) -> list[list[QS2]]:
    return [
        [X[i][0] * Y[0][j] + X[i][1] * Y[1][j] for j in range(2)]
        for i in range(2)
    ]


def _mat2_tr(X: list[list[QS2]]) -> QS2:
    return X[0][0] + X[1][1]


def verify_two_qubit_violation_qs2(
    A: int,
    B: int,
    c: Sequence[int],
    b: int,
    alice_outcomes: Sequence[tuple[int, int]],
    bob_outcomes: Sequence[tuple[int, int]],
) -> dict[str, object]:
    """Verify an exact Q(sqrt(2)) two-qubit projective strategy strictly violates c . p <= b.

    State: |Phi+> = (|00> + |11>) / sqrt(2), so <Phi+| P (x) Q |Phi+> = (1/2) Tr(P Q^T).
    For setting x, alice_outcomes[x] = (a0, a1) assigns projector P^{A,x}_0 to outcome a0,
    projector P^{A,x}_1 to outcome a1 (distinct), and 0 to all remaining outcomes.
    Similarly bob_outcomes[y] = (b0, b1).
    """
    alice_projs, bob_projs = two_qubit_projectors_qs2()
    one = QS2(1)
    z = QS2(0)
    eye = [[one, z], [z, one]]

    # 1. Verify every qubit projector is exact symmetric, idempotent, PSD, and sums to I_2
    for party_projs in (alice_projs, bob_projs):
        for setting in party_projs:
            P0, P1 = setting
            for P in (P0, P1):
                assert P[0][1] == P[1][0], "Projector not symmetric"
                P2 = _mat2_mul(P, P)
                assert P2 == P, "Projector not idempotent"
                ok_psd, _ = psd_ldl(P)
                assert ok_psd, "Projector not PSD"
            assert [[P0[i][j] + P1[i][j] for j in range(2)] for i in range(2)] == eye

    # 2. Validate outcome assignments (distinct outcomes per setting -> valid POVM summing to I_2)
    assert len(alice_outcomes) == 2 and len(bob_outcomes) == 2
    for x in range(2):
        a0, a1 = alice_outcomes[x]
        assert 0 <= a0 < A and 0 <= a1 < A and a0 != a1
    for y in range(2):
        b0, b1 = bob_outcomes[y]
        assert 0 <= b0 < B and 0 <= b1 < B and b0 != b1

    # 3. Compute exact CG behaviour vector p_Q in Q(sqrt(2)) via Born rule (1/2) Tr(P_a Q_b^T)
    zero_mat = [[z, z], [z, z]]
    A_povm = [[zero_mat for _ in range(A)] for _ in range(2)]
    for x in range(2):
        a0, a1 = alice_outcomes[x]
        A_povm[x][a0] = alice_projs[x][0]
        A_povm[x][a1] = alice_projs[x][1]
    B_povm = [[zero_mat for _ in range(B)] for _ in range(2)]
    for y in range(2):
        b0, b1 = bob_outcomes[y]
        B_povm[y][b0] = bob_projs[y][0]
        B_povm[y][b1] = bob_projs[y][1]

    half = QS2(Fraction(1, 2))
    p_cg: list[QS2] = []
    # Alice marginals: (1/2) Tr(A^x_a)
    for x in range(2):
        for oa in range(A - 1):
            p_cg.append(half * _mat2_tr(A_povm[x][oa]))
    # Bob marginals: (1/2) Tr(B^y_b)
    for y in range(2):
        for ob in range(B - 1):
            p_cg.append(half * _mat2_tr(B_povm[y][ob]))
    # Joint: (1/2) Tr(A^x_a B^y_b^T) (real symmetric -> B^T = B)
    for x in range(2):
        for y in range(2):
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
        "violated": violation.sign() > 0,
        "quantum_value_a": str(val.a),
        "quantum_value_b_sqrt2": str(val.b),
        "violation_a": str(violation.a),
        "violation_b_sqrt2": str(violation.b),
    }


def effective_outcome_signature(A: int, B: int, inc_mask: Sequence[int]) -> tuple[tuple[int, int], tuple[int, int]]:
    """Compute exact canonical effective-outcome signature [[a0, a1], [b0, b1]] via outcome equivalence classes.

    Two outcomes on setting x are equivalent iff swapping them preserves the saturating vertex set V(f).
    """
    A2 = A * A
    B2 = B * B

    def _entry(a0: int, a1: int, b0: int, b1: int) -> int:
        return int(inc_mask[(a0 * A + a1) * B2 + (b0 * B + b1)])

    e_a0 = len({tuple(_entry(a0, a1, b0, b1) for a1 in range(A) for b0 in range(B) for b1 in range(B)) for a0 in range(A)})
    e_a1 = len({tuple(_entry(a0, a1, b0, b1) for a0 in range(A) for b0 in range(B) for b1 in range(B)) for a1 in range(A)})
    e_b0 = len({tuple(_entry(a0, a1, b0, b1) for a0 in range(A) for a1 in range(A) for b1 in range(B)) for b0 in range(B)})
    e_b1 = len({tuple(_entry(a0, a1, b0, b1) for a0 in range(A) for a1 in range(A) for b0 in range(B)) for b1 in range(B)})

    pa = (min(e_a0, e_a1), max(e_a0, e_a1))
    pb = (min(e_b0, e_b1), max(e_b0, e_b1))
    if A == B and pb < pa:
        return (pb, pa)
    return (pa, pb)


def find_two_qubit_violation_qs2(
    A: int,
    B: int,
    c: Sequence[int],
    b: int,
) -> dict[str, object] | None:
    """Find the globally optimal embedded CHSH-type two-qubit projective POVM in Q(sqrt(2))!

    Uses exact integer QS2 evaluation exploiting the decoupling of Bob's settings y=0 and y=1
    given Alice's outcome pairs (a0_0, a0_1), (a1_0, a1_1). Returns exact verified report or None.
    """
    # Unpack CG coefficients into fast arrays:
    # cA[x][oa] for oa < A-1 (0 for oa == A-1)
    # cB[y][ob] for ob < B-1 (0 for ob == B-1)
    # cAB[x][y][oa][ob]
    cA = [[0] * A for _ in range(2)]
    cB = [[0] * B for _ in range(2)]
    cAB = [[[[0] * B for _ in range(A)] for _ in range(2)] for _ in range(2)]
    ptr = 0
    for x in range(2):
        for oa in range(A - 1):
            cA[x][oa] = int(c[ptr])
            ptr += 1
    for y in range(2):
        for ob in range(B - 1):
            cB[y][ob] = int(c[ptr])
            ptr += 1
    for x in range(2):
        for y in range(2):
            for oa in range(A - 1):
                for ob in range(B - 1):
                    cAB[x][y][oa][ob] = int(c[ptr])
                    ptr += 1

    # Exact probability values (scaled by 8 so everything is exact integers in Z[sqrt(2)]!):
    #   8 * p_A(u|x) = 4
    #   8 * p_B(v|y) = 4
    #   8 * p(u,v|x,y) = 2 + s(x,y,u,v) * sqrt(2), where s(x,y,u,v) = (-1)^(u ^ v ^ (x*y))!
    # So 8 * (c . p_Q) = R + S * sqrt(2) with R, S in Z!
    # Compare R + S*sqrt(2) exactly via QS2!
    pairs_A = [(a0, a1) for a0 in range(A) for a1 in range(A) if a0 != a1]
    pairs_B = [(b0, b1) for b0 in range(B) for b1 in range(B) if b0 != b1]

    best_val: QS2 | None = None
    best_strat: tuple[list[tuple[int, int]], list[tuple[int, int]]] | None = None

    def _gt(r1: int, s1: int, r2: int, s2: int) -> bool:
        # True iff (r1 - r2) + (s1 - s2)*sqrt(2) > 0
        dr = r1 - r2
        ds = s1 - s2
        if ds == 0:
            return dr > 0
        if dr == 0:
            return ds > 0
        if (dr > 0) == (ds > 0):
            return dr > 0
        return (dr * dr > 2 * ds * ds) if dr > 0 else (2 * ds * ds > dr * dr)

    for pa0 in pairs_A:
        a00, a01 = pa0
        r_a0 = 4 * (cA[0][a00] + cA[0][a01])
        for pa1 in pairs_A:
            a10, a11 = pa1
            r_a = r_a0 + 4 * (cA[1][a10] + cA[1][a11])

            # Optimize y=0 independently (sign(x,0,u,v) = (-1)^(u^v))
            best_b0 = None
            best_r0, best_s0 = 0, 0
            for pb0 in pairs_B:
                b00, b01 = pb0
                r0 = 4 * (cB[0][b00] + cB[0][b01])
                # x=0, y=0: (a00,b00):+, (a00,b01):-, (a01,b00):-, (a01,b01):+
                c0_00 = cAB[0][0][a00][b00]
                c0_01 = cAB[0][0][a00][b01]
                c0_10 = cAB[0][0][a01][b00]
                c0_11 = cAB[0][0][a01][b01]
                # x=1, y=0: same signs!
                c1_00 = cAB[1][0][a10][b00]
                c1_01 = cAB[1][0][a10][b01]
                c1_10 = cAB[1][0][a11][b00]
                c1_11 = cAB[1][0][a11][b01]
                r0 += 2 * (c0_00 + c0_01 + c0_10 + c0_11 + c1_00 + c1_01 + c1_10 + c1_11)
                s0 = (c0_00 - c0_01 - c0_10 + c0_11) + (c1_00 - c1_01 - c1_10 + c1_11)
                if best_b0 is None or _gt(r0, s0, best_r0, best_s0):
                    best_b0 = pb0
                    best_r0, best_s0 = r0, s0

            # Optimize y=1 independently (x=0: (-1)^(u^v); x=1: -(-1)^(u^v))
            best_b1 = None
            best_r1, best_s1 = 0, 0
            for pb1 in pairs_B:
                b10, b11 = pb1
                r1 = 4 * (cB[1][b10] + cB[1][b11])
                c0_00 = cAB[0][1][a00][b10]
                c0_01 = cAB[0][1][a00][b11]
                c0_10 = cAB[0][1][a01][b10]
                c0_11 = cAB[0][1][a01][b11]
                c1_00 = cAB[1][1][a10][b10]
                c1_01 = cAB[1][1][a10][b11]
                c1_10 = cAB[1][1][a11][b10]
                c1_11 = cAB[1][1][a11][b11]
                r1 += 2 * (c0_00 + c0_01 + c0_10 + c0_11 + c1_00 + c1_01 + c1_10 + c1_11)
                s1 = (c0_00 - c0_01 - c0_10 + c0_11) - (c1_00 - c1_01 - c1_10 + c1_11)
                if best_b1 is None or _gt(r1, s1, best_r1, best_s1):
                    best_b1 = pb1
                    best_r1, best_s1 = r1, s1

            tot_r = r_a + best_r0 + best_r1
            tot_s = best_s0 + best_s1
            if best_val is None or _gt(tot_r, tot_s, int(best_val.a * 8), int(best_val.b * 8)):
                best_val = QS2(Fraction(tot_r, 8), Fraction(tot_s, 8))
                assert best_b0 is not None and best_b1 is not None
                best_strat = ([pa0, pa1], [best_b0, best_b1])

    if best_strat is None or best_val is None or (best_val - QS2(b)).sign() <= 0:
        return None
    alice_out, bob_out = best_strat
    rep = verify_two_qubit_violation_qs2(A, B, c, b, alice_out, bob_out)
    assert rep["violated"]
    rep["alice_outcomes"] = [list(p) for p in alice_out]
    rep["bob_outcomes"] = [list(p) for p in bob_out]
    return rep
