"""Exact arithmetic in the real quadratic field Q(sqrt 2) and an exact PSD test over it.

An element is a + b*sqrt(2) with a, b in Q (``fractions.Fraction``).  Q(sqrt 2) is ordered through
its real embedding sqrt(2) = 1.41421..., and every sign is decided by rational comparisons only:

    sign(a + b sqrt 2):
      * b = 0: sign(a);   a = 0: sign(b);
      * a and b of the same sign: that sign;
      * a and b of opposite signs: |a| > |b| sqrt 2  <=>  a^2 > 2 b^2, so the sign is sign(a) if
        a^2 > 2 b^2 and sign(b) if a^2 < 2 b^2.  Equality a^2 = 2 b^2 with a, b != 0 is impossible
        because sqrt 2 is irrational (a/b would be a rational square root of 2).

No floating point is used for any decision.  ``psd_ldl`` is the pivoted LDL^T test of
``qc_lab.oracles.verify_exact_rational_psd`` carried over to Q(sqrt 2): at every step the largest
remaining diagonal entry (exact comparisons) is the pivot; a negative pivot refutes PSD; a zero
pivot requires the whole remaining block to vanish; otherwise the Schur complement is formed
exactly.  A symmetric matrix passes iff it is positive semidefinite in the real embedding.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

__all__ = ["QS2", "SQRT2", "psd_ldl", "qs2", "parse_qs2", "qs2_str"]


@dataclass(frozen=True)
class QS2:
    a: Fraction
    b: Fraction = Fraction(0)

    def __post_init__(self):
        # coerce the coordinates to Fraction (ints, Fractions and rational strings are accepted)
        object.__setattr__(self, "a", Fraction(self.a))
        object.__setattr__(self, "b", Fraction(self.b))

    # -- construction -------------------------------------------------------------------------
    @staticmethod
    def of(x) -> "QS2":
        if isinstance(x, QS2):
            return x
        return QS2(Fraction(x), Fraction(0))

    # -- field operations ---------------------------------------------------------------------
    def __add__(self, o):
        o = QS2.of(o)
        return QS2(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return QS2(-self.a, -self.b)

    def __sub__(self, o):
        o = QS2.of(o)
        return QS2(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return QS2.of(o) - self

    def __mul__(self, o):
        o = QS2.of(o)
        return QS2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def conj(self) -> "QS2":
        """Galois conjugate a - b sqrt 2."""
        return QS2(self.a, -self.b)

    def norm(self) -> Fraction:
        """Field norm (a + b sqrt 2)(a - b sqrt 2) = a^2 - 2 b^2, nonzero for nonzero elements."""
        return self.a * self.a - 2 * self.b * self.b

    def inverse(self) -> "QS2":
        n = self.norm()
        if n == 0:
            raise ZeroDivisionError("inverse of zero in Q(sqrt 2)")
        return QS2(self.a / n, -self.b / n)

    def __truediv__(self, o):
        return self * QS2.of(o).inverse()

    def __rtruediv__(self, o):
        return QS2.of(o) * self.inverse()

    # -- order --------------------------------------------------------------------------------
    def sign(self) -> int:
        sa = (self.a > 0) - (self.a < 0)
        sb = (self.b > 0) - (self.b < 0)
        if sb == 0:
            return sa
        if sa == 0:
            return sb
        if sa == sb:
            return sa
        lhs = self.a * self.a
        rhs = 2 * self.b * self.b
        return sa if lhs > rhs else sb

    def __eq__(self, o):
        if isinstance(o, (int, Fraction)):
            o = QS2.of(o)
        if not isinstance(o, QS2):
            return NotImplemented
        return self.a == o.a and self.b == o.b

    def __hash__(self):
        return hash((self.a, self.b))

    def __lt__(self, o):
        return (self - QS2.of(o)).sign() < 0

    def __le__(self, o):
        return (self - QS2.of(o)).sign() <= 0

    def __gt__(self, o):
        return (self - QS2.of(o)).sign() > 0

    def __ge__(self, o):
        return (self - QS2.of(o)).sign() >= 0

    def is_zero(self) -> bool:
        return self.a == 0 and self.b == 0

    def __float__(self) -> float:  # display only, never used for decisions
        return float(self.a) + float(self.b) * 2**0.5

    def __repr__(self) -> str:
        return f"QS2({self.a}, {self.b})"


SQRT2 = QS2(Fraction(0), Fraction(1))


def qs2(a, b=0) -> QS2:
    return QS2(Fraction(a), Fraction(b))


def qs2_str(x: QS2) -> list[str]:
    """Serialise as [a, b] with rational strings."""
    return [f"{x.a.numerator}/{x.a.denominator}", f"{x.b.numerator}/{x.b.denominator}"]


def parse_qs2(v) -> QS2:
    """Parse [a, b] (strings or numbers) or a single rational into a QS2 element."""
    if isinstance(v, (list, tuple)):
        return QS2(Fraction(v[0]), Fraction(v[1]))
    return QS2(Fraction(v), Fraction(0))


def psd_ldl(matrix) -> tuple[bool, str]:
    """Exact PSD test of a symmetric matrix over Q(sqrt 2) (real embedding), pivoted LDL^T."""
    n = len(matrix)
    if n == 0 or any(len(r) != n for r in matrix):
        return False, "matrix must be non-empty and square"
    w = [[QS2.of(x) for x in row] for row in matrix]
    for i in range(n):
        for j in range(i + 1, n):
            if w[i][j] != w[j][i]:
                return False, f"not symmetric at ({i}, {j})"
    rank = 0
    for k in range(n):
        piv = k
        for idx in range(k + 1, n):
            if w[idx][idx] > w[piv][piv]:
                piv = idx
        d = w[piv][piv]
        s = d.sign()
        if s < 0:
            return False, f"negative pivot at step {k}"
        if s == 0:
            for i in range(k, n):
                for j in range(k, n):
                    if not w[i][j].is_zero():
                        return False, f"zero pivot with nonzero entry ({i}, {j}) at step {k}"
            return True, f"PSD verified exactly over Q(sqrt 2) (rank {rank} of {n})"
        if piv != k:
            w[k], w[piv] = w[piv], w[k]
            for row in w:
                row[k], row[piv] = row[piv], row[k]
        dinv = d.inverse()
        col = [w[i][k] for i in range(k + 1, n)]
        for ii, i in enumerate(range(k + 1, n)):
            if col[ii].is_zero():
                continue
            f = col[ii] * dinv
            for jj, j in enumerate(range(k + 1, n)):
                if not col[jj].is_zero():
                    w[i][j] = w[i][j] - f * col[jj]
        rank += 1
    return True, f"PSD verified exactly over Q(sqrt 2) (rank {rank} of {n})"
