# Exact Complete Facet Classifications of the `(2,2,4,4)`, `(2,3,4,2)`, and `(2,4,4,2)` Local Bell Polytopes

Exact, zero-floating-point complete facet classifications and algebraic $\mathbb{Q}(\sqrt{2})$ two-qubit quantum violation certificates for three previously unproved bipartite Bell scenarios, addressing IQOQI Open Quantum Problem #1 (*All the Bell inequalities*) and Open Quantum Problem #26.B (*quantum violation of every non-trivial tight Bell inequality*), together with seven exact baseline certificates and tractability diagnostics for two larger scenarios.

## Main Proved Results

| Scenario `(X,Y,A,B)` | Dim `D` | Vertices `|V|` | Symmetry `|G|` | NS Orbits | NS Vertices | Facet Classes | Total Facets | OQP #26.B (`Q(sqrt(2))` 2-qubit) | Key Finding |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`(2, 2, 4, 4)`** | 48 | 256 | 2,654,208 | 4 | 204,160 | **34** | **11,665,992** | **33 / 33** | Proves completeness of the 34-class list (Jesus & Zambrini Cruzeiro, 2023; Staufenbiel, `arXiv:2604.22859v1` `34*`; 10 genuine full-outcome `I_2244` classes = 8,598,528 facets); reproduces Barrett et al. (2005) `NS(2,2,4,4)` |
| **`(2, 3, 4, 2)`** | 27 | 128 | 55,296 | 4 | 8,192 | **10** | **24,840** | **9 / 9** | Complete lifting collapse to `L(2,3,3,2)` (0 genuine 4-outcome classes) |
| **`(2, 4, 4, 2)`** | 34 | 256 | 442,368 | 17 | 1,383,808 | **275** | **77,044,336** | **274 / 274** | Sharp phase transition (`Y: 3 -> 4`): 185 full-outcome classes (66,945,024 facets); 254 classes genuinely use 4 Alice outcomes |

### Exact Baseline Certificates & Diagnostics

| Role | Scenario `(X,Y,A,B)` | Dim `D` | `|V|` | `|G|` | NS Orbits | NS Vertices | Facet Classes | Total Facets | Reference / Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline | `(2, 2, 2, 2)` | 8 | 16 | 128 | 2 | 24 | 2 | 24 | Clauser et al. (1969); Fine (1982) |
| Baseline | `(2, 2, 3, 3)` | 24 | 81 | 10,368 | 3 | 1,161 | 4 | 1,116 | Collins & Gisin (2004) |
| Baseline | `(2, 2, 3, 4)` | 34 | 144 | 82,944 | 3 | 9,648 | 9 | 19,128 | Exact liftings of `(2,2,3,3)` |
| Baseline | `(2, 2, 3, 5)` | 44 | 225 | 2,073,600 | 3 | 50,625 | 15 | 286,260 | Jesus & Zambrini Cruzeiro (2023) |
| Baseline | `(2, 3, 3, 2)` | 19 | 72 | 3,456 | 4 | 1,512 | 5 | 1,260 | Cope & Colbeck (2019); Jesus & Zambrini Cruzeiro (2023) |
| Baseline | `(3, 3, 3, 2)` | 27 | 216 | 62,208 | 17 | 324,216 | 25 | 252,558 | Cope & Colbeck (2019); Jesus & Zambrini Cruzeiro (2023) |
| Baseline | `(2, 3, 3, 3)` | 34 | 243 | 93,312 | 23 | 844,587 | 38 | 793,854 | Jesus & Zambrini Cruzeiro (2023) |
| Diagnostic | `(4, 3, 3, 2)` | 35 | 648 | 1,492,992 | — | — | — | — | `timeout_ns_cone_adm` (180s budget, deterministic vertex `active_pos=60`, `|H_w|=2,304`) |
| Diagnostic | `(3, 3, 4, 2)` | 39 | 512 | 3,981,312 | — | — | — | — | `timeout_ns_cone_adm` (180s budget, deterministic vertex `active_pos=63`, `|H_w|=7,776`) |

## Proof Architecture & Exactness Guarantees

1. **Recursive No-Signalling-Bypass Adjacency Decomposition:** Direct expansion of the large positivity facet `p(a,b|x,y) >= 0` is bypassed at every recursion depth via the *Outer-Polytope Bypass Completeness Theorem*: if every ridge of every known non-positivity facet rotates to a known facet (positivity or non-positivity) and every nonlocal extreme vertex of the outer non-signalling polytope `NS_F` is strictly violated by some known non-positivity facet, then the list of facets of `F` is provably complete.
2. **Exact Arithmetic End-to-End:** All committed JSON certificates contain **zero floating-point numbers**. Facet primitivity, validity on all `A^X B^Y` deterministic vertices, affine rank `D - 1` over $\mathbb{Q}$, symmetry canonicalization and stabilizer/orbit arithmetic under $G(X,Y,A,B)$, non-signalling extreme-vertex rank $D$ and strict separation witnesses, and two-qubit projective POVM violations over $\mathbb{Q}(\sqrt{2})$ (including exact `LDL^T` positive-semidefiniteness checks) are verified purely in integer/rational/quadratic-field arithmetic.
3. **Hardened C11 + GMP Double Description & Symmetry Kernels:** Exact arbitrary-precision Double Description (`scripts/oqp1_2244_dd.c`, `scripts/oqp1_bell_phase2_dd.c`) and exact symmetry canonicalizers (`scripts/oqp1_2244_sym.c`, `scripts/oqp1_bell_phase2_sym.c`) compile cleanly with `-std=c11 -O3 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all` and include unit-tested overflow guards and OpenMP atomic abort handling.

## Quick Verification (`./verify.sh`)

### Prerequisites
- Linux / POSIX shell with `gcc` (C11 + OpenMP), `libgmp` headers/library (`-lgmp`), `sha256sum`, and `uv` (with Python 3.12).

### One-Command Verification
```bash
./verify.sh
```
`./verify.sh` runs five checks end-to-end without modifying any tracked file:
1. Verifies `sha256sum -c CHECKSUMS` across every tracked repository file.
2. Compiles all 4 C11 + GMP kernels cleanly with `-std=c11 -O3 -Wall -Wextra -fopenmp -shared -fPIC -fsanitize=undefined -fno-sanitize-recover=all`.
3. Checks deterministic note reproduction (`--check`) for both `docs/oqp1_2244_complete_facets_note.md` and `docs/oqp1_bell_phase2_note.md`.
4. Runs all 25 exact verification, tamper-rejection, UBSan C kernel, overflow-fallback, and hygiene tests via `pytest -v -W error`.
5. Executes live zero-float end-to-end completeness replays on `(2,2,2,2)`, `(2,2,3,3)`, `(2,2,3,4)`, `(2,3,3,2)`, and `(2,3,4,2)`, verifying exact class, facet, NS vertex, and quantum violation counts from scratch.

### Full Completeness Replays (Larger Targets)

The pytest suite and `./verify.sh` independently certify every facet, NS vertex, separation witness, symmetry orbit, and $\mathbb{Q}(\sqrt{2})$ quantum violation in all committed JSON certificates, plus live end-to-end completeness replays on the five fast scenarios. To replay full completeness from scratch on the larger scenarios:

```bash
# Replay (2,2,4,4) (and optionally all (2,2,A,B) baselines)
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 nice -n 15 \
  uv run --python 3.12 python scripts/oqp1_2244_prove_complete.py --scenarios 2244

# Replay (2,4,4,2) (and optionally (2,3,3,2), (3,3,3,2), (2,3,3,3), (2,3,4,2))
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 nice -n 15 \
  uv run --python 3.12 python scripts/oqp1_bell_phase2_prove.py --scenarios 2442
```

## Repository Layout

```text
.
├── CHECKSUMS                                # SHA-256 manifest of all tracked files
├── LICENSE                                  # MIT License
├── README.md                                # Overview, summary tables, and verification guide
├── pyproject.toml                           # Python 3.12 package metadata (numpy, scipy, pytest)
├── verify.sh                                # One-command end-to-end verification script
├── data/
│   ├── oqp1_2244/                           # Exact integer/rational JSON certificates for (2,2,A,B)
│   │   ├── baseline_2222.json
│   │   ├── baseline_2233.json
│   │   ├── baseline_2234.json
│   │   ├── baseline_2235.json
│   │   └── complete_2244.json
│   └── oqp1_bell_phase2/                    # Exact integer/rational JSON certificates for general (X,Y,A,B)
│       ├── baseline_2332.json
│       ├── baseline_2333.json
│       ├── baseline_3332.json
│       ├── complete_2342.json
│       ├── complete_2442.json
│       ├── diag_3342.json
│       └── diag_4332.json
├── docs/
│   ├── oqp1_2244_complete_facets_note.md    # Deterministically rendered note for (2,2,4,4)
│   └── oqp1_bell_phase2_note.md             # Deterministically rendered note for (2,3,4,2) & (2,4,4,2)
├── scripts/
│   ├── oqp1_2244_dd.c                       # Exact C11+GMP Double Description kernel for (2,2,A,B)
│   ├── oqp1_2244_sym.c                      # Exact symmetry canonicalizer for (2,2,A,B)
│   ├── oqp1_2244_prove_complete.py          # Recursive NS-bypass completeness prover for (2,2,A,B)
│   ├── oqp1_2244_write_note.py              # Deterministic note renderer & --check verifier
│   ├── oqp1_bell_phase2_dd.c                # Generalized C11+GMP Double Description kernel
│   ├── oqp1_bell_phase2_sym.c               # Generalized exact G(X,Y,A,B) symmetry engine
│   ├── oqp1_bell_phase2_prove.py            # Polarity cone-ADM + barycentric NS-bypass prover
│   └── oqp1_bell_phase2_write_note.py       # Deterministic note renderer & --check verifier
├── src/qc_lab/
│   ├── __init__.py
│   ├── qsqrt2.py                            # Exact Q(sqrt(2)) field arithmetic & LDL^T PSD verifier
│   ├── bell_polytope_2244.py                # Exact oracles for (2,2,A,B) polytopes & quantum violations
│   └── bell_polytope_general.py             # Exact oracles for general (X,Y,A,B) polytopes
└── tests/
    ├── test_oqp1_2244.py                    # 10 exact verification, tamper, UBSan, and note tests
    └── test_oqp1_bell_phase2.py             # 15 exact verification, tamper, UBSan, and note tests
```

## References

1. J. F. Clauser, M. A. Horne, A. Shimony, and R. A. Holt, *Proposed Experiment to Test Local Hidden-Variable Theories*, Phys. Rev. Lett. **23**, 880 (1969).
2. A. Fine, *Hidden Variables, Joint Probability, and the Bell Inequalities*, Phys. Rev. Lett. **48**, 291 (1982).
3. D. Collins and N. Gisin, *A relevant two qubit Bell inequality inequivalent to the CHSH inequality*, J. Phys. A: Math. Gen. **37**, 1775 (2004), `quant-ph/0306129`.
4. J. Barrett, N. Linden, S. Massar, S. Pironio, S. Popescu, and D. Roberts, *Nonlocal correlations as an information-theoretic resource*, Phys. Rev. A **71**, 022101 (2005), `quant-ph/0404097`.
5. T. Cope and R. Colbeck, *Bell inequalities from no-signaling distributions*, Phys. Rev. A **100**, 022114 (2019), `arXiv:1812.10017v3`.
6. J. Jesus and E. Zambrini Cruzeiro, *Tight Bell inequalities from polytope slices*, Phys. Rev. A **108**, 052220 (2023), `arXiv:2212.03212v3`.
7. Staufenbiel, `arXiv:2604.22859v1` (2026) (listing `(2,2,4,4)` as `34*` pending completeness proof).
8. IQOQI Vienna, *Open Quantum Problems*: Problem #1 (*All the Bell inequalities*) and Problem #26.B (*Quantum violation of every non-trivial tight Bell inequality*).

## License

MIT License. See [LICENSE](LICENSE).
