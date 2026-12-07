"""Exact verification tests for the complete facet classification of (2,2,4,4) and baselines."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from qc_lab.bell_polytope_2244 import (
    SymmetryCanonicalizer,
    build_positivity_ineqs,
    build_scenario,
    effective_outcome_signature,
    verify_facet_exact,
    verify_ns_vertex_exact,
    verify_two_qubit_violation_qs2,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "oqp1_2244"

PINNED_SCENARIO_COUNTS: dict[tuple[int, int, int, int], tuple[int, int, int]] = {
    (2, 2, 2, 2): (2, 24, 24),
    (2, 2, 3, 3): (4, 1116, 1161),
    (2, 2, 3, 4): (9, 19128, 9648),
    (2, 2, 3, 5): (15, 286260, 50625),
    (2, 2, 4, 4): (34, 11665992, 204160),
}


def _assert_no_floats(obj, path: str = "$") -> None:
    if isinstance(obj, float):
        raise AssertionError(f"Float found in exact certificate at {path}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_floats(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_floats(v, f"{path}[{idx}]")


def _verify_scenario_certificate(
    fname: str | Path,
    expected_classes: int | None = None,
    expected_facets: int | None = None,
    expected_ns_verts: int | None = None,
):
    path = fname if isinstance(fname, Path) else (DATA / fname)
    rec = json.loads(path.read_text(encoding="latin-1" if str(path).endswith(".pdf") else "utf-8"))
    _assert_no_floats(rec)

    sc_key = tuple(rec["scenario"])
    if sc_key in PINNED_SCENARIO_COUNTS:
        pin_c, pin_f, pin_ns = PINNED_SCENARIO_COUNTS[sc_key]
        expected_classes = pin_c if expected_classes is None else expected_classes
        expected_facets = pin_f if expected_facets is None else expected_facets
        expected_ns_verts = pin_ns if expected_ns_verts is None else expected_ns_verts
    assert expected_classes is not None and expected_facets is not None and expected_ns_verts is not None

    _, _, A, B = rec["scenario"]
    assert rec["complete"] is True
    assert rec["n_classes"] == expected_classes
    assert len(rec["classes"]) == expected_classes
    assert rec["total_facets"] == expected_facets
    assert rec["ns_total_vertices"] == expected_ns_verts

    V, _, D = build_scenario(A, B)
    assert rec["dimension_D"] == D
    assert rec["n_vertices"] == len(V)

    A_pos, b_pos, _ = build_positivity_ineqs(A, B)
    # 1. Verify every NS vertex orbit exactly
    assert sum(o["orbit"] for o in rec["ns_orbits"]) == expected_ns_verts
    nonlocal_ns_reps: list[tuple[int, tuple[int, ...]]] = []
    seen_ns_reps: set[tuple[int, tuple[int, ...]]] = set()
    for orb in rec["ns_orbits"]:
        chk = verify_ns_vertex_exact(A_pos, b_pos, orb["p_num"], orb["denom"])
        assert chk["is_extreme_vertex"], f"Invalid NS vertex in {path.name}: {orb}"
        assert chk["n_active_pos"] == orb["active_pos"]
        assert rec["group_order"] % orb["stab"] == 0
        assert rec["group_order"] // orb["stab"] == orb["orbit"]
        rep = (int(orb["denom"]), tuple(int(x) for x in orb["p_num"]))
        assert rep not in seen_ns_reps, f"Duplicate NS representative in {path.name}: {rep}"
        seen_ns_reps.add(rep)
        if orb["denom"] > 1:
            nonlocal_ns_reps.append(rep)

    # 2. Verify every facet class: exact facet test, exact orbit size, pairwise inequivalence, exact Q(sqrt(2)) violation
    canon = SymmetryCanonicalizer(A, B)
    seen_keys = set()
    nonpos_keys = set()
    sum_orbits = 0
    n_pos = 0
    for cls in rec["classes"]:
        c = cls["c"]
        b = cls["b"]
        fchk = verify_facet_exact(V, c, b)
        assert fchk["is_facet"], f"Class {cls['id']} of {path.name} failed exact facet test"
        assert fchk["n_sat"] == cls["n_sat"]
        assert fchk["affine_rank"] == D - 1 == cls["affine_rank"]

        inc = [0] * len(V)
        for idx in fchk["sat_indices"]:
            inc[idx] = 1

        key, stab, orb = canon.canonicalize(inc)
        assert key not in seen_keys, f"Duplicate G-orbit in {path.name} at class {cls['id']}"
        seen_keys.add(key)
        assert stab == cls["stab"], f"Stab mismatch in {path.name} class {cls['id']}: {stab} vs {cls['stab']}"
        assert orb == cls["orbit"], f"Orbit mismatch in {path.name} class {cls['id']}: {orb} vs {cls['orbit']}"
        sum_orbits += orb

        sig = effective_outcome_signature(A, B, inc)
        assert [list(sig[0]), list(sig[1])] == cls["effective_outcomes"]

        if cls["family"] == "positivity":
            n_pos += 1
            assert cls["two_qubit_qs2_violation"] is None
        else:
            nonpos_keys.add(key)
            qv = cls["two_qubit_qs2_violation"]
            assert qv is not None and qv["violated"] is True
            qchk = verify_two_qubit_violation_qs2(
                A,
                B,
                c,
                b,
                [tuple(p) for p in qv["alice_outcomes"]],
                [tuple(p) for p in qv["bob_outcomes"]],
            )
            assert qchk["violated"] is True
            assert qchk["violation_a"] == qv["violation_a"]
            assert qchk["violation_b_sqrt2"] == qv["violation_b_sqrt2"]

    assert n_pos == 1
    assert sum_orbits == expected_facets

    # 3. Verify every nonlocal NS orbit has an exact strict violation witness bound to
    #    both its exact full NS coordinates and a listed non-positivity facet orbit
    witnesses = rec["ns_violation_witnesses"]
    assert len(witnesses) == len(nonlocal_ns_reps)
    wit_ns_reps = [(int(w["ns_denom"]), tuple(int(x) for x in w["ns_p_num"])) for w in witnesses]
    assert len(set(wit_ns_reps)) == len(wit_ns_reps), f"Duplicate NS witness in {path.name}"
    assert set(wit_ns_reps) == set(nonlocal_ns_reps), f"NS witness coordinates mismatch in {path.name}"
    for w in witnesses:
        assert w["violation_den"] == w["ns_denom"]
        fchk = verify_facet_exact(V, w["facet_c"], w["facet_b"])
        assert fchk["is_facet"]
        w_inc = [0] * len(V)
        for idx in fchk["sat_indices"]:
            w_inc[idx] = 1
        w_key, _, _ = canon.canonicalize(w_inc)
        assert w_key in nonpos_keys, f"NS witness facet in {path.name} does not match any listed proper facet orbit"
        lhs = sum(c * p for c, p in zip(w["facet_c"], w["ns_p_num"], strict=True))
        assert lhs - w["facet_b"] * w["ns_denom"] == w["violation_num"] > 0


def test_baseline_2222_exact():
    _verify_scenario_certificate("baseline_2222.json", expected_classes=2, expected_facets=24, expected_ns_verts=24)


def test_baseline_2233_exact():
    _verify_scenario_certificate("baseline_2233.json", expected_classes=4, expected_facets=1116, expected_ns_verts=1161)


def test_baseline_2234_exact():
    _verify_scenario_certificate("baseline_2234.json", expected_classes=9, expected_facets=19128, expected_ns_verts=9648)


def test_baseline_2235_exact():
    _verify_scenario_certificate(
        "baseline_2235.json", expected_classes=15, expected_facets=286260, expected_ns_verts=50625
    )


def test_complete_2244_exact():
    _verify_scenario_certificate(
        "complete_2244.json",
        expected_classes=34,
        expected_facets=11665992,
        expected_ns_verts=204160,
    )
    rec = json.loads((DATA / "complete_2244.json").read_text())
    # Cross-check exact published count from arXiv:2212.03212v3 (34 classes, 11,665,992 facets, 10 non-lifted)
    assert rec["n_classes"] == 34
    assert rec["total_facets"] == 11665992
    non_lifted = [cls for cls in rec["classes"] if cls["family"] == "I_2244"]
    assert len(non_lifted) == 10


def test_dropped_class_2244_and_witness_tamper_rejected(tmp_path: Path):
    """Dropping class 34 (with adjusted counts) or tampering NS witness coordinates MUST fail."""
    rec = json.loads((DATA / "complete_2244.json").read_text())
    dropped = [cls for cls in rec["classes"] if cls["id"] == 34]
    assert len(dropped) == 1
    rec["classes"] = [cls for cls in rec["classes"] if cls["id"] != 34]
    rec["n_classes"] -= 1
    rec["total_facets"] -= dropped[0]["orbit"]
    tampered = tmp_path / "tampered_2244_dropped_34.json"
    tampered.write_text(json.dumps(rec))
    with pytest.raises(AssertionError):
        _verify_scenario_certificate(tampered)

    rec2 = json.loads((DATA / "complete_2244.json").read_text())
    rec2["ns_violation_witnesses"][0]["ns_p_num"][0] += 1
    tampered_ns = tmp_path / "tampered_2244_ns_coords.json"
    tampered_ns.write_text(json.dumps(rec2))
    with pytest.raises(AssertionError):
        _verify_scenario_certificate(tampered_ns)


def test_dd_kernel_ubsan_dim2_and_int128_overflow(tmp_path: Path):
    """Compile scripts/oqp1_2244_dd.c under UBSan and verify dim-2 and near-INT64_MAX paths."""
    harness = tmp_path / "test_dd_2244_ubsan.c"
    exe = tmp_path / "test_dd_2244_ubsan"
    harness.write_text(
        r"""
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int dd_enumerate_cone(
    const int64_t *A_in, int m, int d, int max_rays, double time_limit,
    int *out_n_rays, uint64_t *out_z, int64_t *out_r64, int32_t *out_fits64, int *out_peak_rays
);
extern int dd_eval_row_sign_i64(const int64_t *a_row, const int64_t *r_row, int d);

static int has_ray2(const int64_t *r64, int n, int64_t x, int64_t y) {
    for (int i = 0; i < n; i++) {
        if (r64[2 * i] == x && r64[2 * i + 1] == y) return 1;
    }
    return 0;
}

int main(void) {
    /* 1. Dim-2 cone {x >= 0, y >= 0, x - y >= 0}: triggers zpop == 0 / best_bit == -1 */
    const int64_t A2[6] = {1, 0, 0, 1, 1, -1};
    int out_n = 0, out_peak = 0;
    uint64_t out_z[16 * 4];
    int64_t out_r64[16 * 2];
    int32_t out_fits[16];
    int st = dd_enumerate_cone(A2, 3, 2, 16, 10.0, &out_n, out_z, out_r64, out_fits, &out_peak);
    assert(st == 0);
    assert(out_n == 2);
    assert(out_fits[0] == 1 && out_fits[1] == 1);
    assert(has_ray2(out_r64, out_n, 1, 0));
    assert(has_ray2(out_r64, out_n, 1, 1));

    /* 1b. Dim-2 cone with 4 rows {x >= 0, y >= 0, x - y >= 0, 2x - 3y >= 0} */
    const int64_t A2b[8] = {1, 0, 0, 1, 1, -1, 2, -3};
    st = dd_enumerate_cone(A2b, 4, 2, 16, 10.0, &out_n, out_z, out_r64, out_fits, &out_peak);
    assert(st == 0);
    assert(out_n == 2);
    assert(has_ray2(out_r64, out_n, 1, 0));
    assert(has_ray2(out_r64, out_n, 3, 2));

    /* 2. Three near-INT64_MAX products would overflow signed __int128 without pre-check */
    const int64_t M = INT64_MAX - 1;
    const int64_t a_pos[3] = {M, M, M};
    const int64_t r_pos[3] = {M, M, M};
    const int64_t r_neg[3] = {-M, -M, -M};
    assert(dd_eval_row_sign_i64(a_pos, r_pos, 3) == 1);
    assert(dd_eval_row_sign_i64(a_pos, r_neg, 3) == -1);

    const int64_t a4[4] = {M, M, M, M};
    const int64_t r4_zero[4] = {M, M, -M, -M};
    const int64_t r4_pos[4] = {M, M, -M, -(M - 1)};
    const int64_t r4_neg[4] = {M - 1, M, -M, -M};
    assert(dd_eval_row_sign_i64(a4, r4_zero, 4) == 0);
    assert(dd_eval_row_sign_i64(a4, r4_pos, 4) == 1);
    assert(dd_eval_row_sign_i64(a4, r4_neg, 4) == -1);

    const int64_t a_min[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
    const int64_t r_min[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
    assert(dd_eval_row_sign_i64(a_min, r_min, 3) == 1);

    /* 3. Near-INT64_MAX 3D cone via dd_enumerate_cone */
    const int64_t A3[12] = {M, 0, 0, 0, M, 0, 0, 0, M, M, M, -M};
    int64_t out_r64_3[16 * 3];
    st = dd_enumerate_cone(A3, 4, 3, 16, 10.0, &out_n, out_z, out_r64_3, out_fits, &out_peak);
    assert(st == 0);
    assert(out_n == 4);

    /* 4. Deterministic atomic abort: ray-cap (-1) and immediate timeout (-3) */
    const int64_t Acube[18] = {1, 0, 1, -1, 0, 1, 0, 1, 1, 0, -1, 1, 1, 1, 1, -1, -1, 1};
    st = dd_enumerate_cone(Acube, 6, 3, 4, 10.0, &out_n, out_z, out_r64_3, out_fits, &out_peak);
    assert(st == -1);
    st = dd_enumerate_cone(Acube, 6, 3, 16, 1e-9, &out_n, out_z, out_r64_3, out_fits, &out_peak);
    assert(st == -3);

    /* 5. Multi-threaded OpenMP atomic abort (d=12, m=22 -> np*nn > 50000 activates OpenMP) */
    int64_t A12[22 * 12];
    for (int i = 0; i < 22 * 12; i++) A12[i] = 0;
    for (int j = 0; j < 11; j++) {
        A12[(2 * j) * 12 + j] = 1;
        A12[(2 * j) * 12 + 11] = 1;
        A12[(2 * j + 1) * 12 + j] = -1;
        A12[(2 * j + 1) * 12 + 11] = 1;
    }
    uint64_t *z12 = (uint64_t *)calloc(1500 * 4, sizeof(uint64_t));
    int64_t *r12 = (int64_t *)calloc(1500 * 12, sizeof(int64_t));
    int32_t *f12 = (int32_t *)calloc(1500, sizeof(int32_t));
    st = dd_enumerate_cone(A12, 22, 12, 1500, 10.0, &out_n, z12, r12, f12, &out_peak);
    assert(st == -1);
    free(z12); free(r12); free(f12);
    return 0;
}
"""
    )
    comp = subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O1",
            "-g",
            "-fopenmp",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            str(harness),
            str(ROOT / "scripts" / "oqp1_2244_dd.c"),
            "-lgmp",
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr + comp.stdout
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr + run.stdout


def test_phase1_python_int64_overflow_fallback():
    """Verify exact Python arbitrary-precision fallback when products exceed int64."""
    import importlib.util
    import numpy as np

    spec = importlib.util.spec_from_file_location("oqp1_2244_prove_complete", ROOT / "scripts" / "oqp1_2244_prove_complete.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    big = (1 << 61) + 7
    A = np.array([[big, big, big]], dtype=np.int64)
    x = (big, big, -big)
    assert mod._exact_matvec_int(A, x) == [big * big]
    b = np.array([big], dtype=np.int64)
    assert mod._exact_slacks_int(A, b, x, big) == [big * big - big * big]
    V = np.array([[big, big, -big]], dtype=np.int64)
    assert bool(mod._exact_pos_zero_matrix(A, np.array([big * big], dtype=object), V)[0, 0]) is True
    A_sub, b_sub = mod.substitute_hyperplane_exact(
        np.array([[big + 1, big + 2, big + 3]], dtype=np.int64),
        np.array([1], dtype=np.int64),
        (big, 2, 1),
        1,
        0,
    )
    assert A_sub.dtype == object and b_sub.dtype == object
    assert int(A_sub[0, 0]) == big * (big + 2) - 2 * (big + 1)
    assert int(b_sub[0]) == -1


def test_deterministic_note_matches_committed():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "oqp1_2244_write_note.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_no_host_paths_in_deliverables():
    forbidden_substrings = [
        "/" + "ho" + "me/",
        "/" + "Us" + "ers/",
        "/" + "tm" + "p/",
        "Co-Authored-" + "By:",
    ]
    paths = [
        ROOT / "src" / "qc_lab" / "bell_polytope_2244.py",
        ROOT / "scripts" / "oqp1_2244_dd.c",
        ROOT / "scripts" / "oqp1_2244_sym.c",
        ROOT / "scripts" / "oqp1_2244_prove_complete.py",
        ROOT / "scripts" / "oqp1_2244_write_note.py",
        ROOT / "docs" / "oqp1_2244_complete_facets_note.pdf",
        ROOT / "tests" / "test_oqp1_2244.py",
        *sorted(DATA.glob("*.json")),
    ]
    for p in paths:
        text = p.read_text(encoding="latin-1" if str(p).endswith(".pdf") else "utf-8")
        for bad in forbidden_substrings:
            assert bad not in text, f"Forbidden token {bad!r} leaked in {p.name}"
