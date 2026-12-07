"""Independent exact verification, tamper, and hygiene tests for Phase 2 Bell polytope sweep."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from qc_lab.bell_polytope_general import (
    GeneralSymmetryCanonicalizer,
    build_positivity_ineqs,
    build_scenario,
    effective_outcome_signature,
    group_order,
    verify_facet_exact,
    verify_ns_vertex_exact,
    verify_rational_projective_violation,
    verify_two_qubit_violation_qs2_general,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "oqp1_bell_phase2"

PINNED_SCENARIO_COUNTS: dict[tuple[int, int, int, int], tuple[int, int, int]] = {
    (2, 3, 3, 2): (5, 1260, 1512),
    (3, 3, 3, 2): (25, 252558, 324216),
    (2, 3, 3, 3): (38, 793854, 844587),
    (2, 3, 4, 2): (10, 24840, 8192),
    (2, 4, 4, 2): (275, 77044336, 1383808),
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


def _verify_complete_certificate(
    fname: str | Path,
    expected_classes: int | None = None,
    expected_facets: int | None = None,
    expected_ns_verts: int | None = None,
) -> dict:
    path = fname if isinstance(fname, Path) else (DATA / fname)
    assert path.exists(), f"Missing certificate {path}"
    rec = json.loads(path.read_text(encoding="latin-1" if str(path).endswith(".pdf") else "utf-8"))
    _assert_no_floats(rec)

    X, Y, A, B = rec["scenario"]
    sc_key = (int(X), int(Y), int(A), int(B))
    if sc_key in PINNED_SCENARIO_COUNTS:
        pin_c, pin_f, pin_ns = PINNED_SCENARIO_COUNTS[sc_key]
        expected_classes = pin_c if expected_classes is None else expected_classes
        expected_facets = pin_f if expected_facets is None else expected_facets
        expected_ns_verts = pin_ns if expected_ns_verts is None else expected_ns_verts
    assert expected_classes is not None, f"Unpinned scenario {sc_key}: pass explicit expected_classes"
    assert expected_facets is not None, f"Unpinned scenario {sc_key}: pass explicit expected_facets"
    assert expected_ns_verts is not None, f"Unpinned scenario {sc_key}: pass explicit expected_ns_verts"

    assert rec["complete"] is True
    assert rec["group_order"] == group_order(X, Y, A, B)
    assert rec["n_classes"] == expected_classes
    assert len(rec["classes"]) == expected_classes
    assert rec["total_facets"] == expected_facets
    assert rec["ns_total_vertices"] == expected_ns_verts

    V, _, D = build_scenario(X, Y, A, B)
    assert rec["dimension_D"] == D
    assert rec["n_vertices"] == len(V)

    A_pos, b_pos, _ = build_positivity_ineqs(X, Y, A, B)

    # 1. Exact NS extreme-vertex verification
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

    # 2. Exact facet verification, G-inequivalence, stabilizer/orbit arithmetic, and OQP #26.B
    canon = GeneralSymmetryCanonicalizer(X, Y, A, B)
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

        sig = effective_outcome_signature(X, Y, A, B, inc)
        assert [list(sig[0]), list(sig[1])] == cls["effective_outcomes"]

        if cls["family"] == "positivity":
            n_pos += 1
            assert cls["quantum_violation"] is None
        else:
            nonpos_keys.add(key)
            qv = cls["quantum_violation"]
            assert qv is not None and qv["violated"] is True
            kind = qv["kind"]
            if kind == "two_qubit_qs2":
                qchk = verify_two_qubit_violation_qs2_general(
                    X, Y, A, B, c, b, qv["alice_spec"], qv["bob_spec"]
                )
                assert qchk["violated"] is True
                assert qchk["violation_a"] == qv["violation_a"]
                assert qchk["violation_b_sqrt2"] == qv["violation_b_sqrt2"]
            elif kind == "rational_projective_q":
                qchk = verify_rational_projective_violation(
                    X,
                    Y,
                    A,
                    B,
                    c,
                    b,
                    qv["dim"],
                    qv["psi_int"],
                    qv["alice_cayley"],
                    qv["bob_cayley"],
                    qv["alice_groups"],
                    qv["bob_groups"],
                )
                assert qchk["violated"] is True
                assert qchk["violation"] == qv["violation"]
            else:
                raise AssertionError(f"Unknown quantum violation kind: {kind}")

    assert n_pos == 1
    assert len(rec["classes"]) == rec["n_classes"] == expected_classes
    assert sum_orbits == rec["total_facets"] == expected_facets
    assert rec["oqp26b_all_violated"] is True

    # 3. Exact nonlocal NS separation witnesses bound to exact full NS coordinates AND listed facet orbit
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

    return rec


def test_all_committed_jsons_have_zero_floats():
    jsons = sorted(DATA.glob("*.json"))
    assert len(jsons) >= 4
    for p in jsons:
        _assert_no_floats(json.loads(p.read_text(encoding="latin-1" if str(p).endswith(".pdf") else "utf-8")), path=p.name)


def test_baseline_2332_exact():
    _verify_complete_certificate(
        "baseline_2332.json", expected_classes=5, expected_facets=1260, expected_ns_verts=1512
    )


def test_baseline_3332_exact():
    _verify_complete_certificate(
        "baseline_3332.json", expected_classes=25, expected_facets=252558, expected_ns_verts=324216
    )


def test_baseline_2333_exact():
    _verify_complete_certificate(
        "baseline_2333.json", expected_classes=38, expected_facets=793854, expected_ns_verts=844587
    )


def test_complete_2342_exact():
    rec = _verify_complete_certificate(
        "complete_2342.json", expected_classes=10, expected_facets=24840, expected_ns_verts=8192
    )
    # Every facet of L(2,3,4,2) is a lifting from L(2,3,3,2) (no genuine 4-outcome facet exists)
    for cls in rec["classes"]:
        assert max(cls["effective_outcomes"][0]) <= 3
        assert max(cls["effective_outcomes"][1]) <= 2


def test_complete_2442_exact():
    rec = _verify_complete_certificate(
        "complete_2442.json", expected_classes=275, expected_facets=77044336, expected_ns_verts=1383808
    )
    assert rec["n_classes"] == 275
    assert rec["total_facets"] == 77044336


def test_all_other_complete_targets_exact():
    for p in sorted(DATA.glob("complete_*.json")):
        if p.name in {"complete_2342.json", "complete_2442.json"}:
            continue
        _verify_complete_certificate(p.name)


def test_dropped_class_2442_rejected(tmp_path: Path):
    """Removing class 275 and updating n_classes/total_facets to match MUST fail verification."""
    rec = json.loads((DATA / "complete_2442.json").read_text())
    dropped = [cls for cls in rec["classes"] if cls["id"] == 275]
    assert len(dropped) == 1
    rec["classes"] = [cls for cls in rec["classes"] if cls["id"] != 275]
    rec["n_classes"] -= 1
    rec["total_facets"] -= dropped[0]["orbit"]
    assert rec["n_classes"] == 274
    tampered = tmp_path / "tampered_2442_dropped_275.json"
    tampered.write_text(json.dumps(rec))
    with pytest.raises(AssertionError):
        _verify_complete_certificate(tampered)


def test_ns_witness_binding_tamper_rejected(tmp_path: Path):
    """Tampering NS witness coordinates (same denom) or detaching its facet orbit MUST fail."""
    # 1. Tamper ns_p_num to a duplicate of another same-denom NS orbit or perturbed coordinates
    rec = json.loads((DATA / "complete_2342.json").read_text())
    # In complete_2342, orbits 2 and 3 both have denom == 2; duplicate witness 0 over witness 1
    w_den2 = [i for i, w in enumerate(rec["ns_violation_witnesses"]) if w["ns_denom"] == 2]
    assert len(w_den2) == 2
    rec["ns_violation_witnesses"][w_den2[1]] = dict(rec["ns_violation_witnesses"][w_den2[0]])
    tampered_ns = tmp_path / "tampered_2342_ns_coords.json"
    tampered_ns.write_text(json.dumps(rec))
    with pytest.raises(AssertionError):
        _verify_complete_certificate(tampered_ns)

    # 2. Tamper witness facet to positivity facet (not in proper non-positivity facet orbits)
    rec2 = json.loads((DATA / "complete_2342.json").read_text())
    pos_cls = next(cls for cls in rec2["classes"] if cls["family"] == "positivity")
    rec2["ns_violation_witnesses"][0]["facet_c"] = list(pos_cls["c"])
    rec2["ns_violation_witnesses"][0]["facet_b"] = int(pos_cls["b"])
    tampered_facet = tmp_path / "tampered_2342_witness_facet.json"
    tampered_facet.write_text(json.dumps(rec2))
    with pytest.raises(AssertionError):
        _verify_complete_certificate(tampered_facet)


def test_dd_kernel_ubsan_dim2_and_int128_overflow(tmp_path: Path):
    """Compile scripts/oqp1_bell_phase2_dd.c under UBSan and verify dim-2 and near-INT64_MAX paths."""
    harness = tmp_path / "test_dd_phase2_ubsan.c"
    exe = tmp_path / "test_dd_phase2_ubsan"
    harness.write_text(
        r"""
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int dd_enumerate_cone(
    const int64_t *A_in, int m, int d, int n_words, int max_rays, double time_limit,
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
    uint64_t out_z[16 * 1];
    int64_t out_r64[16 * 2];
    int32_t out_fits[16];
    int st = dd_enumerate_cone(A2, 3, 2, 1, 16, 10.0, &out_n, out_z, out_r64, out_fits, &out_peak);
    assert(st == 0);
    assert(out_n == 2);
    assert(out_fits[0] == 1 && out_fits[1] == 1);
    assert(has_ray2(out_r64, out_n, 1, 0));
    assert(has_ray2(out_r64, out_n, 1, 1));

    /* 1b. Dim-2 cone with 4 rows {x >= 0, y >= 0, x - y >= 0, 2x - 3y >= 0} */
    const int64_t A2b[8] = {1, 0, 0, 1, 1, -1, 2, -3};
    st = dd_enumerate_cone(A2b, 4, 2, 1, 16, 10.0, &out_n, out_z, out_r64, out_fits, &out_peak);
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
    st = dd_enumerate_cone(A3, 4, 3, 1, 16, 10.0, &out_n, out_z, out_r64_3, out_fits, &out_peak);
    assert(st == 0);
    assert(out_n == 4);

    /* 4. Deterministic atomic abort: ray-cap (-1) and immediate timeout (-3) */
    const int64_t Acube[18] = {1, 0, 1, -1, 0, 1, 0, 1, 1, 0, -1, 1, 1, 1, 1, -1, -1, 1};
    st = dd_enumerate_cone(Acube, 6, 3, 1, 4, 10.0, &out_n, out_z, out_r64_3, out_fits, &out_peak);
    assert(st == -1);
    st = dd_enumerate_cone(Acube, 6, 3, 1, 16, 1e-9, &out_n, out_z, out_r64_3, out_fits, &out_peak);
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
    uint64_t *z12 = (uint64_t *)calloc(1500, sizeof(uint64_t));
    int64_t *r12 = (int64_t *)calloc(1500 * 12, sizeof(int64_t));
    int32_t *f12 = (int32_t *)calloc(1500, sizeof(int32_t));
    st = dd_enumerate_cone(A12, 22, 12, 1, 1500, 10.0, &out_n, z12, r12, f12, &out_peak);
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
            str(ROOT / "scripts" / "oqp1_bell_phase2_dd.c"),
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


def test_sym_batch_shoot_ubsan_int128_overflow_fallback(tmp_path: Path):
    """Verify batch_shoot_ns_face_rays falls back cleanly before __int128 overflow under UBSan."""
    harness = tmp_path / "test_sym_ubsan.c"
    exe = tmp_path / "test_sym_ubsan"
    harness.write_text(
        r"""
#include <assert.h>
#include <limits.h>
#include <stdint.h>

extern void batch_shoot_ns_face_rays(
    const int64_t *rays, int K, int dim, const int64_t *A_pos, const int64_t *slacks,
    const uint8_t *nonzero_pos, const uint8_t *z_mask, int M, int n_words_pos,
    const uint16_t *H_pos, int n_perms, uint64_t *out_keys, int32_t *out_stabs,
    int64_t *out_best_s, int64_t *out_best_u, int32_t *out_fallback
);

int main(void) {
    const int64_t Mv = INT64_MAX - 1;
    const int64_t rays[3] = {Mv, Mv, Mv};
    const int64_t A_pos[3] = {Mv, Mv, Mv};
    const int64_t slacks[1] = {1};
    const uint8_t nonzero_pos[1] = {1};
    const uint8_t z_mask[1] = {0};
    const uint16_t H_pos[1] = {0};
    uint64_t out_keys[1] = {0};
    int32_t out_stabs[1] = {0};
    int64_t out_bs[1] = {0}, out_bu[1] = {0};
    int32_t out_fb[1] = {0};
    batch_shoot_ns_face_rays(
        rays, 1, 3, A_pos, slacks, nonzero_pos, z_mask, 1, 1, H_pos, 1,
        out_keys, out_stabs, out_bs, out_bu, out_fb
    );
    assert(out_fb[0] == 1);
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
            str(ROOT / "scripts" / "oqp1_bell_phase2_sym.c"),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr + comp.stdout
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr + run.stdout


def test_phase2_python_int64_overflow_fallback():
    """Verify Phase 2 Python arbitrary-precision fallback when products exceed int64."""
    import importlib.util
    import numpy as np

    spec = importlib.util.spec_from_file_location("oqp1_bell_phase2_prove", ROOT / "scripts" / "oqp1_bell_phase2_prove.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    big = (1 << 61) + 11
    A = np.array([[big, big, big]], dtype=np.int64)
    x = (big, big, -big)
    assert mod._exact_matvec_int(A, x) == [big * big]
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


def test_tamper_rejection_oracles():
    rec = json.loads((DATA / "complete_2342.json").read_text())
    X, Y, A, B = rec["scenario"]
    V, _, _ = build_scenario(X, Y, A, B)
    A_pos, b_pos, _ = build_positivity_ineqs(X, Y, A, B)

    # Pick a non-positivity facet class
    nonpos = next(cls for cls in rec["classes"] if cls["family"] != "positivity")
    c = list(nonpos["c"])
    b = int(nonpos["b"])
    assert verify_facet_exact(V, c, b)["is_facet"] is True

    # 1. Tamper: scale by 2 -> fails primitivity
    scaled = verify_facet_exact(V, [2 * x for x in c], 2 * b)
    assert scaled["primitive"] is False
    assert scaled["is_facet"] is False

    # 2. Tamper: tighten bound b -> b - 1 -> invalid on deterministic vertices
    tight = verify_facet_exact(V, c, b - 1)
    assert tight["valid"] is False
    assert tight["is_facet"] is False

    # 3. Tamper: loosen bound b -> b + 1 -> no saturating vertices
    loose = verify_facet_exact(V, c, b + 1)
    assert loose["valid"] is False
    assert loose["is_facet"] is False

    # 4. Tamper: perturb a coefficient -> fails facet test
    c_bad = list(c)
    c_bad[0] += 1
    assert verify_facet_exact(V, c_bad, b)["is_facet"] is False

    # 5. Tamper: perturb an NS extreme vertex -> no longer an extreme vertex
    ns0 = rec["ns_orbits"][1]
    p_bad = list(ns0["p_num"])
    p_bad[0] += 1
    assert verify_ns_vertex_exact(A_pos, b_pos, p_bad, ns0["denom"])["is_extreme_vertex"] is False

    # 6. Tamper: replace quantum strategy with deterministic outcomes -> cannot violate valid Bell facet
    qv = nonpos["quantum_violation"]
    assert qv["kind"] == "two_qubit_qs2"
    det_a = [{"basis": "det", "outcome": 0} for _ in range(X)]
    det_b = [{"basis": "det", "outcome": 0} for _ in range(Y)]
    q_det = verify_two_qubit_violation_qs2_general(X, Y, A, B, c, b, det_a, det_b)
    assert q_det["violated"] is False

    # 7. Tamper: rational Cayley verifier rejects deterministic strategy & non-int state
    q_rat_det = verify_rational_projective_violation(
        X,
        Y,
        A,
        B,
        c,
        b,
        dim=2,
        psi_int=[1, 0, 0, 1],
        alice_cayley=[["0"] for _ in range(X)],
        bob_cayley=[["0"] for _ in range(Y)],
        alice_groups=[[0, 0] for _ in range(X)],
        bob_groups=[[0, 0] for _ in range(Y)],
    )
    assert q_rat_det["violated"] is False
    with pytest.raises(TypeError):
        verify_rational_projective_violation(
            X,
            Y,
            A,
            B,
            c,
            b,
            dim=2,
            psi_int=[1.0, 0, 0, 1],  # type: ignore[list-item]
            alice_cayley=[["0"] for _ in range(X)],
            bob_cayley=[["0"] for _ in range(Y)],
            alice_groups=[[0, 1] for _ in range(X)],
            bob_groups=[[0, 1] for _ in range(Y)],
        )


def test_deterministic_note_matches_committed():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "oqp1_bell_phase2_write_note.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_deliverables_hygiene_no_host_paths_or_attribution():
    forbidden_substrings = [
        "/" + "ho" + "me/",
        "/" + "Us" + "ers/",
        "/" + "tm" + "p/",
        "Co-Authored-" + "By:",
    ]
    paths = [
        ROOT / "src" / "qc_lab" / "bell_polytope_general.py",
        ROOT / "scripts" / "oqp1_bell_phase2_dd.c",
        ROOT / "scripts" / "oqp1_bell_phase2_sym.c",
        ROOT / "scripts" / "oqp1_bell_phase2_prove.py",
        ROOT / "scripts" / "oqp1_bell_phase2_write_note.py",
        ROOT / "docs" / "oqp1_bell_phase2_note.pdf",
        ROOT / "tests" / "test_oqp1_bell_phase2.py",
        *sorted(DATA.glob("*.json")),
    ]
    for p in paths:
        assert p.exists(), f"Missing deliverable {p}"
        text = p.read_text(encoding="latin-1" if str(p).endswith(".pdf") else "utf-8")
        for bad in forbidden_substrings:
            assert bad not in text, f"Forbidden token {bad!r} found in {p.name}"
