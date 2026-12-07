"""Exact verification, engine-soundness, tamper and hygiene tests for the (3,3,4,2) Bell polytope record.

The certificate checks use only the pure-Python exact oracles of `qc_lab.bell_polytope_general`
(integers, Fractions and Q(sqrt(2))) plus an independent pure-Python canonical form for
no-signalling vertices written in this file.  The engine tests compile the C kernels and compare
the Balinski stop rule and the cone fallback of `scripts/oqp1_3342_prove.py` with plain double
description.
"""
from __future__ import annotations

import codecs
import importlib.util
import itertools
import json
import math
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from qc_lab.bell_polytope_general import (
    GeneralSymmetryCanonicalizer,
    build_positivity_ineqs,
    build_scenario,
    effective_outcome_signature,
    exact_rank_q,
    exact_rotate_from_ridge_ineq,
    group_order,
    verify_facet_exact,
    verify_ns_vertex_exact,
    verify_rational_projective_violation,
    verify_two_qubit_violation_qs2_general,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "oqp1_3342"
SCRIPT = ROOT / "scripts" / "oqp1_3342_prove.py"
# The record of (3,3,4,2) is `complete_3342.json` once every class is expanded and `partial_3342.json`
# before that; the note is named accordingly.
IS_COMPLETE = (DATA / "complete_3342.json").exists()
TARGET = DATA / ("complete_3342.json" if IS_COMPLETE else "partial_3342.json")
NOTE = ROOT / "docs" / ("oqp1_3342_complete_facets_note.pdf" if IS_COMPLETE else "oqp1_3342_facets_note.pdf")

# (classes, facets, no-signalling vertices, no-signalling vertex orbits)
PINNED: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {
    (2, 2, 3, 3): (4, 1116, 1161, 3),
    (2, 3, 4, 2): (10, 24840, 8192, 4),
    (3, 3, 3, 2): (25, 252558, 324216, 17),
    (3, 3, 4, 2): (159, 23973264, 10548224, 19),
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


def _load_prover():
    spec = importlib.util.spec_from_file_location("oqp1_3342_prove", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def prover():
    return _load_prover()


@pytest.fixture(scope="module")
def engine(prover, tmp_path_factory):
    build = tmp_path_factory.mktemp("oqp1_3342_build")
    dd_lib, sym_lib = prover.compile_c_libs(build)
    return prover.ExactEngineGeneral(dd_lib, sym_lib)


# ---------------------------------------------------------------------------------------------
# Independent pure-Python canonical form and stabiliser order of a no-signalling vertex
# ---------------------------------------------------------------------------------------------


def _probability_table(X: int, Y: int, A: int, B: int, p_num, p_den: int) -> list[list[int]]:
    """Numerators of p(a,b|x,y) as an (X*A) x (Y*B) integer table (rows (x,a), columns (y,b))."""
    A_pos, b_pos, coords = build_positivity_ineqs(X, Y, A, B)
    table = [[0] * (Y * B) for _ in range(X * A)]
    for row, rhs, (x, y, a, b) in zip(A_pos, b_pos, coords, strict=True):
        val = rhs * p_den - sum(r * p for r, p in zip(row, p_num, strict=True))
        assert val >= 0
        table[x * A + a][y * B + b] = val
    return table


def _column_group(Y: int, B: int) -> list[list[int]]:
    """All column permutations of the Bob relabelling group S_B wr S_Y (new column -> old column)."""
    out = []
    for sig in itertools.permutations(range(Y)):
        for taus in itertools.product(list(itertools.permutations(range(B))), repeat=Y):
            out.append([sig[y] * B + taus[y][b] for y in range(Y) for b in range(B)])
    return out


def _ns_canonical_form_and_stabiliser(X: int, Y: int, A: int, B: int, table: list[list[int]]):
    """Canonical form and stabiliser order under (S_A wr S_X) x (S_B wr S_Y), by brute force over the
    column group and the X! setting permutations; outcome permutations of a setting sort its rows."""
    assert not (X == Y and A == B), "The party exchange is not handled by this test helper"

    def blocks_of(cols: list[int]):
        return [tuple(sorted(tuple(table[x * A + a][c] for c in cols) for a in range(A))) for x in range(X)]

    identity_blocks = blocks_of(list(range(Y * B)))
    row_factor = 1
    for blk in identity_blocks:
        for mult in Counter(blk).values():
            row_factor *= math.factorial(mult)
    best = None
    stab = 0
    for cols in _column_group(Y, B):
        blks = blocks_of(cols)
        for sig in itertools.permutations(range(X)):
            cand = tuple(blks[sig[x]] for x in range(X))
            if best is None or cand < best:
                best = cand
            if cand == tuple(identity_blocks):
                stab += row_factor
    return best, stab


# ---------------------------------------------------------------------------------------------
# Certificate verifier
# ---------------------------------------------------------------------------------------------

_TEST_PRIME = 2147483629  # a prime below 2^31, different from the one used by the prover


def _rank_mod_prime(rows: np.ndarray, prime: int = _TEST_PRIME) -> int:
    """Rank over GF(prime) (independent of the prover); a lower bound of the rank over Q."""
    mat = np.mod(np.asarray(rows, dtype=np.int64), prime)
    m, n = mat.shape
    rank = 0
    for col in range(n):
        if rank == m:
            break
        nz = np.flatnonzero(mat[rank:, col])
        if nz.size == 0:
            continue
        piv = rank + int(nz[0])
        mat[[rank, piv]] = mat[[piv, rank]]
        mat[rank] = (mat[rank] * pow(int(mat[rank, col]), prime - 2, prime)) % prime
        rest = [i for i in range(m) if i != rank and mat[i, col]]
        if rest:
            mat[rest] = (mat[rest] - mat[rest, col][:, None] * mat[rank][None, :]) % prime
        rank += 1
    return rank


def _facet_check(V_np: np.ndarray, V_list, c, b: int, use_library: bool) -> dict:
    """Exact facet test.  With use_library the pure-Fraction oracle of the library is used; otherwise
    validity and primitivity are checked with integers and the affine rank D - 1 is proved by a rank
    modulo a prime (a lower bound of the rational rank, and D - 1 is also its upper bound here)."""
    if use_library:
        return verify_facet_exact(V_list, c, b)
    D = V_np.shape[1]
    assert all(isinstance(x, int) and not isinstance(x, bool) for x in c) and isinstance(b, int)
    vals = V_np @ np.array(c, dtype=np.int64)
    sat = np.flatnonzero(vals == b)
    valid = int(vals.max()) == b and int(vals.min()) < b
    primitive = math.gcd(abs(b), *[abs(x) for x in c]) == 1
    rank = _rank_mod_prime(V_np[sat[1:]] - V_np[sat[0]]) if (valid and len(sat) >= D) else -1
    return {
        "is_facet": bool(valid and primitive and rank == D - 1),
        "n_sat": int(len(sat)),
        "affine_rank": int(rank),
        "sat_indices": [int(i) for i in sat],
    }


def _verify_ns_block(rec: dict, expect_orbits: int, expect_vertices: int) -> None:
    X, Y, A, B = rec["scenario"]
    g_ord = group_order(X, Y, A, B)
    assert rec["group_order"] == g_ord
    A_pos, b_pos, _ = build_positivity_ineqs(X, Y, A, B)
    D = len(A_pos[0])
    orbits = rec["ns_orbits"]
    assert len(orbits) == expect_orbits
    assert sum(o["orbit"] for o in orbits) == expect_vertices == rec["ns_total_vertices"]
    forms = set()
    for o in orbits:
        chk = verify_ns_vertex_exact(A_pos, b_pos, o["p_num"], o["denom"])
        assert chk["is_extreme_vertex"]
        assert chk["n_active_pos"] == o["active_pos"]
        assert math.gcd(o["denom"], *[abs(x) for x in o["p_num"]]) == 1
        assert g_ord % o["stab"] == 0 and g_ord // o["stab"] == o["orbit"]
        if not (X == Y and A == B):
            form, stab = _ns_canonical_form_and_stabiliser(
                X, Y, A, B, _probability_table(X, Y, A, B, o["p_num"], o["denom"])
            )
            assert stab == o["stab"], f"Independent stabiliser order {stab} != {o['stab']}"
            assert form not in forms, "Two listed no-signalling orbits are equivalent"
            forms.add(form)
    # Edge double counting between orbits: |O_i| * n_ij == |O_j| * n_ji, and the edge totals.
    n = len(orbits)
    for i, o in enumerate(orbits):
        row = o["edges_to_orbit"]
        assert len(row) == n and all(isinstance(x, int) and x >= 0 for x in row)
        assert sum(row) == o["edges_certified"] >= D
        for j in range(n):
            assert o["orbit"] * row[j] == orbits[j]["orbit"] * orbits[j]["edges_to_orbit"][i]
        tc = o["tangent_cone"]
        if tc["method"] == "polarity_adm":
            # Balinski stop: section of dimension D - 1, at least one treated orbit, and at most
            # D - 2 rays in the untreated orbits.
            assert tc["section_dimension"] == D - 1
            assert tc["treated_orbits"] >= 1
            assert tc["ray_orbits"] == tc["treated_orbits"] + tc["untreated_orbits"]
            if tc["balinski_stop"]:
                assert 0 <= tc["untreated_rays"] <= tc["section_dimension"] - 1
            else:
                assert tc["untreated_orbits"] == 0 == tc["untreated_rays"]
        else:
            assert tc["method"] == "double_description"
            assert tc["ray_orbits"] == o["edges_certified"]
    assert sum(o["orbit"] * o["edges_certified"] for o in orbits) % 2 == 0


def _verify_complete_certificate(path: Path, allow_partial: bool = False) -> dict:
    """Exact check of a record.  With allow_partial some listed classes may be marked as not expanded;
    everything else (facets, orbits, quantum violations, no-signalling vertices) is checked in full."""
    assert path.exists(), f"Missing certificate {path.name}"
    rec = json.loads(path.read_text(encoding="latin-1" if str(path).endswith(".pdf") else "utf-8"))
    _assert_no_floats(rec)
    X, Y, A, B = rec["scenario"]
    exp_classes, exp_facets, exp_ns, exp_ns_orbits = PINNED[(X, Y, A, B)]

    not_expanded = set(rec["classes_not_expanded"])
    assert rec["complete"] is (not not_expanded)
    assert allow_partial or rec["complete"] is True
    assert rec["n_classes"] == exp_classes == len(rec["classes"])
    assert rec["total_facets"] == exp_facets
    V, _, D = build_scenario(X, Y, A, B)
    V_np = np.array(V, dtype=np.int64)
    assert rec["dimension_D"] == D and rec["n_vertices"] == len(V)
    _verify_ns_block(rec, exp_ns_orbits, exp_ns)
    # The library oracle (Fractions) is used throughout for the small scenarios and on a sample of
    # the classes of the large one; the remaining classes use the modular-rank proof above.
    small = len(V) <= 256

    canon = GeneralSymmetryCanonicalizer(X, Y, A, B)
    seen_keys = set()
    nonpos_keys = set()
    sum_orbits = 0
    n_pos = 0
    for cls in rec["classes"]:
        c, b = cls["c"], cls["b"]
        fchk = _facet_check(V_np, V, c, b, use_library=small or cls["id"] % 16 == 1)
        assert fchk["is_facet"], f"Class {cls['id']} of {path.name} failed the exact facet test"
        assert fchk["n_sat"] == cls["n_sat"] and fchk["affine_rank"] == D - 1 == cls["affine_rank"]
        inc = [0] * len(V)
        for idx in fchk["sat_indices"]:
            inc[idx] = 1
        key, stab, orb = canon.canonicalize(inc)
        assert key not in seen_keys, f"Duplicate orbit in {path.name} at class {cls['id']}"
        seen_keys.add(key)
        assert stab == cls["stab"] and orb == cls["orbit"]
        sum_orbits += orb
        sig = effective_outcome_signature(X, Y, A, B, inc)
        assert [list(sig[0]), list(sig[1])] == cls["effective_outcomes"]
        if cls["family"] == "positivity":
            n_pos += 1
            assert cls["quantum_violation"] is None
            continue
        nonpos_keys.add(key)
        qv = cls["quantum_violation"]
        assert qv is not None and qv["violated"] is True
        if qv["kind"] == "two_qubit_qs2":
            qchk = verify_two_qubit_violation_qs2_general(X, Y, A, B, c, b, qv["alice_spec"], qv["bob_spec"])
            assert qchk["violated"] is True
            assert qchk["violation_a"] == qv["violation_a"]
            assert qchk["violation_b_sqrt2"] == qv["violation_b_sqrt2"]
        else:
            assert qv["kind"] == "rational_projective_q"
            qchk = verify_rational_projective_violation(
                X, Y, A, B, c, b, qv["dim"], qv["psi_int"], qv["alice_cayley"], qv["bob_cayley"],
                qv["alice_groups"], qv["bob_groups"],
            )
            assert qchk["violated"] is True and qchk["violation"] == qv["violation"]
    assert n_pos == 1
    assert sum_orbits == rec["total_facets"] == exp_facets
    assert rec["oqp26b_all_violated"] is True

    # Ridge double counting: a ridge between classes i and j is seen from both sides, so
    # |O_i| n_ij == |O_j| n_ji for all expanded classes (n_ij = ridges of the representative of i
    # that lead to class j); towards the unexpanded positivity class only divisibility is known.
    by_id = {cls["id"]: cls for cls in rec["classes"]}
    assert not_expanded <= set(by_id)
    for cls in rec["classes"]:
        counts = cls["ridges_to_class"]
        if cls["family"] == "positivity":
            assert counts is None and cls["proof_info"]["method"] == "depth0_ns_bypass"
            continue
        if cls["id"] in not_expanded:
            assert counts is None and cls["expanded"] is False and cls["proof_info"] == {"method": "not_expanded"}
            # the ridges shared with expanded classes follow from the other side by double counting
            implied = {}
            for other in rec["classes"]:
                n_ji = (other["ridges_to_class"] or {}).get(str(cls["id"]))
                if n_ji is not None:
                    assert (other["orbit"] * n_ji) % cls["orbit"] == 0
                    implied[str(other["id"])] = other["orbit"] * n_ji // cls["orbit"]
            assert implied == cls["ridges_shared_with_expanded_classes"]
            continue
        assert cls["expanded"] is True
        assert counts is not None, f"Class {cls['id']} carries no ridge counts"
        assert all(isinstance(v, int) and v > 0 for v in counts.values())
        assert sum(counts.values()) == cls["proof_info"]["n_ridges"] >= D - 1
        assert len(counts) == cls["proof_info"]["n_adj_classes"]
        for jd, n_ij in counts.items():
            other = by_id[int(jd)]
            if other["family"] == "positivity" or other["id"] in not_expanded:
                assert (cls["orbit"] * n_ij) % other["orbit"] == 0
            else:
                assert cls["orbit"] * n_ij == other["orbit"] * other["ridges_to_class"].get(str(cls["id"]), 0), (
                    f"Ridge double counting fails between classes {cls['id']} and {jd} of {path.name}"
                )

    # Every nonlocal no-signalling orbit has a witness: a listed proper facet that it violates.
    nonlocal_reps = {(o["denom"], tuple(o["p_num"])) for o in rec["ns_orbits"] if o["denom"] > 1}
    wit_reps = [(w["ns_denom"], tuple(w["ns_p_num"])) for w in rec["ns_violation_witnesses"]]
    assert len(set(wit_reps)) == len(wit_reps) and set(wit_reps) == nonlocal_reps
    for w in rec["ns_violation_witnesses"]:
        fchk = _facet_check(V_np, V, w["facet_c"], w["facet_b"], use_library=small)
        assert fchk["is_facet"]
        w_inc = [0] * len(V)
        for idx in fchk["sat_indices"]:
            w_inc[idx] = 1
        assert canon.canonicalize(w_inc)[0] in nonpos_keys
        lhs = sum(ci * pi for ci, pi in zip(w["facet_c"], w["ns_p_num"], strict=True))
        assert lhs - w["facet_b"] * w["ns_denom"] == w["violation_num"] > 0
        assert w["violation_den"] == w["ns_denom"]
    return rec


# ---------------------------------------------------------------------------------------------
# Certificates
# ---------------------------------------------------------------------------------------------


def test_all_committed_jsons_have_zero_floats():
    jsons = sorted(DATA.glob("*.json"))
    assert len(jsons) >= 4
    for p in jsons:
        _assert_no_floats(json.loads(p.read_text(encoding="latin-1" if str(p).endswith(".pdf") else "utf-8")), path=p.name)


@pytest.mark.parametrize("name", ["baseline_2233.json", "baseline_2342.json", "baseline_3332.json"])
def test_baseline_gate_certificates_exact(name: str):
    _verify_complete_certificate(DATA / name)


def test_baselines_match_the_earlier_records_class_by_class():
    """The upgraded engine reproduces the committed earlier certificates orbit for orbit."""
    pairs = [
        ("baseline_2342.json", ROOT / "data" / "oqp1_bell_phase2" / "complete_2342.json"),
        ("baseline_3332.json", ROOT / "data" / "oqp1_bell_phase2" / "baseline_3332.json"),
    ]
    for name, old_path in pairs:
        new = json.loads((DATA / name).read_text())
        old = json.loads(old_path.read_text())
        X, Y, A, B = new["scenario"]
        assert old["scenario"] == new["scenario"]
        V, _, _ = build_scenario(X, Y, A, B)
        canon = GeneralSymmetryCanonicalizer(X, Y, A, B)

        def keys(rec):
            out = set()
            for cls in rec["classes"]:
                sat = set(verify_facet_exact(V, cls["c"], cls["b"])["sat_indices"])
                out.add(canon.canonicalize([1 if i in sat else 0 for i in range(len(V))])[0])
            return out

        assert keys(new) == keys(old)
        assert new["total_facets"] == old["total_facets"] and new["ns_total_vertices"] == old["ns_total_vertices"]
    # (2,2,3,3): the earlier record was made by a different module; compare the orbit statistics.
    new = json.loads((DATA / "baseline_2233.json").read_text())
    old = json.loads((ROOT / "data" / "oqp1_2244" / "baseline_2233.json").read_text())
    stats_new = sorted((c["n_sat"], c["stab"], c["orbit"]) for c in new["classes"])
    stats_old = sorted((c["n_sat"], c["stab"], c["orbit"]) for c in old["classes"])
    assert stats_new == stats_old
    assert new["total_facets"] == old["total_facets"] == 1116


def test_cross_check_records_cover_all_upgrades():
    """Forced-bypass runs in which every tangent cone was recomputed by polarity, every sliced
    vertex list was compared with the edge walk, every reused facet list with a fresh one, and every
    facet list read off a container with the list computed for that face."""
    expect = {
        "crosscheck_2233.json": {"cone": 1000, "slice": 50, "reuse": 50, "depth": 4, "container": 50, "walk": 20, "shared": 20},
        "crosscheck_2342.json": {"cone": 2000, "slice": 9, "reuse": 0, "depth": 2, "container": 50, "walk": 0, "shared": 0},
    }
    for name, need in expect.items():
        rec = _verify_complete_certificate(DATA / name)
        counters = rec["engine_counters"]
        assert counters["cone_cross_checks"] >= need["cone"]
        assert counters["cone_cross_checks_with_balinski_stop"] >= 1
        assert counters["balinski_stops"] >= counters["cone_cross_checks_with_balinski_stop"]
        assert counters["slice_cross_checks"] >= need["slice"]
        assert counters["slice_cross_checks"] == counters["slice_calls"]
        assert counters["slice_cross_check_orbits"] == counters["slice_vertex_orbits"]
        assert counters.get("face_cache_cross_checks", 0) >= need["reuse"]
        assert counters.get("face_cache_cross_checks", 0) == counters.get("face_cache_hits", 0)
        assert counters["container_cross_checks"] >= need["container"]
        assert counters["container_cross_check_facets"] >= 20 * counters["container_cross_checks"]
        assert counters.get("container_walk_steps", 0) >= need["walk"]
        assert counters.get("container_faces", 0) == 0  # in these runs every such list was compared, none was used alone
        assert counters.get("shared_cache_cross_checks", 0) >= need["shared"]
        assert counters.get("shared_cache_cross_checks", 0) == counters.get("shared_cache_hits", 0)
        methods = Counter(c["proof_info"]["method"] for c in rec["classes"])
        assert methods["ns_bypass_d1"] == rec["n_classes"] - 1
        assert max(c["proof_info"].get("max_depth", 0) for c in rec["classes"]) == need["depth"]


def test_record_3342_exact():
    rec = _verify_complete_certificate(TARGET, allow_partial=not IS_COMPLETE)
    assert rec["n_classes"] == 159 and rec["total_facets"] == 23973264
    assert rec["ns_total_vertices"] == 10548224 and len(rec["ns_orbits"]) == 19
    local = rec["ns_orbits"][0]
    assert local["denom"] == 1 and local["orbit"] == 512 and local["active_pos"] == 63
    tc = local["tangent_cone"]
    assert tc["method"] == "polarity_adm" and tc["section_dimension"] == 38
    assert tc["balinski_stop"] is True and tc["untreated_rays"] <= 37
    assert rec["complete"] is IS_COMPLETE
    # Each expanded proper class records how its ridges were enumerated.
    n_expanded = 0
    for cls in rec["classes"]:
        method = cls["proof_info"]["method"]
        if cls["family"] == "positivity":
            assert method == "depth0_ns_bypass"
        elif cls["id"] in rec["classes_not_expanded"]:
            assert method == "not_expanded"
        else:
            assert method.startswith(("direct_dd_d1", "ns_bypass_d1"))
            assert cls["proof_info"]["n_adj_classes"] >= 1
            n_expanded += 1
    assert n_expanded == 158 - len(rec["classes_not_expanded"])
    if not IS_COMPLETE:
        # the record says in so many words that it is not a completeness proof
        assert NOTE.is_file() and NOTE.read_bytes()[:5] == b"%PDF-"; note = _render_note_text_for_pdf_test(ROOT)
        assert "completeness of the list is not proved here" in note
        assert "proved complete" not in note


def test_ridge_counts_of_the_record_equal_direct_intersections(prover):
    """Independent of every expansion: the facets F' of class j that share a ridge with the
    representative F of class i are those for which V(F) & V(F') has affine rank D - 1.  The orbit
    of class j is generated from the relabelling generators and the count is compared with the
    recorded number of ridges of F that lead to class j."""
    rec = json.loads(TARGET.read_text())
    X, Y, A, B = rec["scenario"]
    V_list, _, D = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    Vh = np.concatenate([V, np.ones((len(V), 1), dtype=np.int64)], axis=1)
    tm = prover.get_table_maps(X, Y, A, B)
    tabs, _ = tm.tables_of_cg(V, np.ones(len(V), dtype=np.int64))
    index = {tabs[i].tobytes(): i for i in range(len(V))}
    gens = [np.array([index[tabs[i][g].tobytes()] for i in range(len(V))]) for g in tm.generators()]
    by_id = {c["id"]: c for c in rec["classes"]}

    def mask_of(cls) -> np.ndarray:
        return (V @ np.array(cls["c"], dtype=np.int64) == cls["b"]).astype(np.uint8)

    inverses = [np.argsort(gv) for gv in gens]

    def orbit_of(cls) -> np.ndarray:
        start = mask_of(cls)[None, :]
        seen = {np.packbits(start[0]).tobytes()}
        out, frontier = [start], start
        while len(frontier):
            fresh = []
            for inv in inverses:
                images = frontier[:, inv]  # image of every facet of the frontier under one generator
                keys = np.packbits(images, axis=1)
                for row, key in zip(images, keys):
                    kb = key.tobytes()
                    if kb not in seen:
                        seen.add(kb)
                        fresh.append(row)
            frontier = np.array(fresh, dtype=np.uint8).reshape(len(fresh), len(V))
            out.append(frontier)
        orbit = np.concatenate(out, axis=0)
        assert len(orbit) == cls["orbit"]
        return orbit

    # Large classes with recorded ridge counts, against themselves and each other: in the complete record
    # the six classes with at least 200 vertices (the last ones to be expanded), otherwise three large
    # classes with small orbits.
    counted = [c for c in rec["classes"] if c["ridges_to_class"] and c["n_sat"] >= 150]
    if rec["complete"]:
        big = [c for c in counted if c["n_sat"] >= 200]
        assert [(c["n_sat"], c["stab"]) for c in big] == [
            (256, 6144), (256, 3456), (256, 2304), (224, 576), (200, 576), (200, 432)
        ]
    else:
        big = sorted(counted, key=lambda c: (c["orbit"], c["id"]))[:3]
    orbits = {c["id"]: orbit_of(c) for c in big}
    n_pairs = 0
    for ci in big:
        rep_idx = np.flatnonzero(mask_of(ci))
        for cj in big:
            common = orbits[cj["id"]][:, rep_idx]
            cnt = common.sum(axis=1)
            n_shared = 0
            for k in np.flatnonzero((cnt >= D - 1) & (cnt < len(rep_idx))):
                rows = Vh[rep_idx[np.flatnonzero(common[k])]]
                # the fast modular rank only selects candidates; each ridge is confirmed by the rank
                # routine of this file (a ridge that the filter dropped would make the count too small)
                if prover.rank_mod_p(rows) == D - 1:
                    assert _rank_mod_prime(rows) == D - 1
                    n_shared += 1
            assert n_shared == ci["ridges_to_class"].get(str(cj["id"]), 0), (ci["id"], cj["id"], n_shared)
            n_pairs += 1
    total = sum(ci["ridges_to_class"].get(str(cj["id"]), 0) for ci in big for cj in big)
    assert n_pairs == len(big) ** 2 and total > 100
    if rec["complete"]:
        assert total == 4440 + 3958 + 4191 + 2170 + 1418 + 1237  # ridges inside the six largest classes
    assert all(by_id[c["id"]]["expanded"] for c in big)


def test_dropped_class_and_tampered_records_are_rejected(tmp_path: Path):
    rec = json.loads(TARGET.read_text())
    last = rec["classes"][-1]
    dropped = json.loads(json.dumps(rec))
    dropped["classes"] = dropped["classes"][:-1]
    dropped["n_classes"] -= 1
    dropped["total_facets"] -= last["orbit"]
    p1 = tmp_path / "dropped.json"
    p1.write_text(json.dumps(dropped))
    partial = not IS_COMPLETE
    with pytest.raises(AssertionError):
        _verify_complete_certificate(p1, allow_partial=partial)

    bad_edge = json.loads(json.dumps(rec))
    bad_edge["ns_orbits"][0]["edges_to_orbit"][1] += 1
    bad_edge["ns_orbits"][0]["edges_certified"] += 1
    p2 = tmp_path / "bad_edge.json"
    p2.write_text(json.dumps(bad_edge))
    with pytest.raises(AssertionError):
        _verify_complete_certificate(p2, allow_partial=partial)

    bad_stab = json.loads(json.dumps(rec))
    bad_stab["ns_orbits"][3]["stab"] *= 2
    bad_stab["ns_orbits"][3]["orbit"] //= 2
    p3 = tmp_path / "bad_stab.json"
    p3.write_text(json.dumps(bad_stab))
    with pytest.raises(AssertionError):
        _verify_complete_certificate(p3, allow_partial=partial)

    bad_balinski = json.loads(json.dumps(rec))
    bad_balinski["ns_orbits"][0]["tangent_cone"]["untreated_rays"] = 38
    p4 = tmp_path / "bad_balinski.json"
    p4.write_text(json.dumps(bad_balinski))
    with pytest.raises(AssertionError):
        _verify_complete_certificate(p4, allow_partial=partial)

    # A ridge count that is off by one breaks the double counting (or the ridge total).
    bad_ridge = json.loads(json.dumps(rec))
    counted = {str(c["id"]) for c in bad_ridge["classes"] if c["ridges_to_class"]}
    victim = next(c for c in bad_ridge["classes"] if c["ridges_to_class"] and counted & set(c["ridges_to_class"]))
    first = sorted(counted & set(victim["ridges_to_class"]))[0]  # a neighbour whose own counts are recorded
    victim["ridges_to_class"][first] += 1
    victim["proof_info"]["n_ridges"] += 1
    p5 = tmp_path / "bad_ridge.json"
    p5.write_text(json.dumps(bad_ridge))
    with pytest.raises(AssertionError):
        _verify_complete_certificate(p5, allow_partial=partial)


# ---------------------------------------------------------------------------------------------
# (a) Balinski stop rule
# ---------------------------------------------------------------------------------------------


def _ridge_graph(points: list[tuple[int, ...]], facets: list[tuple[tuple[int, ...], int]]):
    """Facet adjacency of a full-dimensional polytope: two facets are adjacent iff they share a ridge."""
    d = len(points[0])
    inc = [frozenset(i for i, v in enumerate(points) if sum(c[j] * v[j] for j in range(d)) == b) for c, b in facets]
    adj = {i: set() for i in range(len(facets))}
    for i, j in itertools.combinations(range(len(facets)), 2):
        common = sorted(inc[i] & inc[j])
        if len(common) >= d - 1:
            base = points[common[0]]
            rank = exact_rank_q([[points[k][t] - base[t] for t in range(d)] for k in common[1:]]) if len(common) > 1 else 0
            if rank == d - 2:
                adj[i].add(j)
                adj[j].add(i)
    return adj


def _connected_without(adj: dict, removed: frozenset) -> bool:
    nodes = [n for n in adj if n not in removed]
    if not nodes:
        return True
    seen = {nodes[0]}
    stack = [nodes[0]]
    while stack:
        cur = stack.pop()
        for nxt in adj[cur]:
            if nxt not in removed and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen) == len(nodes)


def _polytope_examples() -> dict[str, list[tuple[int, ...]]]:
    cube3 = list(itertools.product((0, 1), repeat=3))
    cube4 = list(itertools.product((0, 1), repeat=4))
    octa = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    cross4 = [tuple((s if i == k else 0) for i in range(4)) for k in range(4) for s in (1, -1)]
    cyclic46 = [(t, t * t, t**3, t**4) for t in range(-3, 4)]
    prism = [(x, y, z) for (x, y) in ((0, 0), (4, 0), (0, 4)) for z in (0, 1)]
    return {"cube3": cube3, "cube4": cube4, "octahedron": octa, "cross4": cross4, "cyclic(4,7)": cyclic46, "prism": prism}


def test_balinski_connectivity_and_tightness_on_small_polytopes(prover, engine):
    """The ridge graph of a d-polytope stays connected when any d - 1 facets are removed (checked
    exhaustively on examples), and d facets can disconnect it (so the bound of the rule is sharp)."""
    sharp = set()
    for name, pts in _polytope_examples().items():
        V = np.array(pts, dtype=np.int64)
        d = V.shape[1]
        st, rcs, rbs, _, _ = engine.dd_facets_of_points(V, max_rays=5000, time_limit=30.0)
        assert st == 0
        facets = list(zip(rcs, rbs))
        adj = _ridge_graph(pts, facets)
        assert min(len(nb) for nb in adj.values()) >= d
        for size in range(0, d):
            for removed in itertools.combinations(range(len(facets)), size):
                assert _connected_without(adj, frozenset(removed)), f"{name}: removing {removed} disconnects"
        if any(not _connected_without(adj, frozenset(rem)) for rem in itertools.combinations(range(len(facets)), d)):
            sharp.add(name)
    # A facet with exactly d neighbours (a simplex facet) is cut off by removing them; the ridge
    # graphs of the cubes are more than d-connected.
    assert {"octahedron", "cross4", "cyclic(4,7)", "prism"} <= sharp
    assert "cube3" not in sharp and "cube4" not in sharp


def test_balinski_rule_counts_all_untreated_facets_together(prover, engine):
    """Reading the rule orbit by orbit ("skip every orbit smaller than d") is unsound: with the
    trivial group every orbit has one facet, so the engine must look at the total."""
    ident = lambda n: np.arange(n, dtype=np.uint16).reshape(1, n)  # noqa: E731
    for name, pts in _polytope_examples().items():
        V = np.array(pts, dtype=np.int64)
        m, d = V.shape
        st, rcs, _, _, _ = engine.dd_facets_of_points(V, max_rays=5000, time_limit=30.0)
        assert st == 0
        n_facets = len(rcs)
        for use_rule in (True, False):
            orbits, stats = prover.expand_polytope_adm_mod_H(
                engine, V, ident(m), skip_initial_dd=True, balinski=use_rule
            )
            assert len(orbits) == n_facets == stats["n_orbits"] == stats["total_facets"], name
            assert stats["dimension"] == d
            if use_rule and stats["balinski_stop"]:
                assert 1 <= stats["treated_orbits"]
                assert stats["untreated_facets"] == stats["untreated_orbits"] <= d - 1
                assert stats["treated_orbits"] + stats["untreated_orbits"] == n_facets
            else:
                assert stats["treated_orbits"] == n_facets
        # With the trivial group the stop must leave at most d - 1 facets untreated,
        # so at least n_facets - (d - 1) orbits are treated even though every orbit has size 1 < d.
        _, stats = prover.expand_polytope_adm_mod_H(engine, V, ident(m), skip_initial_dd=True, balinski=True)
        assert stats["treated_orbits"] >= n_facets - (d - 1)


def test_balinski_adm_modulo_symmetry_matches_double_description(prover, engine):
    """4-cube and 4-dimensional cross-polytope modulo their full coordinate symmetry groups."""
    for pts, n_facets in ((list(itertools.product((0, 1), repeat=4)), 8), (_polytope_examples()["cross4"], 16)):
        index = {p: i for i, p in enumerate(pts)}
        is_cube = all(set(p) <= {0, 1} for p in pts)
        perms = []
        for sigma in itertools.permutations(range(4)):
            for flips in itertools.product((0, 1), repeat=4):
                if is_cube:
                    image = [tuple((p[sigma[i]] ^ flips[i]) for i in range(4)) for p in pts]
                else:
                    image = [tuple((p[sigma[i]] * (-1 if flips[i] else 1)) for i in range(4)) for p in pts]
                perms.append([index[q] for q in image])
        H = np.array(perms, dtype=np.uint16)
        V = np.array(pts, dtype=np.int64)
        orbits, stats = prover.expand_polytope_adm_mod_H(engine, V, H, skip_initial_dd=True)
        assert len(orbits) == 1 and stats["total_facets"] == n_facets
        assert H.shape[0] // orbits[0][3] == n_facets


def test_rank_mod_p_is_a_lower_bound_and_exact_on_samples(prover):
    rng = np.random.default_rng(20261203)
    for _ in range(40):
        m, n = int(rng.integers(1, 9)), int(rng.integers(1, 9))
        base = rng.integers(-3, 4, size=(m, max(1, min(m, n) - int(rng.integers(0, 2)))))
        mat = base @ rng.integers(-3, 4, size=(base.shape[1], n))
        exact = exact_rank_q(mat.tolist())
        assert prover.rank_mod_p(mat) == exact
    big = [[(1 << 70) + 3, 5], [7, (1 << 65) + 1]]
    assert prover.rank_mod_p(np.array(big, dtype=object)) == 2
    assert prover.rank_mod_p(np.array([[prover.RANK_PRIME, 0], [0, 1]], dtype=object)) == 1  # a lower bound only
    with pytest.raises(AssertionError):
        prover.certify_full_dimension(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int64))
    prover.certify_full_dimension(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64))


def test_vectorised_rotation_equals_the_reference_rotation(prover, engine):
    X, Y, A, B = 2, 3, 3, 2
    V_list, _, D = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    st, rcs, rbs, rzs, _ = engine.dd_facets_of_points(V, max_rays=20000, time_limit=60.0)
    assert st == 0 and len(rcs) == 1260
    checked = 0
    for c, b, z in list(zip(rcs, rbs, rzs))[::97]:
        inc = np.array([(int(z[i >> 6]) >> (i & 63)) & 1 for i in range(len(V))], dtype=np.int8)
        sat = np.flatnonzero(inc)
        j_drop = next(j for j in range(D) if c[j] != 0)
        cols = [k for k in range(D) if k != j_drop]
        st2, sub_c, sub_b, _, _ = engine.dd_facets_of_points(V[sat][:, cols], max_rays=20000, time_limit=60.0)
        assert st2 == 0
        for s_c, s_b in list(zip(sub_c, sub_b))[:12]:
            ref = exact_rotate_from_ridge_ineq(V_list, c, b, inc.tolist(), s_c, s_b, j_drop)
            got = prover.rotate_ridge_exact(V, V_list, c, b, inc, s_c, s_b, j_drop)
            assert got[0] == ref[0] and got[1] == ref[1] and got[2].tolist() == ref[2]
            assert verify_facet_exact(V_list, list(got[0]), got[1])["is_facet"]
            checked += 1
    assert checked >= 100
    # Large entries take the arbitrary-precision path and give the same answer.
    scale = 1 << 40
    c0, b0, z0 = rcs[0], rbs[0], rzs[0]
    inc0 = np.array([(int(z0[i >> 6]) >> (i & 63)) & 1 for i in range(len(V))], dtype=np.int8)
    j0 = next(j for j in range(D) if c0[j] != 0)
    st3, sub_c, sub_b, _, _ = engine.dd_facets_of_points(
        V[np.flatnonzero(inc0)][:, [k for k in range(D) if k != j0]], max_rays=20000, time_limit=60.0
    )
    assert st3 == 0
    big_c = tuple(x * scale for x in sub_c[0])
    ref = exact_rotate_from_ridge_ineq(V_list, c0, b0, inc0.tolist(), big_c, sub_b[0] * scale, j0)
    got = prover.rotate_ridge_exact(V, V_list, c0, b0, inc0, big_c, sub_b[0] * scale, j0)
    assert got[0] == ref[0] and got[1] == ref[1] and got[2].tolist() == ref[2]


# ---------------------------------------------------------------------------------------------
# (b) Cone fallback
# ---------------------------------------------------------------------------------------------


def test_polarity_enumeration_equals_double_description_at_ns_vertices(prover, engine):
    """Every tangent cone met while classifying NS(3,3,3,2) is recomputed by polarity modulo the
    vertex stabiliser (with the Balinski stop) and compared ray orbit by ray orbit."""
    prover.ENGINE_STATS.clear()
    orbits, diag = prover.prove_ns_vertices_complete(engine, 3, 3, 3, 2, cross_check=True)
    assert diag["status"] == "complete"
    assert len(orbits) == 17 and sum(o["orbit"] for o in orbits) == 324216
    stats = prover.ENGINE_STATS
    assert stats["cone_cross_checks"] >= 10
    assert stats["cone_cross_checks_with_balinski_stop"] >= 1
    assert stats["cone_cross_check_rays"] >= 1000


def test_forced_bypass_with_forced_cone_fallback_reproduces_2233(prover, engine):
    rec = prover.prove_scenario(engine, 2, 2, 3, 3, force_bypass=True, force_cone_fallback=True, skip_quantum=True)
    assert rec["complete"] is True
    assert (rec["n_classes"], rec["total_facets"], rec["ns_total_vertices"]) == (4, 1116, 1161)
    assert rec["engine_counters"]["face_cone_fallbacks"] >= 40
    methods = Counter(c["proof_info"]["method"] for c in rec["classes"])
    assert methods == Counter({"ns_bypass_d1": 3, "depth0_ns_bypass": 1})
    assert sum(c["proof_info"].get("ns_face_cone_fallbacks", 0) for c in rec["classes"]) >= 40


def test_cone_fallback_rejects_non_interior_rays_and_overflow(prover, engine):
    gens = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, -1]], dtype=np.int64)
    ident = np.arange(4, dtype=np.uint16).reshape(1, 4)
    reps, stats = prover.cone_extreme_rays_mod_H(engine, gens, [2, 2, 1], ident)
    rays = sorted(r for r, _, _ in reps)
    assert rays == [(0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1)]
    assert stats["n_orbits"] == 4
    for r, mult, inc in reps:
        assert mult == 1
        dots = [sum(int(g[j]) * r[j] for j in range(3)) for g in gens]
        assert min(dots) == 0 and [int(d == 0) for d in dots] == inc.tolist()
        assert sum(inc.tolist()) >= 2
    with pytest.raises(AssertionError):
        prover.cone_extreme_rays_mod_H(engine, gens, [1, 1, 2], ident)  # last generator: 1 + 1 - 2 = 0
    huge = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, -1]], dtype=object) * (1 << 61)
    with pytest.raises(OverflowError):
        prover.cone_extreme_rays_mod_H(engine, huge, [2, 2, 1], ident)


# ---------------------------------------------------------------------------------------------
# (c) Slicing and (d) reuse
# ---------------------------------------------------------------------------------------------


def test_table_maps_group_generators_and_lifting(prover):
    X, Y, A, B = 2, 3, 3, 2
    tm = prover.get_table_maps(X, Y, A, B)
    V_list, _, D = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    tabs, dens = tm.tables_of_cg(V, np.ones(len(V), dtype=np.int64))
    assert set(np.unique(tabs).tolist()) == {0, 1} and int(dens.max()) == 1
    assert np.array_equal(tabs @ tm.S.T, V) and np.array_equal(tabs @ tm.nvec, dens)
    # a rational point: the average of two deterministic points
    mid, mid_den = tm.tables_of_cg((V[0] + V[5])[None, :], np.array([2], dtype=np.int64))
    assert np.array_equal(tm.S @ mid[0], V[0] + V[5]) and int(tm.nvec @ mid[0]) == 2 == int(mid_den[0])
    # slack weights reproduce an inequality on every vertex
    A_pos, b_pos, _ = build_positivity_ineqs(X, Y, A, B)
    c = [3, -1, 0, 2] + [0] * (D - 4)
    w = tm.slack_weights(c, 5)
    assert (tabs @ w).tolist() == [5 - sum(ci * vi for ci, vi in zip(c, v)) for v in V_list]
    # generators permute table entries and map deterministic tables to deterministic tables
    index = {tabs[i].tobytes(): i for i in range(len(tabs))}
    for g in tm.generators():
        assert sorted(g.tolist()) == list(range(tm.M))
        images = [index[tabs[i][g].tobytes()] for i in range(len(tabs))]
        assert sorted(images) == list(range(len(tabs)))
    # lifting from the reduced coordinates of a facet (hyperplane c . p = b with coordinate j dropped)
    row = list(A_pos[7])
    j = next(k for k in range(D) if row[k] != 0)
    on_face = [i for i, v in enumerate(V_list) if sum(a * x for a, x in zip(row, v)) == b_pos[7]]
    cols = [k for k in range(D) if k != j]
    red = V[on_face][:, cols]
    full, den = prover.lift_points([(tuple(row), b_pos[7], j)], red, np.ones(len(on_face), dtype=np.int64))
    assert np.array_equal(full, V[on_face] * den[:, None])
    # table weights back to an inequality in the coordinates of the face
    w7 = tm.slack_weights(row, b_pos[7])
    rc, rb = prover._ineq_in_face_coords(tm, [], w7)
    assert list(rc) == row and rb == b_pos[7]


def test_sliced_outer_vertices_equal_the_edge_walk(prover, engine):
    """Every proper class of (2,2,3,3) expanded by the bypass, with the outer vertices of each facet
    obtained by slicing NS and compared with the edge walk on that facet."""
    saved = (prover.SLICING["enabled"], prover.DD_POLICY["force_bypass_depth"])
    prover.SLICING["enabled"] = True
    try:
        rec = prover.prove_scenario(engine, 2, 2, 3, 3, force_bypass=True, cross_check=True, skip_quantum=True)
    finally:
        prover.SLICING["enabled"], prover.DD_POLICY["force_bypass_depth"] = saved
    assert rec["complete"] is True
    assert (rec["n_classes"], rec["total_facets"]) == (4, 1116)
    counters = rec["engine_counters"]
    assert counters["slice_calls"] == counters["slice_cross_checks"] == 3
    assert counters["slice_cross_check_orbits"] == counters["slice_vertex_orbits"] >= 50
    assert counters["slice_images"] == sum(c["orbit"] for c in rec["classes"] if c["family"] != "positivity")


def test_lifted_seeds_are_recertified(prover):
    small = json.loads((ROOT / "data" / "oqp1_bell_phase2" / "baseline_3332.json").read_text())
    V_list, _, D = build_scenario(3, 3, 4, 2)
    V = np.array(V_list, dtype=np.int64)
    for cls in small["classes"][:6]:
        c_l = prover.lift_inequality((3, 3, 3, 2), (3, 3, 4, 2), cls["c"])
        assert len(c_l) == D
        inc = prover.certified_facet_incidence(V, c_l, cls["b"])
        assert inc is not None
        ref = verify_facet_exact(V_list, c_l, cls["b"])
        assert ref["is_facet"] and sorted(np.flatnonzero(inc).tolist()) == ref["sat_indices"]
    bad = prover.lift_inequality((3, 3, 3, 2), (3, 3, 4, 2), small["classes"][3]["c"])
    bad[0] += 1
    assert prover.certified_facet_incidence(V, bad, small["classes"][3]["b"]) is None


# ---------------------------------------------------------------------------------------------
# (e) Container rule
# ---------------------------------------------------------------------------------------------


def _independent_columns(prover, pts: np.ndarray) -> list[int]:
    """Columns that keep the affine dimension of a point set, so that it becomes full-dimensional."""
    diff = pts[1:] - pts[0]
    cols: list[int] = []
    for j in range(pts.shape[1]):
        if prover.rank_mod_p(diff[:, cols + [j]]) == len(cols) + 1:
            cols.append(j)
    return cols


def _facet_vertex_sets(prover, engine, pts: np.ndarray, dim: int) -> set:
    """Vertex sets of all facets of conv(pts), by double description in full-dimensional coordinates."""
    cols = _independent_columns(prover, pts)
    assert len(cols) == dim
    red = np.ascontiguousarray(pts[:, cols])
    st, rcs, rbs, _, _ = engine.dd_facets_of_points(red, max_rays=200000, time_limit=120.0)
    assert st == 0
    out = set()
    for rc, rb in zip(rcs, rbs):
        slack = int(rb) - red @ np.array([int(x) for x in rc], dtype=np.int64)
        assert int(slack.min()) >= 0
        out.add(frozenset(np.flatnonzero(slack == 0).tolist()))
    return out


def test_container_rule_lists_the_facets_of_faces_of_a_facet(prover, engine):
    """The facets of a ridge, and of a face one level further down, are the inclusion-maximal
    intersections with the other ridges of a facet; compared with double description of the faces."""
    X, Y, A, B = 2, 3, 4, 2
    V_list, _, D = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    rec = json.loads((DATA / "baseline_2342.json").read_text())
    n_ridges = n_deeper = 0
    for cls in rec["classes"]:
        if cls["family"] == "positivity" or cls["n_sat"] > 48:
            continue
        sat = np.array(verify_facet_exact(V_list, cls["c"], cls["b"])["sat_indices"])
        ridges = sorted(_facet_vertex_sets(prover, engine, V[sat], D - 1), key=sorted)
        assert len(ridges) == sum(cls["ridges_to_class"].values())
        masks = np.zeros((len(ridges), len(sat)), dtype=np.uint8)
        for i, ridge in enumerate(ridges):
            masks[i, sorted(ridge)] = 1
        for i in range(0, len(ridges), max(1, len(ridges) // 6)):
            phi = np.array(sorted(ridges[i]))
            rows = prover.maximal_intersections(masks, phi, D - 2)
            got = {frozenset(np.flatnonzero(masks[k][phi]).tolist()) for k in rows}
            want = _facet_vertex_sets(prover, engine, V[sat][phi], D - 2)
            assert got == want and len(rows) == len(want)
            n_ridges += 1
            phi2 = phi[sorted(sorted(want, key=sorted)[0])]
            rows2 = prover.maximal_intersections(masks, phi2, D - 3)
            got2 = {frozenset(np.flatnonzero(masks[k][phi2]).tolist()) for k in rows2}
            assert got2 == _facet_vertex_sets(prover, engine, V[sat][phi2], D - 3) and len(rows2) == len(got2)
            n_deeper += 1
    assert n_ridges >= 12 and n_deeper >= 12
    # a face that lies in no facet of the list is refused
    with pytest.raises(AssertionError):
        prover.maximal_intersections(masks, np.arange(masks.shape[1]), D - 2)


@pytest.mark.parametrize("scenario,name", [((2, 2, 3, 3), "baseline_2233.json"), ((2, 3, 4, 2), "baseline_2342.json")])
def test_relabelling_transport_reaches_every_facet_of_a_class(prover, scenario, name: str):
    X, Y, A, B = scenario
    V_list, _, _ = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    tm = prover.get_table_maps(X, Y, A, B)
    tabs, _ = tm.tables_of_cg(V, np.ones(len(V), dtype=np.int64))
    tr = prover.RelabellingTransport(tm, tabs)
    assert len(tr.GA) * len(tr.GB) * len(tr.pre) == group_order(X, Y, A, B)
    index = {tabs[i].tobytes(): i for i in range(len(tabs))}
    gens = tm.generators()
    rng = np.random.default_rng(5)
    reps = []
    for cls in json.loads((DATA / name).read_text())["classes"]:
        rep = np.zeros(len(V), dtype=np.int64)
        rep[verify_facet_exact(V_list, cls["c"], cls["b"])["sat_indices"]] = 1
        reps.append(rep)
        for _ in range(5):
            g = np.arange(tm.M)
            for k in rng.integers(0, len(gens), size=12):
                g = g[gens[int(k)]]
            image_of = np.array([index[tabs[i][g].tobytes()] for i in range(len(V))])
            target = np.zeros(len(V), dtype=np.int64)
            target[image_of] = rep
            gv, gt = tr.find(rep, target)
            assert np.array_equal(target[gv], rep) and np.array_equal(tabs[:, gt], tabs[gv])
            # the carried inequality cuts out exactly the image facet
            slack = tabs @ tm.slack_weights(cls["c"], cls["b"])[gt]
            assert int(slack.min()) >= 0 and np.array_equal(slack == 0, target.astype(bool))
    with pytest.raises(AssertionError):
        tr.find(reps[1], reps[2])  # representatives of two different classes


def test_shared_cache_claims(prover, engine, tmp_path: Path):
    """Who expands a face that several processes meet: the first one takes a lock, a second one is
    told that the face is busy (or waits), a lock of a process that no longer exists is ignored,
    and nobody expands a face whose list is already stored."""
    tm = prover.get_table_maps(2, 2, 3, 3)
    V_list, _, _ = build_scenario(2, 2, 3, 3)
    tabs, _ = tm.tables_of_cg(np.array(V_list, dtype=np.int64), np.ones(len(V_list), dtype=np.int64))
    cache = prover.SharedFaceCache(engine, tm, tabs, tmp_path / "faces")
    assert cache.claim("aaaa") is True and (tmp_path / "faces" / "aaaa.lock").read_text() == str(os.getpid())
    with pytest.raises(prover.FaceBusy):
        cache.claim("aaaa", wait=False)  # the lock belongs to a live process (this one)
    assert cache.busy("aaaa") is False  # busy means: held by another live process
    (tmp_path / "faces" / "eeee.lock").write_text(str(os.getppid()))
    assert cache.busy("eeee") is True and cache.busy("ffff") is False
    cache.release("aaaa")
    assert not (tmp_path / "faces" / "aaaa.lock").exists()
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    (tmp_path / "faces" / "bbbb.lock").write_text(str(gone.pid))
    assert cache.claim("bbbb", wait=False) is True  # the owner of the lock has exited
    (tmp_path / "faces" / "cccc.npz").write_bytes(b"")
    assert cache.claim("cccc") is False  # already stored: nothing to expand
    memory_only = prover.SharedFaceCache(engine, tm, tabs, None)
    assert memory_only.claim("dddd") is True


def test_container_rule_inside_the_bypass(prover, engine):
    """Forced-bypass proofs with the container rule: compared with the direct computation ridge by
    ridge on (2,2,3,3), and through the ridge counts of every class on (2,3,4,2)."""
    saved = dict(prover.SLICING)
    prover.SLICING["enabled"] = True
    prover.SLICING["containers"] = True
    try:
        rec = prover.prove_scenario(engine, 2, 2, 3, 3, force_bypass=True, cross_check=True, skip_quantum=True)
        rec2 = prover.prove_scenario(engine, 2, 3, 4, 2, force_bypass=True, skip_quantum=True)
    finally:
        prover.SLICING.clear()
        prover.SLICING.update(saved)
    assert rec["complete"] is True and (rec["n_classes"], rec["total_facets"]) == (4, 1116)
    assert rec["engine_counters"]["container_cross_checks"] >= 3
    assert rec2["complete"] is True and rec2["engine_counters"]["container_faces"] >= 50
    ref = json.loads((DATA / "baseline_2342.json").read_text())
    got_fp, ref_fp = prover.certificate_fingerprint(rec2), prover.certificate_fingerprint(ref)
    assert got_fp["classes"] == ref_fp["classes"] and got_fp["ridge_counts"] == ref_fp["ridge_counts"]


# ---------------------------------------------------------------------------------------------
# Replays under -W error and under the undefined-behaviour sanitizer
# ---------------------------------------------------------------------------------------------


def _run_prover(args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "3")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-W", "error", str(SCRIPT), *args], capture_output=True, text=True, env=env, cwd=str(ROOT)
    )


def test_ns_3342_replay_under_warnings_as_errors(tmp_path: Path):
    """Re-run the exact NS(3,3,4,2) vertex classification and compare it with the certificate."""
    res = _run_prover(["--scenarios", "3342", "--ns-only", "--out-dir", str(tmp_path)])
    assert res.returncode == 0, res.stderr[-2000:] + res.stdout[-2000:]
    got = json.loads((tmp_path / "ns_3342.json").read_text())
    _assert_no_floats(got)
    want = json.loads(TARGET.read_text())
    assert got["ns_total_vertices"] == want["ns_total_vertices"] == 10548224

    # The representative of an orbit need not be the same in every run, so representatives are
    # compared through their canonical forms.
    def strip(orbits):
        return [{k: v for k, v in o.items() if k not in ("tangent_cone", "p_num")} for o in orbits]

    def forms(orbits):
        return [
            _ns_canonical_form_and_stabiliser(3, 3, 4, 2, _probability_table(3, 3, 4, 2, o["p_num"], o["denom"]))[0]
            for o in orbits
        ]

    assert strip(got["ns_orbits"]) == strip(want["ns_orbits"])
    assert forms(got["ns_orbits"]) == forms(want["ns_orbits"])
    local = got["ns_orbits"][0]["tangent_cone"]
    assert local["method"] == "polarity_adm" and local["balinski_stop"] is True
    assert local["untreated_rays"] <= local["section_dimension"] - 1 == 37


def test_engine_under_ubsan_and_warnings_as_errors(tmp_path: Path):
    """Compile both C kernels with the undefined-behaviour sanitizer (no recovery) and run a
    forced-bypass proof of (2,2,3,3) in which every tangent cone is also recomputed by polarity."""
    res = _run_prover(
        ["--scenarios", "2233", "--force-bypass", "--cross-check", "--out-dir", str(tmp_path)],
        env_extra={"OQP1_3342_SANITIZE": "1"},
    )
    assert res.returncode == 0, res.stderr[-3000:] + res.stdout[-2000:]
    assert "runtime error" not in res.stderr
    assert "sanitizer build" in res.stdout
    rec = json.loads((tmp_path / "baseline_2233.json").read_text())
    assert (rec["n_classes"], rec["total_facets"], rec["ns_total_vertices"]) == (4, 1116, 1161)
    assert rec["engine_counters"]["cone_cross_checks"] >= 40
    assert rec["oqp26b_all_violated"] is True


def test_worker_pipeline_reproduces_a_baseline_and_a_partial_record(tmp_path: Path):
    """The pipeline of the (3,3,4,2) record on (2,3,4,2): a first pass with a ray cap that lets the
    double description of the five smallest classes finish, two workers at the same time for the
    other four (bypass with slicing and the container rule; a worker uses the ridge lists that the
    other one has stored by then), and the merge.  The merged record must have the
    run-independent fields of the committed baseline, ridge counts included.  The same pipeline with
    three classes left out must give a partial record."""
    seeds = ["--seed-certificates", str(DATA / "baseline_2342.json")]
    limits = ["--direct-dd-time", "5", "--direct-dd-cap", "200", "--slice", "--containers"]
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    for tag, leave, merge_extra, out_name in (
        ("full", [], ["--compare-with", str(DATA)], "baseline_2342.json"),
        ("part", ["--leave-unexpanded", "64:96,64:144,64:256"], ["--finalize-partial"], "partial_2342.json"),
    ):
        out = tmp_path / tag
        common = ["--scenarios", "2342", "--checkpoint-dir", str(out / "checkpoints"), "--out-dir", str(out)]
        first = _run_prover([*common, *seeds, *limits, "--dd-only"])
        assert first.returncode == 0, first.stderr[-2000:]
        assert "direct double description not finished for 4 classes with |V| in [56, 64, 64, 64]" in first.stdout
        procs = [
            subprocess.Popen(
                [sys.executable, "-W", "error", str(SCRIPT), *common, *limits, *leave, "--worker", f"{k}/2"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=str(ROOT),
            )
            for k in (0, 1)
        ]
        outs = [pr.communicate(timeout=900) for pr in procs]
        assert all(pr.returncode == 0 for pr in procs), outs[0][1][-1500:] + outs[1][1][-1500:]
        merged = _run_prover([*common, "--merge-workers", "2", *merge_extra])
        assert merged.returncode == 0, merged.stderr[-2000:] + merged.stdout[-1000:]
        rec = _verify_complete_certificate(out / out_name, allow_partial=bool(leave))
        open_classes = sorted((c["n_sat"], c["stab"]) for c in rec["classes"] if c["proof_info"]["method"] == "not_expanded")
        methods = Counter(c["proof_info"]["method"] for c in rec["classes"])
        if leave:
            assert open_classes == [(64, 96), (64, 144), (64, 256)] and rec["complete"] is False
            assert methods["direct_dd_d1"] == 5 and methods["ns_bypass_d1"] == 1
        else:
            assert not open_classes and "run-independent fields equal those of the reference" in merged.stdout
            assert methods["direct_dd_d1"] == 5 and methods["ns_bypass_d1"] == 4
            assert rec["engine_counters"]["container_faces"] >= 20


def test_interrupted_class_is_continued_from_its_saved_state(tmp_path: Path):
    """A run that is stopped between two ridges of a class saves the known ridge orbits and which of
    them are done; the next run continues from there and reaches the committed baseline."""
    seeds = ["--seed-certificates", str(DATA / "baseline_2342.json")]
    limits = ["--direct-dd-time", "5", "--direct-dd-cap", "200", "--slice", "--containers"]
    common = ["--scenarios", "2342", "--checkpoint-dir", str(tmp_path / "checkpoints"), "--out-dir", str(tmp_path)]
    first = _run_prover([*common, *seeds, *limits, "--dd-only"])
    assert first.returncode == 0 and "not finished for 4 classes" in first.stdout, first.stderr[-2000:]
    stopped = _run_prover(
        [*common, *limits], env_extra={"OQP1_3342_STOP_AFTER_RIDGES": "7", "OQP1_3342_PROGRESS_SEC": "0"}
    )
    assert stopped.returncode == 0, stopped.stderr[-2000:]
    assert "STOPPED (Stop requested between two ridges" in stopped.stdout
    saved = list((tmp_path / "checkpoints").glob("checkpoint_2342_progress_*.npz"))
    assert len(saved) == 1
    with np.load(saved[0]) as z:
        assert int(z["done"].sum()) == 7 and len(z["done"]) > 7
    again = _run_prover([*common, *limits, "--compare-with", str(DATA)])
    assert again.returncode == 0, again.stderr[-2000:] + again.stdout[-1000:]
    assert "continuing a saved state" in again.stdout and ", 7 done," in again.stdout
    assert "run-independent fields equal those of the reference" in again.stdout
    assert not list((tmp_path / "checkpoints").glob("checkpoint_2342_progress_*.npz"))
    _verify_complete_certificate(tmp_path / "baseline_2342.json")


def _reproduction_commands() -> list[str]:
    blocks = _render_note_text_for_pdf_test(ROOT).split("```")
    assert len(blocks) >= 3 and len(blocks) % 2 == 1
    return [ln.strip() for ln in blocks[-2].strip().splitlines() if ln.strip()]


def test_reproduction_block_has_no_placeholders_and_every_script_and_option_exists():
    cmds = _reproduction_commands()
    assert len(cmds) >= 6
    for cmd in cmds:
        assert "<" not in cmd and ">" not in cmd and "..." not in cmd, cmd
        toks = shlex.split(cmd)
        assert toks[:2] == ["uv", "run"], cmd
        assert not any(re.fullmatch(r"[A-Z][A-Z_]*(\.[a-z]+)?", t) for t in toks), cmd
        targets = [t for t in toks if t.startswith(("scripts/", "tests/"))]
        assert len(targets) == 1 and (ROOT / targets[0]).exists(), cmd
        for t in toks:
            if t.startswith("data/"):
                for part in t.split(","):
                    assert (ROOT / part).exists(), part
        if targets[0].startswith("scripts/"):
            src = (ROOT / targets[0]).read_text()
            i = toks.index(targets[0])
            for opt in [t for t in toks[i + 1 :] if t.startswith("--")]:
                assert f'"{opt}"' in src, f"{targets[0]} does not define {opt}"
        if "--out-dir" in toks:
            out_dir = toks[toks.index("--out-dir") + 1]
            assert Path(out_dir).parts[0] == "replay_oqp1_3342", "Replays must not write into the repository's own files"
            assert "replay_oqp1_3342/" in (ROOT / ".gitignore").read_text().splitlines()
    # every committed certificate of this record is reproduced by one of the commands
    produced = {"baseline_2233.json", "baseline_2342.json", "baseline_3332.json", TARGET.name}
    for cmd in cmds:
        toks = shlex.split(cmd)
        if "--out-name" in toks:
            produced.add(toks[toks.index("--out-name") + 1])
    assert produced == {q.name for q in DATA.glob("*.json")}


def test_first_reproduction_command_replays_the_baseline_gate(tmp_path: Path):
    """The first documented command, with only its output folder redirected: default-mode proofs of the
    three baseline scenarios under warnings-as-errors, compared with the committed certificates."""
    toks = shlex.split(_reproduction_commands()[0])
    assert toks[:5] == ["uv", "run", "python", "-W", "error"] and "--compare-with" in toks
    toks[toks.index("--out-dir") + 1] = str(tmp_path)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "3")
    res = subprocess.run([sys.executable, *toks[3:]], capture_output=True, text=True, cwd=str(ROOT), env=env)
    assert res.returncode == 0, res.stderr[-3000:] + res.stdout[-2000:]
    assert res.stdout.count("run-independent fields equal those of the reference") == 3
    for name in ("baseline_2233.json", "baseline_2342.json", "baseline_3332.json"):
        _assert_no_floats(json.loads((tmp_path / name).read_text()))


def test_deterministic_note_matches_committed():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "oqp1_3342_write_note.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout


def test_deliverables_hygiene_no_host_paths_or_attribution():
    # The forbidden strings are stored rot13-encoded so that this file does not contain them.
    words = [
        codecs.decode(w, "rot13")
        for w in (
            "/ubzr/", "/Hfref/", "/gzc/", "pb-nhguberq-ol", "naguebcvp", "bcranv", "pynhqr", "trzvav", "pungtcg",
            "tcg-", "fbaarg", "bchf ", "pbqrk",
        )
    ]
    pat = re.compile("|".join(re.escape(w) for w in words), re.IGNORECASE)
    paths = [
        SCRIPT,
        ROOT / "scripts" / "oqp1_3342_write_note.py",
        NOTE,
        ROOT / "tests" / "test_oqp1_3342.py",
        *sorted(DATA.glob("*.json")),
    ]
    for p in paths:
        assert p.exists(), f"Missing deliverable {p}"
        hit = pat.search(p.read_text(encoding="latin-1" if str(p).endswith(".pdf") else "utf-8"))
        assert hit is None, f"{p.name}: {hit.group(0) if hit else ''}"


def _render_note_text_for_pdf_test(repo_root):
    import importlib.util as _ilu
    _sp = repo_root / "scripts/oqp1_3342_write_note.py"
    _spec = _ilu.spec_from_file_location("_note_ren_mod", _sp)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    return _mod.render_note()
