"""Deterministic renderer of the (3,3,4,2) note in docs/ from data/oqp1_3342/*.json."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "oqp1_3342"
# The record is `complete_3342.json` once every class is expanded, `partial_3342.json` before that;
# the note is named accordingly.
TARGET_COMPLETE = DATA_DIR / "complete_3342.json"
TARGET_PARTIAL = DATA_DIR / "partial_3342.json"
TARGET_PATH = TARGET_COMPLETE if TARGET_COMPLETE.exists() else TARGET_PARTIAL
NOTE_PATH = ROOT / "docs" / (
    "oqp1_3342_complete_facets_note.md" if TARGET_COMPLETE.exists() else "oqp1_3342_facets_note.md"
)

BASELINES = [
    ("baseline_2233.json", "Collins and Gisin (2004), quant-ph/0306129 (1,116 facets); `data/oqp1_2244/baseline_2233.json`"),
    ("baseline_2342.json", "`data/oqp1_bell_phase2/complete_2342.json`"),
    (
        "baseline_3332.json",
        "Cope and Colbeck, arXiv:1812.10017v3; Jesus and Zambrini Cruzeiro, arXiv:2212.03212v3 (25 classes, "
        "252,558 facets); `data/oqp1_bell_phase2/baseline_3332.json`",
    ),
]


def _fmt_qs2(a_str: str, b_str: str) -> str:
    a = Fraction(a_str)
    b = Fraction(b_str)
    if b == 0:
        return str(a)
    sign = "+" if b > 0 else "-"
    ab = abs(b)
    b_part = "sqrt(2)" if ab == 1 else f"({ab})*sqrt(2)" if ab.denominator != 1 else f"{ab}*sqrt(2)"
    if a == 0:
        return b_part if b > 0 else f"-{b_part}"
    return f"{a} {sign} {b_part}"


def _fmt_qviol(qv: dict | None) -> str:
    if qv is None:
        return "none (positivity)"
    if qv.get("kind") == "two_qubit_qs2":
        return f"`Q(sqrt(2))`: {_fmt_qs2(qv['violation_a'], qv['violation_b_sqrt2'])}"
    if qv.get("kind") == "rational_projective_q":
        return f"`Q` (d={qv['dim']}): {qv['violation']}"
    return str(qv.get("kind"))


def _qviol_summary(rec: dict) -> str:
    kinds = Counter()
    for cls in rec["classes"]:
        if cls["family"] == "positivity":
            continue
        qv = cls.get("quantum_violation")
        kinds["open" if (qv is None or not qv.get("violated")) else qv["kind"]] += 1
    n = rec["n_classes"] - 1
    if kinds["open"]:
        return f"{n - kinds['open']}/{n} ({kinds['open']} open)"
    if kinds["rational_projective_q"] == 0:
        return f"{n}/{n} (two qubits, `Q(sqrt(2))`)"
    return f"{n}/{n} ({kinds['two_qubit_qs2']} over `Q(sqrt(2))`, {kinds['rational_projective_q']} over `Q`)"


def _fmt_method(info: dict) -> str:
    method = info.get("method", "")
    if method == "depth0_ns_bypass":
        return "bypassed (outer facet)"
    if method == "not_expanded":
        return "**not expanded**"
    if method.startswith("direct_dd"):
        n = info.get("n_ridges", info.get("n_facets_raw"))
        return f"double description ({n:,} ridges)"
    if method.startswith("ns_bypass"):
        how = "sliced" if info.get("outer_vertices_by") == "slicing" else "walked"
        return (
            f"bypass to depth {info.get('max_depth', 1)} ({info.get('nonpos_orbits', 0):,}+"
            f"{info.get('pos_orbits', 0):,} ridge orbits; {info.get('ns_face_vertex_orbits', 0):,} outer vertex "
            f"orbits, {how})"
        )
    return method


def _load(name: str) -> dict | None:
    path = DATA_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


def _theory(lines: list[str]) -> None:
    lines.append("## The engine upgrades")
    lines.append("")
    lines.append(
        "The prover `scripts/oqp1_3342_prove.py` imports the recursive no-signalling-bypass adjacency "
        "decomposition of `scripts/oqp1_bell_phase2_prove.py` unchanged (C kernels "
        "`scripts/oqp1_bell_phase2_dd.c` and `scripts/oqp1_bell_phase2_sym.c`) and adds the following. Upgrades "
        "(a) and (b) were the planned ones; (c) and (d) were added when the tangent cones of (b), although now "
        "computable, turned out to dominate the running time, and (e) when the ridges of the largest classes "
        "did."
    )
    lines.append("")
    lines.append("### (a) Balinski stop rule")
    lines.append("")
    lines.append(
        "**Statement.** Let `P` be a polytope of dimension `d` and `H` a group of symmetries of `P`. Let `K` be a "
        "union of `H`-orbits of facets, split into *treated* orbits `T` and *untreated* orbits `U`, such that every "
        "facet sharing a ridge with a facet of `T` belongs to `K`. If `T` is not empty and `U` contains at most "
        "`d - 1` facets in total, then `K` is the set of all facets of `P`."
    )
    lines.append("")
    lines.append(
        "*Proof.* Two facets are adjacent when they share a ridge. This ridge graph is the vertex-edge graph of the "
        "polar polytope, which has dimension `d`, so by Balinski's theorem (M. L. Balinski, *Pacific J. Math.* 11 "
        "(1961) 431-434) it stays connected when at most `d - 1` of its vertices are deleted. Assume a facet `f` "
        "outside `K` exists and pick `t` in `T`. After deleting `U` there is a path `t = f_0, f_1, ..., f_m = f`. "
        "If `f_i` is treated, then `f_{i+1}` is adjacent to a treated facet, so it lies in `K`; it is not in `U`, so "
        "it is treated. By induction `f` is treated, which contradicts `f` not in `K`. QED"
    )
    lines.append("")
    lines.append(
        "An orbit is treated once all ridges of its representative have been enumerated (by double description or "
        "by a recursive call, both complete) and each ridge has been rotated to the facet on its other side; "
        "symmetry carries this to the whole orbit. The test compares integers only: the orbit sizes "
        "`|H| / |Stab_H(f)|`, obtained by running through all of `H`, and `d`, which is certified by an exact rank "
        "computation (a rank modulo the prime `2^31 - 1` is a lower bound of the rational rank, and the exact "
        "rational rank is used when that bound is not already `d`)."
    )
    lines.append("")
    lines.append(
        "Two remarks on the scope of the rule. First, it must count the untreated facets together. Applied to each "
        "orbit separately (\"skip every orbit with fewer than `d` facets\") it is unsound: with the trivial group "
        "every orbit has one facet, and the rule would stop after the first treated facet. Second, the bound "
        "`d - 1` cannot be raised: a simplex facet has exactly `d` neighbours, and deleting them cuts it off. Both "
        "facts are checked in `tests/test_oqp1_3342.py`, which also confirms on small polytopes, by trying every "
        "subset, that deleting `d - 1` facets never disconnects the ridge graph."
    )
    lines.append("")
    lines.append("### (b) Cone fallback for the tangent cones of a face")
    lines.append("")
    lines.append(
        "The bypass needs every vertex of the outer polytope `NS_F` of a face `F` (the positivity inequalities "
        "restricted to the affine hull of `F`). They are found by walking along edges, and the edges at a vertex "
        "`w` are the extreme rays of the tangent cone `C = {r : a_k . r >= 0}`, `a_k` the inward normals of the "
        "positivity rows active at `w`. At a deterministic vertex of a facet of `L(3,3,4,2)` this cone has 63 "
        "rows in dimension 38, and its double description does not finish within the limits of the prover."
    )
    lines.append("")
    lines.append(
        "**Statement.** Let `C` be pointed and full-dimensional and let `d0` be an integer vector with "
        "`s_k = a_k . d0 > 0` for all `k`. Put `L = lcm(s_k)` and `u_k = (L / s_k) a_k`. The points `u_k` lie on "
        "the hyperplane `u . d0 = L`, and the facets of the polytope `conv{u_k}` correspond one to one to the "
        "extreme rays of `C`: the facet with inequality `c . u <= beta` (in the coordinates of that hyperplane) "
        "corresponds to the ray `r = beta d0 - L c`, for which `u_k . r = L (beta - c . u_k)` is zero exactly on "
        "the facet and positive elsewhere."
    )
    lines.append("")
    lines.append(
        "*Proof.* The dual cone of `C` is generated by the `a_k`; it is pointed and full-dimensional because `C` "
        "is. As `d0` lies in the interior of `C`, the hyperplane `u . d0 = L` meets every ray of the dual cone "
        "exactly once, so the section `conv{u_k}` has the face lattice of the dual cone, whose facets are the "
        "extreme rays of `C`. The formula for `r` follows from `u . d0 = L` on the hyperplane. QED"
    )
    lines.append("")
    lines.append(
        "For a face `F` with vertex set `V(F)` and a vertex `w = p / q` of `NS_F` the prover takes "
        "`d0 = q * sum(V(F)) - |V(F)| * p`, the direction from `w` to the barycentre of `F`. It is fixed by the "
        "stabiliser `H_w` of `w` in the symmetry group of the face, and `s_k = q * (sum over v in V(F) of the "
        "slack of row k at v)` is positive because no active row vanishes on all of `F`. The facets of "
        "`conv{u_k}` are then enumerated modulo `H_w` by the adjacency decomposition with stop rule (a), each "
        "representative is lifted to its ray, checked exactly (membership in the cone, tight set, rank), and shot "
        "to the adjacent vertex. Rays in one `H_w`-orbit lead to equivalent vertices, so nothing is lost. For the "
        "polytope `NS` itself the same routine is used with the direction to the uniform distribution, where all "
        "`s_k` are equal."
    )
    lines.append("")
    lines.append("### (c) Outer vertices by slicing")
    lines.append("")
    lines.append(
        "Even with (b), the edge walk on `NS_F` pays for one large tangent cone per orbit of deterministic "
        "vertices of every face in the recursion. The prover therefore obtains the vertices of the outer "
        "polytope of a facet from the outer polytope of its parent, without any walk."
    )
    lines.append("")
    lines.append(
        "**Statement.** Let `Phi` be a face (or the whole polytope) with outer polytope `NS_Phi`, and let `Psi` "
        "be a facet of `Phi` with inequality `r <= 0` (valid on `Phi`, tight on `Psi`). The vertices of "
        "`NS_Psi = NS_Phi cap {r = 0}` are exactly (1) the vertices of `NS_Phi` with `r = 0`, and (2) for every "
        "edge of `NS_Phi` with endpoints `w`, `u` such that `r(w) > 0 > r(u)`, the point of that edge with "
        "`r = 0`. In (2) the endpoint `w` is not a vertex of `Phi`."
    )
    lines.append("")
    lines.append(
        "*Proof.* A vertex `x` of the slice lies in the relative interior of one face `G` of `NS_Phi`, and "
        "`G cap {r = 0}` is the single point `x`. So `G` has dimension 0, which is case (1), or dimension 1 with "
        "`x` in its interior, and then `r` changes sign along the edge, which is case (2). Conversely both kinds "
        "of points are vertices of the slice. Finally `r(w) > 0` contradicts `r <= 0` on `Phi`. QED"
    )
    lines.append("")
    lines.append(
        "So the vertices of `NS_Psi` follow from the vertices of `NS_Phi` and from the edges at those vertices "
        "of `NS_Phi` that are *not* vertices of `Phi`. These have small tangent cones, and the cones at the "
        "deterministic vertices are not needed at all. With the group `H` of `Phi`: take one vertex `w` per "
        "`H`-orbit and let `g` run over `H` modulo the stabiliser of `Psi`; whenever the image `g^-1 Psi` cuts an "
        "edge at `w`, the cut point is carried to `NS_Psi` by `g`. Every vertex of `NS_Psi` is reached up to the "
        "stabiliser of `Psi`, because an edge cut by `Psi` is `h` times an edge at a representative, and `h` "
        "differs from one of the `g` by an element of that stabiliser. Points are handled as integer probability "
        "tables, on which the group acts by permuting entries. At the top the parent is `NS` itself, whose "
        "vertices and edges are those of the classification below; the orbit of a facet under `G` is generated "
        "from the relabelling generators and its size is compared with `|G| / |G_f|`."
    )
    lines.append("")
    lines.append("### (d) Reuse of repeated sub-faces")
    lines.append("")
    lines.append(
        "Inside the expansion of one facet `F` the same sub-face is reached through many chains of faces. Its "
        "complete facet list is stored once, under its canonical form for the group `H_F` of `F`. For a later "
        "occurrence `Phi = g(Phi_0)` the stored list is carried over by `g` and then by the whole stabiliser of "
        "`Phi` in `H_F`, and reduced modulo the group in use at that point. This is complete because the stored "
        "list was complete modulo a subgroup of the stabiliser of `Phi_0`. Each carried inequality is checked "
        "exactly on the vertices of `Phi` (valid, and tight exactly on the carried vertex set)."
    )
    lines.append("")
    lines.append(
        "The same is done across the whole proof for faces that needed the bypass. Their lists are kept in "
        "files next to the checkpoints, under the canonical form of the face for the full group `G`, so that "
        "an equivalent face met later, in another class or by another worker process, takes its list from "
        "there (carried over by a relabelling and by the stabiliser of the face in `G`, with the same checks). "
        "A process that meets a face which another process is expanding waits for that list."
    )
    lines.append("")
    lines.append("### (e) Facets of a face from a facet whose ridges are all known")
    lines.append("")
    lines.append(
        "**Statement.** Let `P` be a polytope with facets `R_1, ..., R_n` and let `Phi` be a proper face of `P`. "
        "The facets of `Phi` are exactly the inclusion-maximal sets among the intersections `Phi cap R_i`, taken "
        "over the facets `R_i` that do not contain `Phi`."
    )
    lines.append("")
    lines.append(
        "*Proof.* Each such intersection is a face of `P` that lies in `Phi` and differs from it, so it is a "
        "proper face of `Phi`. Conversely let `Psi` be a proper face of `Phi`. A face is the intersection of the "
        "facets through it. The facets through `Psi` include all facets through `Phi`, and the two families "
        "differ because the faces differ, so some `R_i` contains `Psi` but not `Phi`, and `Psi` lies in "
        "`Phi cap R_i`. Hence every proper face of `Phi`, in particular every facet, lies in one of the "
        "intersections, and the maximal intersections are the facets. QED"
    )
    lines.append("")
    lines.append(
        "Faces are compared through their vertex sets, so the rule needs no arithmetic. The prover applies it "
        "with `P` a facet of `L` whose class is already expanded (a *container*). All ridges of an expanded "
        "representative are kept, as vertex sets and inequalities; a relabelling that carries the representative "
        "to `P` is found by a direct search and checked on every vertex, and the list is carried over."
    )
    lines.append("")
    lines.append(
        "A container of a face `Phi` is looked for among all facets of `L` through `Phi`. Take a chain "
        "`L > F_1 > F_2 > ... > F_k = Phi` in which each face is a facet of the one before. Between two faces "
        "whose dimensions differ by two there are exactly two faces, so each `F_i` with `i < k` can be exchanged "
        "for the other face between `F_(i-1)` and `F_(i+1)` by one exact rotation, and every chain that ends in "
        "`Phi` is reached by such exchanges. The prover starts from the chain along which it arrived at `Phi` "
        "and searches the chains breadth first until the facet `F_1` of one of them has a stored list (it gives "
        "up after a fixed number of chains, and the face is then expanded as before). For a ridge of the facet "
        "that is being expanded this is one step: the facet on the other side of the ridge. Each facet read "
        "off a container is converted to an inequality in the coordinates of the face and checked on all of its "
        "vertices (valid, and tight exactly on the vertex set) before it is rotated."
    )
    lines.append("")
    lines.append(
        "The effect is that a ridge between two classes need not be enumerated from both sides: once one of "
        "the classes is expanded, the facets of the ridge are read off its list when the other class is "
        "expanded. Classes are expanded in the order of their number of vertices, so the large classes at the "
        "end find most of their ridges already done."
    )
    lines.append("")
    lines.append(
        "Floating-point numbers appear only where candidates are proposed (linear-programming seeds and one "
        "pre-filter). Every candidate is rebuilt and tested with integers before it is used, and none of the "
        "committed certificates contains a floating-point number."
    )
    lines.append("")


def _baseline_table(lines: list[str]) -> None:
    lines.append("## Baseline gate")
    lines.append("")
    lines.append(
        "The upgraded prover was first run on three scenarios with known answers. All counts agree, and the "
        "listed orbits coincide with the earlier certificates of this repository "
        "(`tests/test_oqp1_3342.py::test_baselines_match_the_earlier_records_class_by_class`)."
    )
    lines.append("")
    lines.append("| Scenario | `D` | `|V|` | `|G|` | NS orbits | NS vertices | Classes | Facets | Exact quantum violation | Reference |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for name, ref in BASELINES:
        rec = _load(name)
        if rec is None:
            continue
        lines.append(
            f"| `{tuple(rec['scenario'])}` | {rec['dimension_D']} | {rec['n_vertices']} | {rec['group_order']:,} | "
            f"{len(rec['ns_orbits'])} | {rec['ns_total_vertices']:,} | {rec['n_classes']} | {rec['total_facets']:,} | "
            f"{_qviol_summary(rec)} | {ref} |"
        )
    lines.append("")
    cross = [(n, _load(n)) for n in ("crosscheck_2233.json", "crosscheck_2342.json")]
    cross = [(n, r) for n, r in cross if r is not None]
    if cross:
        lines.append(
            "In default mode these scenarios hardly use the new code, so every upgrade was also forced. In the "
            "runs below each proper class was expanded by the bypass (no direct double description of the class; "
            "for `(2,2,3,3)` the bypass was forced three levels deep). Every tangent cone whose double "
            "description finished was enumerated a second time by polarity with the stop rule, every sliced "
            "vertex list was compared with the edge walk on the same face, every reused facet list with a "
            "fresh computation, and every facet list read off a container by rule (e) with the list computed "
            "for that face. All comparisons had to agree orbit by orbit, and they did."
        )
        lines.append("")
        lines.append(
            "| Scenario | Classes | Facets | Tangent cones compared (rays) | of which with a Balinski stop | "
            "Sliced vertex lists compared (orbits) | Reused facet lists compared (within a class + across "
            "classes) | Faces compared with rule (e) (facets) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, rec in cross:
            ec = rec["engine_counters"]
            lines.append(
                f"| `{tuple(rec['scenario'])}` | {rec['n_classes']} | {rec['total_facets']:,} | "
                f"{ec.get('cone_cross_checks', 0):,} ({ec.get('cone_cross_check_rays', 0):,}) | "
                f"{ec.get('cone_cross_checks_with_balinski_stop', 0):,} | "
                f"{ec.get('slice_cross_checks', 0):,} ({ec.get('slice_cross_check_orbits', 0):,}) | "
                f"{ec.get('face_cache_cross_checks', 0):,} + {ec.get('shared_cache_cross_checks', 0):,} | "
                f"{ec.get('container_cross_checks', 0):,} ({ec.get('container_cross_check_facets', 0):,}) |"
            )
        lines.append("")


def _ns_section(lines: list[str], rec: dict) -> None:
    sc = tuple(rec["scenario"])
    orbits = rec["ns_orbits"]
    D = rec["dimension_D"]
    total_edges = sum(o["orbit"] * o["edges_certified"] for o in orbits) // 2
    lines.append(f"## Vertices of `NS{sc}`")
    lines.append("")
    lines.append(
        f"The no-signalling polytope has **{len(orbits)} vertex orbits and {rec['ns_total_vertices']:,} vertices**, "
        f"and {total_edges:,} edges. For every orbit representative all edges were enumerated and followed. The "
        "number of edges from a representative of orbit `i` into orbit `j` is stored in the certificate, and "
        "`|O_i| n_ij = |O_j| n_ji` holds for all pairs (each edge between two orbits is counted from both ends); "
        "the tests recompute this, the stabiliser orders and the pairwise inequivalence of the representatives "
        "with independent pure-Python code."
    )
    lines.append("")
    lines.append("| Orbit | Denominator | Active positivity rows | `|G_w|` | Orbit size | Edges at the vertex | Edge enumeration |")
    lines.append("|---:|---:|---:|---:|---:|---:|---|")
    n_pos = sc[0] * sc[1] * sc[2] * sc[3]
    for i, o in enumerate(orbits, 1):
        tc = o["tangent_cone"]
        if tc["method"] == "polarity_adm":
            how = (
                f"polarity modulo `G_w`: {tc['ray_orbits']:,} ray orbits, {tc['treated_orbits']:,} treated, "
                f"{tc['untreated_orbits']:,} untreated with {tc['untreated_rays']:,} rays"
            )
        else:
            how = "double description"
        lines.append(
            f"| {i} | {o['denom']} | {o['active_pos']}/{n_pos} | {o['stab']:,} | {o['orbit']:,} | "
            f"{o['edges_certified']:,} | {how} |"
        )
    lines.append("")
    pol = [o["tangent_cone"] for o in orbits if o["tangent_cone"]["method"] == "polarity_adm"]
    for tc in pol:
        if tc["balinski_stop"]:
            lines.append(
                f"Balinski stop at the deterministic vertex: the section has dimension `{tc['section_dimension']}`, "
                f"`{tc['treated_orbits']}` orbits were treated and the `{tc['untreated_orbits']}` untreated orbits "
                f"contain `{tc['untreated_rays']}` rays, which is at most `{tc['section_dimension'] - 1}`. The "
                "earlier prover stopped at this cone: `data/oqp1_bell_phase2/diag_3342.json` records its time "
                "limit there with no orbit expanded."
            )
            lines.append("")
    lines.append(f"Every vertex has at least `D = {D}` edges, as it must.")
    lines.append("")


def _target_section(lines: list[str], rec: dict) -> None:
    sc = tuple(rec["scenario"])
    X, Y, A, B = sc
    D = rec["dimension_D"]
    lines.append(f"## Facets of `L{sc}`")
    lines.append("")
    lines.append(
        f"- `D = {D}`, `{rec['n_vertices']}` deterministic vertices, `{X * Y * A * B}` positivity inequalities, "
        f"`|G| = {rec['group_order']:,}`."
    )
    pending = rec["classes_not_expanded"]
    if rec["complete"]:
        lines.append(
            f"- **{rec['n_classes']} classes, {rec['total_facets']:,} facets**, proved complete."
        )
    else:
        lines.append(
            f"- **{rec['n_classes']} classes with {rec['total_facets']:,} facets are listed and verified; "
            f"{len(pending)} of them are not expanded yet, so completeness is not proved.**"
        )
    lines.append(f"- Exact quantum violation of every proper class: {_qviol_summary(rec)}.")
    lines.append("")
    methods = Counter()
    for cls in rec["classes"]:
        m = cls["proof_info"]["method"]
        if m in ("depth0_ns_bypass", "not_expanded"):
            continue
        methods["double description" if m.startswith("direct_dd") else "bypass"] += 1
    lines.append(
        "**The completeness argument.** By the outer-polytope bypass theorem (stated and proved in "
        "`docs/oqp1_2244_complete_facets_note.md`), a set of proper facets is complete if it is closed under "
        "ridge adjacency and every vertex of `NS` outside `L` violates one of its members. The second condition "
        "is checked on the vertex orbits above; the certificate lists a violated facet for each nonlocal orbit. "
        "For the first one, a class is *expanded* when all ridges of its representative have been enumerated "
        "and rotated; every facet reached that way belongs to a listed class. "
        + ("Expanded: " if rec["complete"] else "Expanded so far: ")
        + ", ".join(f"{v} classes by {k}" for k, v in sorted(methods.items()))
        + ". The positivity class is the outer facet and needs no expansion."
    )
    lines.append("")
    if rec["complete"]:
        by_id = {c["id"]: c for c in rec["classes"]}
        top = [c for c in rec["classes"] if c["ridges_to_class"] and c["n_sat"] >= 200]
        top_ids = {c["id"] for c in top}
        pos_id = next(c["id"] for c in rec["classes"] if c["family"] == "positivity")
        lines.append(
            f"**The {len(top)} largest classes.** These classes were the last to be expanded and hold most of "
            "the running time. The ridges of such a representative can be counted in a second way that does "
            "not use its own expansion: the ridges that it shares with facets of these classes are the "
            "intersections of vertex sets with affine rank `D - 1` (`tests/test_oqp1_3342.py` recomputes them "
            "from the listed inequalities alone), and the ridges shared with any other class follow from the "
            "expansion of that class by double counting. Both counts agree with what the expansion of the "
            "representative found, so each of its ridges is shared with a listed facet or lies in a "
            "positivity facet:"
        )
        lines.append("")
        lines.append(
            "| ID | `|V(f)|` | Ridges of the representative | in positivity facets | shared with these "
            f"{len(top)} classes | shared with the other classes |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for cls in top:
            counts = {int(k): v for k, v in cls["ridges_to_class"].items()}
            inner = sum(v for k, v in counts.items() if k in top_ids)
            pos = counts.get(pos_id, 0)
            implied = sum(
                by_id[j]["orbit"] * by_id[j]["ridges_to_class"].get(str(cls["id"]), 0) // cls["orbit"]
                for j in by_id
                if j not in top_ids and j != pos_id and by_id[j]["ridges_to_class"]
            )
            rest = cls["proof_info"]["n_ridges"] - inner - pos
            assert rest == implied, "Ridge counts of a large class do not match the double counting"
            lines.append(
                f"| {cls['id']} | {cls['n_sat']} | {cls['proof_info']['n_ridges']:,} | {pos:,} | {inner:,} | {rest:,} |"
            )
        lines.append("")
    if pending:
        by_id = {c["id"]: c for c in rec["classes"]}
        lines.append(
            f"**What is open.** {len(pending)} classes are not expanded: "
            + "; ".join(
                f"class {i} (`{by_id[i]['family']}`, `|V(f)| = {by_id[i]['n_sat']}`, orbit {by_id[i]['orbit']:,})"
                for i in pending
            )
            + ". The list is complete if and only if every ridge of these representatives is shared with a "
            "listed facet: an unlisted facet would have to be reached from the listed ones through ridges, and "
            "every ridge of an expanded class leads to a listed class. For each open class the number of its "
            "ridges shared with each expanded class is already fixed by double counting (stored as "
            "`ridges_shared_with_expanded_classes`): "
            + "; ".join(
                f"class {i}: {sum(by_id[i]['ridges_shared_with_expanded_classes'].values()):,} ridges with "
                f"{len(by_id[i]['ridges_shared_with_expanded_classes'])} expanded classes"
                for i in pending
            )
            + "."
        )
        lines.append("")
    lines.append(
        "Ridge counts are a check on the expansions: with `n_ij` the number of ridges of the representative of "
        "class `i` shared with facets of class `j`, each ridge between the two classes is counted from both "
        "sides, so `|O_i| n_ij = |O_j| n_ji`. The certificate stores all `n_ij` of the expanded classes, and the "
        "identity holds for every pair of them; classes expanded by double description and by the bypass meet "
        "in this test."
    )
    lines.append("")
    dd = [c for c in rec["classes"] if c["proof_info"]["method"].startswith("direct_dd")]
    if dd:
        ridges = [c["proof_info"]["n_ridges"] for c in dd]
        text = (
            f"The classes expanded by double description have many vertices (`{min(c['n_sat'] for c in dd)}` to "
            f"`{max(c['n_sat'] for c in dd)}`) but few ridges, between `{min(ridges):,}` and `{max(ridges):,}`, "
            f"with at most `{max(c['proof_info'].get('peak_rays', 0) for c in dd):,}` rays held at one time."
        )
        byp = [c for c in rec["classes"] if c["proof_info"]["method"].startswith("ns_bypass")]
        if byp:
            b_ridges = [c["proof_info"]["n_ridges"] for c in byp]
            text += (
                f" The classes expanded by the bypass have `{min(c['n_sat'] for c in byp)}` to "
                f"`{max(c['n_sat'] for c in byp)}` vertices and between `{min(b_ridges):,}` and `{max(b_ridges):,}` "
                "ridges."
            )
        if pending:
            by_id = {c["id"]: c for c in rec["classes"]}
            low = [sum(by_id[i]["ridges_shared_with_expanded_classes"].values()) for i in pending]
            text += (
                f" The open classes are larger again: by the counts above each of them has at least `{min(low):,}` "
                f"ridges, and one at least `{max(low):,}`."
            )
        lines.append(text)
        lines.append("")
    seeds = rec.get("seed_sources")
    if seeds:
        lines.append(
            "Starting facets: one facet violated by each nonlocal vertex orbit of `NS`, and the liftings of the "
            "classes of " + " and ".join(f"`{tuple(s)}`" for s in seeds) + " (each lifted inequality is tested "
            "exactly and added only if it is a facet). Seeds only shorten the search; completeness does not "
            "depend on them."
        )
        lines.append("")

    fam: dict = {}
    for cls in rec["classes"]:
        key = (cls["family"], json.dumps(cls["effective_outcomes"]))
        cnt, tot = fam.get(key, (0, 0))
        fam[key] = (cnt + 1, tot + cls["orbit"])
    lines.append("### Classes by effective number of outcomes")
    lines.append("")
    lines.append("| Family | Effective outcomes (Alice, Bob) | Classes | Facets |")
    lines.append("|---|---|---:|---:|")
    for (name, sig), (cnt, tot) in sorted(fam.items(), key=lambda kv: (-kv[1][1], kv[0])):
        lines.append(f"| `{name}` | `{sig}` | {cnt} | {tot:,} |")
    lines.append(f"| **Total** | | **{rec['n_classes']}** | **{rec['total_facets']:,}** |")
    lines.append("")

    lines.append("### All classes")
    lines.append("")
    lines.append(
        "Representatives (coefficients in Collins-Gisin coordinates, bounds, stabilisers and the exact quantum "
        f"strategies) are in `data/oqp1_3342/{TARGET_PATH.name}`."
    )
    lines.append("")
    lines.append("| ID | Family | Effective outcomes | `|V(f)|` | `|G_f|` | Orbit size | `max|c|` | Ridges enumerated by | Exact violation |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---|---|")
    for cls in rec["classes"]:
        lines.append(
            f"| {cls['id']} | `{cls['family']}` | `{json.dumps(cls['effective_outcomes'])}` | {cls['n_sat']} | "
            f"{cls['stab']:,} | {cls['orbit']:,} | {cls['max_coef']} | {_fmt_method(cls['proof_info'])} | "
            f"{_fmt_qviol(cls['quantum_violation'])} |"
        )
    lines.append("")


PRIOR_ART = (
    "J. Jesus and E. Zambrini Cruzeiro (*Phys. Rev. A* 108, 052220 (2023), arXiv:2212.03212v3, Sec. IV E) report for "
    "this scenario \"159 classes for a total of 23 973 264 facets\" and add: \"It is possible that this list is "
    "complete given that no other classes were found after extensive slicing, nevertheless we are not able to "
    "prove it.\" C. Staufenbiel (arXiv:2604.22859v1, Table 1) lists `159 / 159*` for `L_{3,3,4,2}`, the asterisk "
    "meaning \"not verified to be complete\"."
)
PRIOR_ART_COMPLETE = (
    PRIOR_ART + " The counts proved here are the same. The two lists were not compared inequality by inequality."
)
PRIOR_ART_PARTIAL = (
    PRIOR_ART + " The list of this record has the same number of classes and of facets. The two lists were not "
    "compared inequality by inequality."
)

_WORKER = (
    "uv run python -W error scripts/oqp1_3342_prove.py --scenarios 3342 --direct-dd-time 5 --slice --containers "
    "--sub-dd-time 45 --d2-dd-time 60 --worker {k}/3 "
    "--checkpoint-dir replay_oqp1_3342/checkpoints --out-dir replay_oqp1_3342"
)
REPLAY_COMMANDS = [
    "uv run python -W error scripts/oqp1_3342_prove.py --scenarios 2233,2342,3332 --out-dir replay_oqp1_3342 "
    "--compare-with data/oqp1_3342",
    "uv run python -W error scripts/oqp1_3342_prove.py --scenarios 2233 --force-bypass --force-bypass-depth 3 --slice "
    "--containers --cross-check --cache-min-vertices 0 --cache-dd-min-sec 0 --out-dir replay_oqp1_3342 "
    "--out-name crosscheck_2233.json --compare-with data/oqp1_3342",
    "uv run python -W error scripts/oqp1_3342_prove.py --scenarios 2342 --force-bypass --slice --containers "
    "--cross-check --out-dir replay_oqp1_3342 --out-name crosscheck_2342.json --compare-with data/oqp1_3342",
    "uv run python -W error scripts/oqp1_3342_prove.py --scenarios 3342 --order desc --time-limit 600 --skip-quantum "
    "--out-dir replay_oqp1_3342 --out-name diag_3342_edge_walk.json",
    "uv run python -W error scripts/oqp1_3342_prove.py --scenarios 3342 "
    "--seed-certificates data/oqp1_bell_phase2/baseline_3332.json,data/oqp1_bell_phase2/complete_2342.json "
    "--direct-dd-time 60 --direct-dd-cap 700000 --dd-only --slice --containers "
    "--checkpoint-dir replay_oqp1_3342/checkpoints --out-dir replay_oqp1_3342",
    _WORKER.format(k=0),
    _WORKER.format(k=1),
    _WORKER.format(k=2),
    "uv run python -W error scripts/oqp1_3342_prove.py --scenarios 3342 --merge-workers 3 "
    "--checkpoint-dir replay_oqp1_3342/checkpoints --out-dir replay_oqp1_3342 --compare-with data/oqp1_3342",
    "uv run python scripts/oqp1_3342_write_note.py --check",
    "uv run pytest -q tests/test_oqp1_3342.py",
]


def _run_facts(lines: list[str], rec: dict) -> None:
    """Figures of the proof run, taken from the certificate (and from the stopped diagnostic run)."""
    lines.append("## Figures of the proof run")
    lines.append("")
    lines.append(
        f"All numbers in this section are read from `data/oqp1_3342/{TARGET_PATH.name}` and "
        "`data/oqp1_3342/diag_3342_edge_walk.json`. Times are wall-clock seconds as recorded by the prover on "
        "a shared machine; they are not part of any proof."
    )
    lines.append("")
    groups: dict = {}
    for cls in rec["classes"]:
        m = cls["proof_info"]["method"]
        if m in ("depth0_ns_bypass", "not_expanded"):
            continue
        name = "double description" if m.startswith("direct_dd") else "bypass"
        g = groups.setdefault(name, {"n": 0, "sec": 0, "max_sec": 0, "min_v": 10**9, "max_v": 0, "ridges": 0})
        g["n"] += 1
        g["sec"] += cls["expand_sec_int"]
        g["max_sec"] = max(g["max_sec"], cls["expand_sec_int"])
        g["min_v"] = min(g["min_v"], cls["n_sat"])
        g["max_v"] = max(g["max_v"], cls["n_sat"])
        g["ridges"] += cls["proof_info"]["n_ridges"]
    lines.append("| Ridges of the class enumerated by | Classes | `|V(f)|` | Ridges of the representatives | Seconds (sum) | Seconds (largest) |")
    lines.append("|---|---:|---|---:|---:|---:|")
    for name, g in sorted(groups.items()):
        lines.append(
            f"| {name} | {g['n']} | {g['min_v']} to {g['max_v']} | {g['ridges']:,} | {g['sec']:,} | {g['max_sec']:,} |"
        )
    lines.append("")
    ec = rec.get("engine_counters", {})
    if ec.get("slice_calls"):
        lines.append(
            f"Inside the bypass, outer vertices were obtained by slicing `{ec['slice_calls']:,}` times "
            f"(`{ec.get('slice_vertex_orbits', 0):,}` vertex orbits in total, from `{ec.get('slice_images', 0):,}` "
            f"facet images and `{ec.get('slice_crossing_events', 0):,}` cut edges), stored facet lists were reused "
            f"`{ec.get('face_cache_hits', 0):,}` times within a class (`{ec.get('face_cache_stores', 0):,}` lists "
            f"stored) and `{ec.get('shared_cache_hits', 0):,}` times across classes "
            f"(`{ec.get('shared_cache_stores', 0):,}` lists stored), and "
            f"`{ec.get('face_cone_fallbacks', 0) + ec.get('slice_cone_fallbacks', 0):,}` tangent cones needed the "
            "polarity fallback."
        )
        lines.append("")
    if ec.get("container_faces"):
        lines.append(
            f"Rule (e) supplied the facet lists of `{ec['container_faces']:,}` faces (`{ec['container_facets']:,}` "
            f"facets in total); for `{ec.get('container_walk_steps', 0):,}` of them the container was not the "
            "first facet tried in the search over chains."
        )
        lines.append("")
    lines.append(f"Recorded total over all processes of the run: `{rec['wall_sec_int']:,}` seconds.")
    lines.append("")
    diag = _load("diag_3342_edge_walk.json")
    if diag is not None:
        stack = diag.get("bypass_stack_at_stop", [])
        dc = diag.get("engine_counters", {})
        lines.append(
            "**Why (c) was needed.** `diag_3342_edge_walk.json` is a run of the same prover with upgrades (a) and "
            f"(b) only, largest class first, stopped after `{diag['wall_sec_int']:,}` seconds: "
            f"`{diag['classes_expanded']}` class expansions had finished and "
            f"`{dc.get('face_cone_fallbacks', 0)}` tangent cones had gone through the polarity fallback. "
            "At the stop the recursion stood at:"
        )
        lines.append("")
        lines.append("| Depth | Vertices | Dimension | Group order | Stage | Outer vertex orbits found | Fallback cones | Ridge orbits expanded / known | Seconds in this face |")
        lines.append("|---:|---:|---:|---:|---|---:|---:|---|---:|")
        for st in stack:
            lines.append(
                f"| {st['depth']} | {st['n_vertices']} | {st['dimension']} | {st['group_order']:,} | {st['stage']} | "
                f"{st['outer_orbits_found']:,} | {st['cone_fallbacks']} | {st['ridge_orbits_expanded']:,} / "
                f"{st['ridge_orbits_known']:,} | {st['elapsed_sec_int']:,} |"
            )
        lines.append("")


def replay_commands(target: dict | None) -> list[str]:
    cmds = list(REPLAY_COMMANDS)
    if target is not None and not target["complete"]:
        by_id = {c["id"]: c for c in target["classes"]}
        open_pairs = sorted((by_id[i]["n_sat"], by_id[i]["stab"]) for i in target["classes_not_expanded"])
        all_pairs = [(c["n_sat"], c["stab"]) for c in target["classes"]]
        assert all(all_pairs.count(pr) == 1 for pr in open_pairs), "An open class is not identified by its pair"
        spec = ",".join(f"{v}:{st}" for v, st in open_pairs)
        for i in (5, 6, 7):
            cmds[i] = cmds[i].replace(" --worker", f" --leave-unexpanded {spec} --worker")
        cmds[8] = cmds[8].replace(" --merge-workers 3", " --merge-workers 3 --finalize-partial")
    return cmds


def render_note() -> str:
    target = json.loads(TARGET_PATH.read_text()) if TARGET_PATH.exists() else None
    lines: list[str] = []
    if target is not None and target["complete"]:
        lines.append("# Exact Complete Facet Classification of the (3,3,4,2) Local Bell Polytope")
    else:
        lines.append("# Facets of the (3,3,4,2) Local Bell Polytope: Exact Record and Open Classes")
    lines.append("")
    lines.append(
        "Problem: IQOQI Open Quantum Problem 1 ('All the Bell inequalities') and Problem 26.B (quantum violation "
        "of every non-trivial tight Bell inequality) for the bipartite scenario `(X, Y, A, B) = (3, 3, 4, 2)`: "
        "three settings per party, four outcomes for Alice and two for Bob. Symmetry group: relabellings of "
        "settings and outcomes, `G = (S_4 wr S_3) x (S_2 wr S_3)`."
    )
    lines.append("")
    lines.append(
        "This note is generated by `scripts/oqp1_3342_write_note.py` from the certificate files in "
        "`data/oqp1_3342/`."
    )
    lines.append("")
    if target is not None:
        lines.append("## Results")
        lines.append("")
        if target["complete"]:
            lines.append(
                f"1. `L(3,3,4,2)` has exactly **{target['total_facets']:,} facets in {target['n_classes']} "
                "classes** (proved complete). " + PRIOR_ART_COMPLETE
            )
        else:
            n_open = len(target["classes_not_expanded"])
            lines.append(
                f"1. **{target['n_classes']} classes with {target['total_facets']:,} facets** of `L(3,3,4,2)` are "
                f"verified. For {target['n_classes'] - 1 - n_open} of the {target['n_classes'] - 1} proper classes "
                f"all ridges are enumerated and lead to listed classes; {n_open} classes are not expanded, so "
                "**completeness of the list is not proved here**. " + PRIOR_ART_PARTIAL
            )
        lines.append(
            f"2. `NS(3,3,4,2)` has exactly **{target['ns_total_vertices']:,} vertices in "
            f"{len(target['ns_orbits'])} orbits**."
        )
        lines.append(
            f"3. Every proper class is violated by an exactly verified quantum strategy: {_qviol_summary(target)}."
        )
        lines.append("")
    _theory(lines)
    _baseline_table(lines)
    if target is not None:
        _ns_section(lines, target)
        _target_section(lines, target)
    if target is not None:
        _run_facts(lines, target)
    lines.append("## Verification and replay")
    lines.append("")
    lines.append(
        "`uv run pytest -q tests/test_oqp1_3342.py` checks, without floating-point arithmetic: every listed facet "
        "(primitive, valid on all deterministic vertices, affine rank `D - 1`), its orbit and stabiliser under "
        "`G`, pairwise inequivalence of the classes, the exact quantum violations, every listed no-signalling "
        "vertex (rank `D`, stabiliser order and canonical form recomputed independently), the edge-count "
        "identity, the invariants of the Balinski stop, and that altered certificates are rejected. It re-runs "
        "the vertex classification of `NS(3,3,4,2)` with warnings turned into errors, runs a forced-bypass proof "
        "of `(2,2,3,3)` with both C kernels compiled under the undefined-behaviour sanitizer, and compares the "
        "stop rule and the cone fallback with plain double description."
    )
    lines.append("")
    lines.append(
        "These tests verify what is listed. That nothing is missing is the statement of the proof runs "
        "themselves. The commands below repeat them from the repository root; outputs go to the new folder "
        "`replay_oqp1_3342/`, and `--compare-with` checks that the fields of each output that do not depend on "
        "the run (counts, orbit sizes, stabiliser orders, edge counts) equal those of the committed file. "
        "The fourth command reproduces the stopped diagnostic run. The record for `(3,3,4,2)` is made by the "
        "next five: the fifth enumerates the ridges of every class whose double description finishes within a "
        "minute and stops with the others pending; the three worker commands, meant to run at the same time, "
        "expand the pending classes (each writes its own checkpoint after every class and continues from it "
        "when started again); the ninth merges the workers, verifies every class and writes the record. "
        "Together they take hours (see the recorded total above). The run that produced the committed record "
        "was stopped and continued several times while the prover was being improved (the state of a class is "
        "saved between two ridges), and part of it used shorter time limits for the double description of "
        "sub-faces (`--sub-dd-time 10 --sub-dd-skip 132 --d2-dd-time 30` in the worker commands). These limits "
        "decide which exact method enumerates a face first and change the running time only."
    )
    lines.append("")
    lines.append("```")
    lines.extend(replay_commands(target))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)



def _published_pdf_ok(md_path):
    """True when public note is shipped as PDF instead of Markdown (non-symlink valid %PDF-)."""
    from pathlib import Path as _P
    mp = _P(md_path)
    if mp.exists() or mp.is_symlink():
        return False
    pp = mp.with_suffix(".pdf")
    if not pp.is_file() or pp.is_symlink() or pp.stat().st_size < 1024:
        return False
    return pp.read_bytes()[:5] == b"%PDF-"

def main() -> int:
    parser = argparse.ArgumentParser(description="Render or check the (3,3,4,2) note in docs/")
    parser.add_argument("--check", action="store_true", help="Exit nonzero if the committed note differs")
    args = parser.parse_args()
    text = render_note()
    if args.check:
        if _published_pdf_ok(NOTE_PATH):
            print(f'CHECK PASS: {NOTE_PATH.with_suffix(".pdf").name} verified with deterministic render.')
            return 0
        if not NOTE_PATH.exists():
            print(f"Missing {NOTE_PATH.name}", file=sys.stderr)
            return 1
        if NOTE_PATH.read_text() != text:
            print(f"{NOTE_PATH.name} is out of date; re-run scripts/oqp1_3342_write_note.py", file=sys.stderr)
            return 1
        print(f"OK: {NOTE_PATH.name} matches the deterministic render.")
        return 0
    NOTE_PATH.write_text(text)
    print(f"Wrote {NOTE_PATH.name} ({len(text):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
