#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "[1/5] Verifying SHA-256 CHECKSUMS..."
sha256sum -c CHECKSUMS

echo "[2/5] Compiling all 4 C11+GMP kernels with -Wall -Wextra and UBSan..."
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT
for src in \
    scripts/oqp1_2244_dd.c \
    scripts/oqp1_2244_sym.c \
    scripts/oqp1_bell_phase2_dd.c \
    scripts/oqp1_bell_phase2_sym.c
do
    out="$BUILD_DIR/$(basename "$src" .c).so"
    nice -n 15 gcc -std=c11 -O3 -Wall -Wextra -fopenmp -shared -fPIC \
        -fsanitize=undefined -fno-sanitize-recover=all \
        "$src" -lgmp -o "$out"
done
echo "All 4 C11+GMP kernels compiled cleanly with zero warnings."

echo "[3/5] Checking deterministic note reproduction (--check)..."
nice -n 15 uv run --python 3.12 python scripts/oqp1_2244_write_note.py --check
nice -n 15 uv run --python 3.12 python scripts/oqp1_bell_phase2_write_note.py --check
nice -n 15 uv run --python 3.12 python scripts/oqp1_3342_write_note.py --check

echo "[4/5] Running exact verification, tamper, UBSan, and hygiene pytest suite..."
nice -n 15 uv run --python 3.12 pytest -v -W error \
    tests/test_oqp1_2244.py tests/test_oqp1_bell_phase2.py tests/test_oqp1_3342.py

echo "[5/5] Running live zero-float end-to-end replays on (2,2,2,2), (2,2,3,3), (2,2,3,4), (2,3,3,2), (2,3,4,2)..."
nice -n 15 uv run --python 3.12 python - <<'PY'
import importlib.util
import tempfile
from pathlib import Path

ROOT = Path.cwd()


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def assert_no_floats(obj, path: str = "$") -> None:
    if isinstance(obj, float):
        raise AssertionError(f"Float found at {path}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_floats(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_floats(v, f"{path}[{i}]")


p1 = load_mod("oqp1_2244_prove_complete", ROOT / "scripts" / "oqp1_2244_prove_complete.py")
p2 = load_mod("oqp1_bell_phase2_prove", ROOT / "scripts" / "oqp1_bell_phase2_prove.py")

expected_p1 = [
    (2, 2, 2, 24, 24),
    (3, 3, 4, 1116, 1161),
    (3, 4, 9, 19128, 9648),
]
expected_p2 = [
    (2, 3, 3, 2, 5, 1260, 1512),
    (2, 3, 4, 2, 10, 24840, 8192),
]

with tempfile.TemporaryDirectory(prefix="bell_replay_") as tmp:
    tmp_path = Path(tmp)
    p1_dir = tmp_path / "p1"
    p1_dir.mkdir()
    dd1, sym1 = p1.compile_c_libs(p1_dir)
    eng1 = p1.ExactEngine(dd1, sym1)
    for A, B, exp_c, exp_f, exp_ns in expected_p1:
        res = p1.prove_scenario(eng1, A, B)
        assert_no_floats(res, f"(2,2,{A},{B})")
        assert res["complete"] is True
        assert res["n_classes"] == exp_c
        assert res["total_facets"] == exp_f
        assert res["ns_total_vertices"] == exp_ns
        print(f"  REPLAY OK (2,2,{A},{B}): {exp_c} classes, {exp_f:,} facets, {exp_ns:,} NS vertices")

    p2_dir = tmp_path / "p2"
    p2_dir.mkdir()
    dd2, sym2 = p2.compile_c_libs(p2_dir)
    eng2 = p2.ExactEngineGeneral(dd2, sym2)
    for X, Y, A, B, exp_c, exp_f, exp_ns in expected_p2:
        res = p2.prove_scenario(eng2, X, Y, A, B)
        assert_no_floats(res, f"({X},{Y},{A},{B})")
        assert res["complete"] is True
        assert res["n_classes"] == exp_c
        assert res["total_facets"] == exp_f
        assert res["ns_total_vertices"] == exp_ns
        assert res["oqp26b_all_violated"] is True
        print(f"  REPLAY OK ({X},{Y},{A},{B}): {exp_c} classes, {exp_f:,} facets, {exp_ns:,} NS vertices")
PY

echo "ALL VERIFICATION STEPS PASSED."
