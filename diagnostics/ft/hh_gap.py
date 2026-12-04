"""H . Id^k . H with the separated fresh pair: exact distance against memory."""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "verification")); sys.path.insert(0, str(Path(__file__).parent))
from cnot_diag import describe, distance
from test_cube_checks import Id, capture, seq

d, ks = int(sys.argv[1]), [int(k) for k in sys.argv[2:]]
g = min(d // 3, 4)
H = lambda m: m.Hadamard_dislocation_bothstrands(0, closure="arch", fresh_sep=g)
for k in ks:
    build = seq(Id(2), H, Id(k), H, Id(1))
    for b in ("X", "Z"):
        D = capture(d, d, 1, build, b, b)
        n, nodes = distance(D, (0,))
        dc, _ = distance(capture(d, d, 1, Id(11 + k), b, b), (0,))
        print(f"H.Id^{k}.H d={d} {b}->{b}: distance {n} (memory {dc}); minimal error {describe(D, nodes)}",
              flush=True)
