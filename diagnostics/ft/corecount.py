"""Distance-1 points per dislocation readout: observable nodes in no check."""
import sys
REPO = __import__("pathlib").Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "verification"))
from collections import Counter
import numpy as np
from test_cube_checks import capture, bothstrands
for kind, inb, outb in (("H", "Z", "X"), ("H", "X", "Z"), ("HH", "X", "X")):
    for d in (6, 9, 12):
        D = capture(d, d, 1, bothstrands(2 if kind == "HH" else 1), inb, outb)
        colw = np.asarray(D["H"].sum(axis=0)).ravel()
        out, _, bulk, _ = D["readouts"][0][0]
        obs = [v for v, k in Counter(list(out) + list(bulk)).items() if k % 2]
        n1 = sum(1 for v in obs if colw[v] == 0)
        print(f"{kind} {inb}->{outb} d={d}: s_intra={d//3} unchecked observable qubits={n1}", flush=True)
