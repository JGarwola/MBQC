"""Noise sweep CLI for state injection + the 15-to-1 distillation chain —
the T-gate error-rate-into-distillation route (paper App. A.1 + circuit 31).

|A> (the T magic state) is non-Clifford and cannot run under
AerSimulator('stabilizer'). The verified route (magic_injection.py: the
(q*, logical) channel is the IDENTITY channel, so its error rate is
state-independent at the channel level): measure the injection channel's
logical error rate p_inj(sig_0) with CLIFFORD probe states (X/Y/Z
injections through the full noisy MWPM pipeline), then feed p_inj into
the EXACT 15-to-1 [[15,1,3]] distillation channel
(verification/distill_15to1.py: p -> ~35 p^3 per round, threshold
1/sqrt(35) ~ 0.169) to obtain the distilled T-state error per round.

The Y probe is the physically closest proxy for |A> (equatorial, the
same X-Z-plane rotation family: |A> = (|0> + e^{i pi/4}|1>)/sqrt2); the
distillation model twirls injection noise to Z-only, so the per-basis
rates are reported separately plus a conservative max.

Pattern per point:  inject_state(0, B); Id x L   (L = d//3 + 1)
vs a volume-matched plain memory control (X->X / Z->Z, Id x L).

Usage:
  python3 sweep_injection_distill.py --d 6 --p 0.03 0.06 0.08 0.10 \
      --shots 50 --rounds 2 --out-dir results/injection_sweep
Idempotent: per-(kind, d, sig) JSONs are skipped if present.
"""
# --- repo path setup (2026-07 reorganization) ----------------------------
import os as _os, sys as _sys
REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_os.path.join(REPO_ROOT, "visualization"),
           _os.path.join(REPO_ROOT, "sweeps"),
           _os.path.join(REPO_ROOT, "diagnostics"),
           _os.path.join(REPO_ROOT, "verification"),
           REPO_ROOT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --------------------------------------------------------------------------

import sys, types, os, json, io, contextlib, argparse, time
fake = types.ModuleType("quimb"); fake.measure = lambda *a, **k: None
sys.modules.setdefault("quimb", fake)
import numpy as np
import utils.build_3d_circuit as bd
import utils.MBQC_model_with_decoding as mbqc

# distill_15to1 enumerates 2^15 patterns + prints self-checks at import.
with contextlib.redirect_stdout(io.StringIO()):
    from distill_15to1 import distill


def model_inject(d, basis, layers):
    m = mbqc.MBQC_3D_cluster_state(d, d, 1)
    m.inject_state(0, basis)
    for _ in range(layers):
        m.Id(0)
    return m


def model_ctrl(d, layers):
    m = mbqc.MBQC_3D_cluster_state(d, d, 1)
    for _ in range(layers):
        m.Id(0)
    return m


def run_point(m, d, sig, outb, shots, noise_type, inb="X"):
    # injection models REQUIRE inb="X" (vacuum creation); the plain
    # memory controls use the matching input basis (X->X / Z->Z).
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = bd.run_error_corrected(
            s1=d, s2=d, N=1, MBQC_model=m,
            noise_variance=sig, noise_type=noise_type, shots=shots,
            input_logical_basis=inb, output_logical_basis=outb,
            verbose=False)
    errs = [r["logical_outcomes"][0]["error"] for r in res]
    return {
        "shots": len(errs),
        "successes": len(errs) - sum(errs),
        "fidelity": 1 - sum(errs) / len(errs),
        "p_inj": sum(errs) / len(errs),
        "warnings": buf.getvalue().count("could not be closed"),
        "elapsed_s": round(time.time() - t0, 1),
    }


def distill_chain(p_in, rounds):
    """Iterate the exact 15-to-1 channel from injected rate p_in."""
    chain, p = [], float(p_in)
    for rnd in range(1, rounds + 1):
        if not (0.0 < p < 1.0):
            chain.append({"round": rnd, "p_accept": 1.0 if p == 0 else 0.0,
                          "p_out": p, "raw_states": 15 ** rnd})
            continue
        p_acc, p = distill(p)
        chain.append({"round": rnd, "p_accept": p_acc, "p_out": p,
                      "raw_states": 15 ** rnd})
    return chain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, nargs="+", default=[6])
    ap.add_argument("--p", type=float, nargs="+",
                    default=[0.03, 0.06, 0.08, 0.10])
    ap.add_argument("--shots", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=2,
                    help="15-to-1 distillation rounds to chain")
    ap.add_argument("--noise-type", default="physical")
    ap.add_argument("--out-dir", default=os.path.join(
        REPO_ROOT, "results", "injection_sweep"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for d in args.d:
        layers = d // 3 + 1
        for sig in args.p:
            tag = f"d{d}_sig{sig:g}"
            fn = os.path.join(args.out_dir, f"inj_{tag}.json")
            if os.path.exists(fn):
                print(f"[skip] {fn}")
                continue
            point = {"d": d, "sig_0": sig, "layers": layers,
                     "noise_type": args.noise_type, "shots": args.shots,
                     "bases": {}, "controls": {}}
            for B, outb in (("X", "X"), ("Y", "Y"), ("Z", "Z")):
                r = run_point(model_inject(d, B, layers), d, sig, outb,
                              args.shots, args.noise_type)
                point["bases"][B] = r
                print(f"[inj {B}] d={d} sig={sig}: p_inj={r['p_inj']:.3f} "
                      f"({r['successes']}/{r['shots']}) warn={r['warnings']} "
                      f"{r['elapsed_s']}s")
            for inb_outb in ("X", "Z"):
                r = run_point(model_ctrl(d, layers), d, sig, inb_outb,
                              args.shots, args.noise_type, inb=inb_outb)
                point["controls"][f"{inb_outb}->{inb_outb}"] = r
                print(f"[ctrl {inb_outb}->{inb_outb}] d={d} sig={sig}: "
                      f"fid={r['fidelity']:.3f}")
            # distillation chains: per-basis + conservative max. The Y rate
            # is the |A> proxy; the distillation model assumes twirled
            # Z-only noise on the injected states.
            p_max = max(point["bases"][B]["p_inj"] for B in "XYZ")
            point["distill"] = {
                B: distill_chain(point["bases"][B]["p_inj"], args.rounds)
                for B in "XYZ"}
            point["distill"]["max"] = distill_chain(p_max, args.rounds)
            for B, p_in in (("Y", point["bases"]["Y"]["p_inj"]),
                            ("max", p_max)):
                desc = " -> ".join(f"{c['p_out']:.2e}"
                                   for c in point["distill"][B])
                print(f"[distill {B}] p_in={p_in:.3f}: {desc}")
            with open(fn, "w") as f:
                json.dump(point, f, indent=1)
            print(f"[saved] {fn}")


if __name__ == "__main__":
    main()
