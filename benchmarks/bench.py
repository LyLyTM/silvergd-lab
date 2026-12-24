"""Benchmark / census tables for silvergd-lab.

Run:  python3 -m benchmarks.bench
All comparisons are exact (Fraction / Q(sqrt2)); floats printed with '~'
are display approximations only.  Exact values whose numerator/denominator
explode (adaptive policies at larger T) are shown as float approximations;
the exact Fraction is still what the census compared.
"""
import time
from fractions import Fraction as F

from silvergdlab.core import (
    QSqrt2, census_worst, const_ratio, const_schedule, effective_exponent,
    oracle_grid_schedule, poly_factor, randomized_worst, run_fixed,
    run_policy, silver_schedule, sup_grid_1d, sup_ratio_sc,
)

GRID = [F(0), F(1, 4), F(1, 2), F(1)]


def approx(v):
    return v.to_float() if isinstance(v, QSqrt2) else float(v)


def short(v):
    s = str(v)
    return s if len(s) <= 44 else f"~{approx(v):.6g} (exact Fraction, {len(s)} chars)"


def table1_silver_structure():
    print("== 1. Silver schedule structure (exact in Q(sqrt2)) ==")
    for k in range(1, 6):
        s = silver_schedule(k)
        print(f"k={k} T={len(s):2d} max_step~{max(s).to_float():.4f} "
              f"p(1)={poly_factor(s, F(1))} ~{poly_factor(s, F(1)).to_float():.6f}")


def table2_sup_and_exponent():
    print("\n== 2. Worst 2*f(x_T), 1-D x0=1, lambda grid i/512: silver vs const h=1 ==")
    print("   (effective exponent = log2(err_T/err_next), float display only)")
    prev = {}
    for k in range(1, 6):
        T = 2 ** k - 1
        sv, slam = sup_grid_1d(silver_schedule(k), 512)
        cv, clam = sup_grid_1d(const_schedule(1, T), 512)
        se = effective_exponent(prev['s'], sv.to_float()) if 's' in prev else float('nan')
        ce = effective_exponent(prev['c'], float(cv)) if 'c' in prev else float('nan')
        print(f"T={T:2d} silver ~{sv.to_float():.6f} at lam={slam} exp~{se:.4f} | "
              f"const1 ~{float(cv):.6f} at lam={clam} exp~{ce:.4f}")
        prev = {'s': sv.to_float(), 'c': float(cv)}


def table3_census_coarse():
    print("\n== 3. Census worst f(x_T), d<=3, lambda in {0,1/4,1/2,1}, x0=(1,..) ==")
    for T, k in ((3, 2), (7, 3)):
        for name, fn in (
            ("silver", lambda l, k=k: run_fixed(l, [1] * len(l), silver_schedule(k))[1]),
            ("const1", lambda l, T=T: run_fixed(l, [1] * len(l), const_schedule(1, T))[1]),
            ("bb", lambda l, T=T: run_policy(l, [1] * len(l), T, "bb")[1]),
            ("linesearch", lambda l, T=T: run_policy(l, [1] * len(l), T, "linesearch")[1]),
            ("flip", lambda l, T=T: run_policy(l, [1] * len(l), T, "flip")[1]),
            ("gradratio", lambda l, T=T: run_policy(l, [1] * len(l), T, "gradratio")[1]),
        ):
            w, arg = census_worst(fn, GRID)
            print(f"T={T} {name:11s} worst={short(w)} at lambda={tuple(str(a) for a in arg)}")


def table4_adaptive_worst_instance():
    print("\n== 4. Adaptive policies on census-worst instance lambda=(1/4,1/2,1), larger T ==")
    lams = [F(1, 4), F(1, 2), F(1)]
    # linesearch exact Fractions explode doubly-exponentially in digit count
    # (T=7 census worst already has 3025 chars), so it is capped at T=8 here.
    for T, pols in ((8, ("bb", "linesearch", "flip")), (16, ("bb", "flip"))):
        for pol in pols:
            _, fv, steps = run_policy(lams, [1, 1, 1], T, pol)
            print(f"T={T} {pol:11s} f~{float(fv):.6g} steps~{[round(float(h), 3) for h in steps]}")


def table5_oracle():
    print("\n== 5. Oracle fixed schedule on discrete step grid vs silver (1-D grid sup) ==")
    v, steps, lam = oracle_grid_schedule(3, [F(1, 2), F(1), F(3, 2), F(2), F(5, 2), F(3)], 128)
    sv, slam = sup_grid_1d(silver_schedule(2), 128)
    print(f"T=3 oracle steps={tuple(str(s) for s in steps)} sup={v} ~{float(v):.6f} at lam={lam}")
    print(f"T=3 silver sup~{sv.to_float():.6f} at lam={slam}  (oracle/silver ~{float(v)/sv.to_float():.4f})")
    v, steps, lam = oracle_grid_schedule(7, [F(1), F(3, 2), F(2), F(3)], 32)
    sv, slam = sup_grid_1d(silver_schedule(3), 32)
    print(f"T=7 oracle steps={tuple(str(s) for s in steps)} sup~{float(v):.6f} at lam={lam}")
    print(f"T=7 silver sup~{sv.to_float():.6f} at lam={slam}  (oracle/silver ~{float(v)/sv.to_float():.4f})")


def table6_randomized():
    print("\n== 6. Pre-sampled randomised schedule, T=3, worst expected 2*f over lam=i/256 ==")
    A, B = const_schedule(1, 3), [F(3, 2), F(2), F(3, 2)]
    for w in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        v, lam = randomized_worst([A, B], [w, 1 - w], 256)
        print(f"P(const1)={w} worst E[2f]={short(v)} ~{float(v):.6f} at lam={lam}")


def table7_strongly_convex():
    print("\n== 7. Strongly convex lambda in [mu,1], T=15: worst f_T/f_0 ==")
    for mu in (F(1, 4), F(1, 16), F(1, 64)):
        cr = const_ratio(mu, 15)
        sv, slam = sup_ratio_sc(silver_schedule(4), mu)
        print(f"mu={mu} kappa={1/mu} optimal-const ratio={short(cr)} ~{float(cr):.6g} | "
              f"silver ratio~{sv.to_float():.6g} at lam={slam}")


def table8_1d_identification():
    print("\n== 8. 1-D identification: lambda=1/4, x0=1 ==")
    for pol, T in (("bb", 2), ("linesearch", 1), ("flip", 7), ("gradratio", 7)):
        x, fv, steps = run_policy([F(1, 4)], [F(1)], T, pol)
        print(f"{pol:11s} T={T} steps={[str(h) for h in steps]} x_T={x[0]} f={fv}")


def table9_product_identity():
    print("\n== 9. Product identity check: x_T = p(lambda) x_0 coordinate-wise (exact) ==")
    lams = [F(1, 4), F(1, 2), F(1)]
    x, fv = run_fixed(lams, [F(1), F(2), F(-1)], silver_schedule(3))
    ok = all(x[i] == poly_factor(silver_schedule(3), lams[i]) * [1, 2, -1][i]
             for i in range(3))
    print(f"silver T=7 identity holds exactly: {ok}; f(x_T)~{fv.to_float():.6g}")


if __name__ == "__main__":
    t0 = time.time()
    table1_silver_structure()
    table2_sup_and_exponent()
    table3_census_coarse()
    table4_adaptive_worst_instance()
    table5_oracle()
    table6_randomized()
    table7_strongly_convex()
    table8_1d_identification()
    table9_product_identity()
    print(f"\nTotal bench time: {time.time() - t0:.1f}s")
