"""Silver-rate gradient descent lab: exact arithmetic census.

Model (self-defined in this lab, see README): diagonal quadratic
    f(x) = 1/2 * sum_i lambda_i * x_i^2,   lambda_i in [0, 1]  (1-smooth),
gradient descent with a single scalar step h_t shared by all coordinates:
    x <- x - h_t * grad f(x).

Exactness policy:
  * Rational quantities are fractions.Fraction.
  * Silver-schedule steps live in Q(sqrt(2)) and are represented exactly
    as a + b*sqrt(2) with Fraction a, b (class QSqrt2).  Comparisons are
    exact (sign of a + b*sqrt(2) decided by comparing a^2 with 2*b^2).
  * float is used ONLY for display approximations and for the effective
    exponent log2(err_T / err_2T), never to decide an inequality.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

F = Fraction


class QSqrt2:
    """Exact element a + b*sqrt(2) of Q(sqrt(2)), a and b Fractions."""

    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a = F(a)
        self.b = F(b)

    # -- arithmetic -----------------------------------------------------
    def __add__(self, other):
        other = _as_q(other)
        return QSqrt2(self.a + other.a, self.b + other.b)

    __radd__ = __add__

    def __sub__(self, other):
        other = _as_q(other)
        return QSqrt2(self.a - other.a, self.b - other.b)

    def __rsub__(self, other):
        return _as_q(other) - self

    def __neg__(self):
        return QSqrt2(-self.a, -self.b)

    def __mul__(self, other):
        other = _as_q(other)
        return QSqrt2(self.a * other.a + 2 * self.b * other.b,
                      self.a * other.b + self.b * other.a)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _as_q(other)
        den = other.a * other.a - 2 * other.b * other.b
        if den == 0:
            raise ZeroDivisionError("division by zero in Q(sqrt(2))")
        num = self * QSqrt2(other.a, -other.b)
        return QSqrt2(num.a / den, num.b / den)

    def __pow__(self, n):
        if n < 0:
            return QSqrt2(1) / (self ** (-n))
        out = QSqrt2(1)
        for _ in range(n):
            out = out * self
        return out

    # -- exact order ----------------------------------------------------
    def sign(self):
        """Exact sign of a + b*sqrt(2) in {-1, 0, 1}."""
        a, b = self.a, self.b
        if b == 0:
            return (a > 0) - (a < 0)
        if a == 0:
            return (b > 0) - (b < 0)
        if (a > 0) == (b > 0):
            return 1 if a > 0 else -1
        # opposite signs: compare |a| with |b|*sqrt(2) via squares
        cmp_sq = a * a - 2 * b * b
        if cmp_sq == 0:
            return 0
        if a > 0:  # a - |b|sqrt2
            return 1 if cmp_sq > 0 else -1
        return -1 if cmp_sq > 0 else 1

    def __eq__(self, other):
        other = _as_q(other)
        return self.a == other.a and self.b == other.b

    def __lt__(self, other):
        return (self - _as_q(other)).sign() < 0

    def __le__(self, other):
        return (self - _as_q(other)).sign() <= 0

    def __gt__(self, other):
        return (self - _as_q(other)).sign() > 0

    def __ge__(self, other):
        return (self - _as_q(other)).sign() >= 0

    def __hash__(self):
        return hash((self.a, self.b))

    def to_float(self):
        return float(self.a) + float(self.b) * math.sqrt(2.0)

    def __repr__(self):
        return f"({self.a} + {self.b}*sqrt2)"


def _as_q(v):
    if isinstance(v, QSqrt2):
        return v
    return QSqrt2(v)


SQRT2 = QSqrt2(0, 1)
RHO = QSqrt2(1, 1)  # 1 + sqrt(2), the silver ratio


# ----------------------------------------------------------------------
# Schedules
# ----------------------------------------------------------------------
def silver_schedule(k):
    """Silver stepsize schedule of length 2^k - 1 (exact, in Q(sqrt2)).

    Recursive definition used in this lab (standard silver schedule):
        pi_1     = [sqrt(2)]
        pi_{k+1} = pi_k ++ [1 + rho^(k-1)] ++ pi_k,   rho = 1 + sqrt(2).
    So pi_2 = [sqrt2, 2, sqrt2], pi_3 has middle step 2 + sqrt2, etc.
    The schedule is a palindrome and its largest step is the middle one.
    """
    if k < 1:
        raise ValueError("k >= 1")
    if k == 1:
        return [SQRT2]
    prev = silver_schedule(k - 1)
    middle = QSqrt2(1) + RHO ** (k - 2)
    return prev + [middle] + prev


def const_schedule(h, T):
    return [F(h)] * T


# ----------------------------------------------------------------------
# Quadratic model
# ----------------------------------------------------------------------
def f_value(lams, x):
    """f(x) = 1/2 sum lambda_i x_i^2.  Exact for Fraction/QSqrt2 inputs."""
    total = F(0)
    for lam, xi in zip(lams, x):
        total = total + F(lam) * xi * xi
    return total / 2


def poly_factor(steps, lam):
    """p(lambda) = prod_t (1 - h_t * lambda): x_T = p(lambda) * x_0 in 1-D,
    and coordinate-wise for diagonal quadratics under a fixed schedule."""
    out = QSqrt2(1) if any(isinstance(h, QSqrt2) for h in steps) else F(1)
    for h in steps:
        out = out * (1 - h * F(lam)) if isinstance(out, QSqrt2) else out * (1 - F(h) * F(lam))
    return out


def run_fixed(lams, x0, steps):
    """GD with a predetermined scalar schedule. Returns (x_T, f(x_T))."""
    x = list(x0)
    for h in steps:
        x = [xi - h * F(lam) * xi for lam, xi in zip(lams, x)]
    return x, f_value(lams, x)


# ----------------------------------------------------------------------
# Adaptive policies (self-defined; one gradient oracle call per round,
# except 'linesearch' which additionally uses exact function values --
# modelled as extra function evaluations, see README)
# ----------------------------------------------------------------------
def _clip(h, lo, hi):
    return min(hi, max(lo, h))


def run_policy(lams, x0, T, policy, h0=F(1)):
    """Adaptive GD. Returns (x_T, f(x_T), steps_used) with exact Fractions.

    Policies:
      'bb'         Barzilai-Borwein secant step h = <s,s>/<s,y> from the
                   previous iterate/gradient pair, clipped to [1/2, 8];
                   first step h0.
      'linesearch' exact line search h = <g,g>/<g, Lambda g> each round
                   (uses function-value information along the ray).
      'flip'       h <- h/2 if any coordinate changed sign last step,
                   else h <- min(4, 3h/2); first step h0.
      'gradratio'  h <- clip(h * ||g_prev||^2/||g||^2, 1/4, 8); first h0.
    """
    lams = [F(l) for l in lams]
    x = [F(v) for v in x0]
    h = F(h0)
    steps = []
    prev_x = prev_g = None
    for _ in range(T):
        g = [lam * xi for lam, xi in zip(lams, x)]
        if policy == "bb" and prev_x is not None:
            s = [a - b for a, b in zip(x, prev_x)]
            y = [a - b for a, b in zip(g, prev_g)]
            sy = sum((a * b for a, b in zip(s, y)), F(0))
            ss = sum((a * a for a in s), F(0))
            if sy > 0:
                h = _clip(ss / sy, F(1, 2), F(8))
        elif policy == "linesearch":
            den = sum((lam * gi * gi for lam, gi in zip(lams, g)), F(0))
            num = sum((gi * gi for gi in g), F(0))
            if den > 0:
                h = num / den
        elif policy == "gradratio" and prev_g is not None:
            num = sum((a * a for a in prev_g), F(0))
            den = sum((a * a for a in g), F(0))
            if den > 0:
                h = _clip(h * num / den, F(1, 4), F(8))
        prev_x, prev_g = x[:], g[:]
        x_new = [xi - h * gi for xi, gi in zip(x, g)]
        steps.append(h)
        if policy == "flip":
            flipped = any(xi * xn < 0 for xi, xn in zip(x, x_new))
            h = h / 2 if flipped else min(F(4), h * F(3, 2))
        x = x_new
    return x, f_value(lams, x), steps


# ----------------------------------------------------------------------
# Census / worst case over finite grids (exact)
# ----------------------------------------------------------------------
def census_worst(value_fn, lam_grid, dims=(1, 2, 3)):
    """Worst f(x_T) over lambda in lam_grid^d, x0 = (1, ..., 1), d in dims.
    value_fn(lams) must return an exactly comparable value (Fraction or
    QSqrt2, homogeneous across the census). Returns (worst, argmax_lams)."""
    worst, arg = None, None
    for d in dims:
        for lams in itertools.product(lam_grid, repeat=d):
            v = value_fn(list(lams))
            if worst is None or v > worst:
                worst, arg = v, lams
    return worst, arg


def sup_grid_1d(steps, den):
    """max over lambda = i/den, i=0..den, of lambda * p(lambda)^2
    (= 2 * f(x_T) for 1-D, x0 = 1). Exact. Returns (value, lambda)."""
    worst, arg = None, None
    for i in range(den + 1):
        lam = F(i, den)
        p = poly_factor(steps, lam)
        v = lam * p * p
        if worst is None or v > worst:
            worst, arg = v, lam
    return worst, arg


def oracle_grid_schedule(T, step_grid, den):
    """Fixed schedule minimising sup_grid_1d over step_grid^T (census
    oracle on a discrete step grid; exact comparisons).
    Returns (best_value, best_steps_tuple, best_lambda)."""
    best = None
    for steps in itertools.product(step_grid, repeat=T):
        v, lam = sup_grid_1d(list(steps), den)
        if best is None or v < best[0]:
            best = (v, steps, lam)
    return best


def randomized_worst(schedules, weights, den):
    """Pre-sampled randomised schedule: pick schedule j with probability
    weights[j] BEFORE seeing the instance. Exact expected 2*f(x_T) in 1-D
    (x0=1), worst over lambda = i/den. Returns (worst_expectation, lambda).
    All schedules/weights rational -> expectation is a Fraction."""
    if sum(weights) != 1:
        raise ValueError("weights must sum to 1")
    worst, arg = None, None
    for i in range(den + 1):
        lam = F(i, den)
        exp = sum((w * lam * poly_factor(s, lam) ** 2
                   for s, w in zip(schedules, weights)), F(0))
        if worst is None or exp > worst:
            worst, arg = exp, lam
    return worst, arg


# ----------------------------------------------------------------------
# Strongly convex helpers
# ----------------------------------------------------------------------
def optimal_const_step(mu):
    """Optimal constant step for lambda in [mu, 1]: h* = 2/(1+mu)."""
    return F(2) / (1 + F(mu))


def const_ratio(mu, T):
    """Worst f(x_T)/f(x_0) for the optimal constant step, lambda in [mu,1]:
    ((1-mu)/(1+mu))^(2T), attained at both endpoints. Exact Fraction."""
    mu = F(mu)
    return ((1 - mu) / (1 + mu)) ** (2 * T)


def effective_exponent(err_coarse, err_fine):
    """log2(err_coarse/err_fine): display-only float."""
    return math.log2(float(err_coarse) / float(err_fine))


def sup_ratio_sc(steps, mu, den=256):
    """Worst f(x_T)/f(x_0) = p(lambda)^2 over the grid
    lambda = mu + i*(1-mu)/den, i=0..den (strongly convex census).
    Exact; returns (value, lambda)."""
    mu = F(mu)
    worst, arg = None, None
    for i in range(den + 1):
        lam = mu + F(i, den) * (1 - mu)
        p = poly_factor(steps, lam)
        v = p * p
        if worst is None or v > worst:
            worst, arg = v, lam
    return worst, arg
