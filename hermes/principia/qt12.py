"""Principia body-motion integrator: the order-12 Quinlan-Tremaine symmetric multistep method.

Principia integrates ephemerides (RSS: ``sol_numerics_blueprint.cfg``) with the
QUINLAN_TREMAINE_1990_ORDER_12 method at a fixed 10 min step (Quinlan, Tremaine 1990, AJ 100, 1694):

    q(n+1) = −Σ αⱼ q(n+1−12+j) + h² Σ βⱼ a(n+1−12+j),   j = 0…11,

with α, β symmetric. As in Principia (``integrators/symmetric_linear_multistep_integrator_body.hpp``,
coefficients from ``integrators/methods.hpp`` and ``cohen_hubbard_oesterwinter_body.hpp``, MIT license -
hermes/data/principia_rss/LICENSE_Principia.txt):

  * positions are kept in double precision (value + rounding error) and summed with compensation
    - without this the multistep method's round-off error grows with the number of steps faster
    than the method error,
  * velocity does not enter the equations; it is computed from the difference of the last two
    positions and the last 12 accelerations (Cohen, Hubbard, Oesterwinter 1973),
  * the first 12 steps are computed by the symplectic Runge-Kutta-Nystrom method of Blanes and Moan
    (2002, SRKN 14A, order 6) with step h/16.

The step sums follow Principia's order exactly (``Solve`` and
``ComputeVelocityUsingCohenHubbardOesterwinter``), with plain elementwise operations only (no BLAS,
no FMA), so the result does not depend on the CPU or the numpy build:

  * Σ −αⱼqⱼ: start from −α₀q₀, then subtract αⱼqⱼ and αⱼq₁₂₋ⱼ for j = 1…5 (pairs from both ends of
    the window) and α₆q₆, each as ``DoublePrecision − DoublePrecision`` ([MR22] algorithm 4, built on
    ``TwoDifference`` and ``QuickTwoSum``). The terms with αⱼ = 0 (j = 4…6) are skipped: subtracting
    an exact zero from a normalized pair gives the same pair (up to the sign of a zero error).
  * Σ βⱼaⱼ: β₀a₀, then + βⱼ(aⱼ + a₁₂₋ⱼ) for j = 1…5 and + β₆a₆, with the integer numerators; the
    increment is h·h·Σ/β_den (left to right) added by ``DoublePrecision::Increment``.
  * forces at the position value (``(origin + displacement).value``, i.e. the normalized value),
  * velocity: (Δq.value + Δq.error)/h with Δq = qₙ − qₙ₋₁ in double precision, plus
    (Σ cᵢaₙ₋ᵢ)·h/c_den with the sum from the newest step (i = 0…11), starting from zero.

Principia's own build may contract some of these products into FMAs; this order is the closest
one without FMA.
"""

from dataclasses import dataclass

import numpy as np

# The step sums are compiled with numba (qt12_fast, bit for bit the same as the Python code below, which stays
# as the fallback). Without numba (or when it cannot store the compiled code) the body table is several
# times slower to build.
try:
    from hermes.principia import qt12_fast
    QT12_FAST_ERROR = None
except Exception as e:
    qt12_fast = None
    QT12_FAST_ERROR = f"{type(e).__name__}: {e}"

ORDER = 12
STARTUP_DIVISOR = 16

_ALPHA_HALF = (1.0, -2.0, 2.0, -1.0, 0.0, 0.0, 0.0)
_BETA_HALF = (0.0, 90987349.0, -229596838.0, 812627169.0, -1628539944.0, 2714971338.0, -3041896548.0)
BETA_DEN = 53222400.0
ALPHA = np.array(_ALPHA_HALF + _ALPHA_HALF[-2::-1])     # α₀ … α₁₂
BETA = np.array(_BETA_HALF + _BETA_HALF[-2::-1])        # β₀ … β₁₂

# Velocity: v(n) = (q(n) − q(n−1))/h + h · Σ cᵢ a(n−i) / CHO_DEN, i = 0…11 (newest first).
CHO_NUM = np.array([92158447389.0, 301307140046.0, -554452444015.0, 1035372815340.0, -1505150506950.0,
                    1655690777412.0, -1363696062582.0, 828085590240.0, -360089099415.0, 106193749950.0,
                    -19043781851.0, 1569102436.0])
CHO_DEN = 435891456000.0

# Blanes, Moan 2002, SRKN 14A (ABA composition, b₀ = 0).
BM_A = np.array([0.037859319840611600, 0.10263563310243500, -0.025867888266558700, 0.31424140307144700,
                 -0.13014445951741500, 0.10641770036954300, -0.0087942431285105800, 0.2073050690568954,
                 -0.0087942431285105800, 0.10641770036954300, -0.13014445951741500, 0.31424140307144700,
                 -0.025867888266558700, 0.10263563310243500, 0.037859319840611600])
BM_B = np.array([0.0, 0.091719152624461650, 0.18398317000500600, -0.056534365832888270, 0.0049146887747128540,
                 0.14376112716835800, 0.32856769374680400, -0.19641146648645423, -0.19641146648645423,
                 0.32856769374680400, 0.14376112716835800, 0.0049146887747128540, -0.056534365832888270,
                 0.18398317000500600, 0.091719152624461650])
BM_C = np.concatenate([[0.0], np.cumsum(BM_A)[:-1]])    # stage times (fraction of a step)

# Nonzero αⱼ for j = 1…6 (the half window paired from both ends; α₀ = 1 starts the sum).
_ALPHA_PAIRS = tuple((j, ALPHA[j]) for j in range(1, ORDER // 2 + 1) if ALPHA[j] != 0.0)


def _two_difference(a, b):
    """Difference with exact rounding error (``TwoDifference``, [HLB07] algorithm 4): a − b = s + e."""
    s = a - b
    v = s - a
    return s, (a - (s - v)) - (b + v)


def _quick_two_sum(a, b):
    """``QuickTwoSum`` ([HLB07] algorithm 3, |a| ≥ |b|): a + b = s + e."""
    s = a + b
    return s, b - (s - a)


def _subtract(lv, le, rv, re):
    """Double-precision difference (lv, le) − (rv, re) ([MR22] algorithm 4, as Principia's
    ``operator-(DoublePrecision, DoublePrecision)``)."""
    s, se = _two_difference(lv, rv)
    t, te = _two_difference(le, re)
    v, ve = _quick_two_sum(s, se + t)
    return _quick_two_sum(v, te + ve)


def _increment(value, error, right):
    """Add to a double-precision number (Higham 4.2, like ``DoublePrecision::Increment``)."""
    y = error + right
    s = value + y
    return s, (value - s) + y


@dataclass
class History:
    """Last 12 steps (oldest first): positions (value, error), velocities, accelerations.
    Enough to continue integrating exactly as in a single run."""
    k: int                     # index of the newest step (0 = initial time)
    qv: np.ndarray             # (12, dim)
    qe: np.ndarray
    v: np.ndarray
    a: np.ndarray

    def copy(self):
        return History(self.k, self.qv.copy(), self.qe.copy(), self.v.copy(), self.a.copy())

    def row(self, k):
        """(q, v, a) of step k (must be in the history)."""
        i = k - (self.k - ORDER + 1)
        if not 0 <= i < ORDER:
            raise IndexError(k)
        return self.qv[i] + self.qe[i], self.v[i], self.a[i]


def startup(accel, q0, v0, h):
    """Steps 0…11 by the Blanes-Moan method, step h/16. accel(t, q) -> a, t [s] from the initial time."""
    q0 = np.asarray(q0, dtype=float)
    dim = len(q0)
    hs = h / STARTUP_DIVISOR
    qv, qe = q0.copy(), np.zeros(dim)
    vv, ve = np.asarray(v0, dtype=float).copy(), np.zeros(dim)
    rows = [(qv.copy(), qe.copy(), vv.copy(), accel(0.0, qv))]
    t = 0.0
    for n in range(1, (ORDER - 1) * STARTUP_DIVISOR + 1):
        dq = hs * BM_A[0] * vv
        dv = np.zeros(dim)
        for i in range(1, len(BM_A)):
            g = accel(t + BM_C[i] * hs, qv + dq)
            dv += hs * BM_B[i] * g
            dq += hs * BM_A[i] * (vv + dv)
        t = n * hs
        qv, qe = _increment(qv, qe, dq)
        vv, ve = _increment(vv, ve, dv)
        if n % STARTUP_DIVISOR == 0:
            rows.append((qv.copy(), qe.copy(), vv + ve, accel(t, qv)))
    return History(ORDER - 1, *(np.array(c) for c in zip(*rows)))


class Integrator:
    """QT12 from a 12-step history. accel(t, q) -> a, where t [s] = step index · h.
    fast=False: the Python step even when qt12_fast is available (tests)."""

    def __init__(self, accel, h, history, fast=True):
        self.accel = accel
        self.h = h
        dim = history.qv.shape[1]
        # Doubled ring buffer: row i is also stored at i + 12, so the window of the last 12 steps
        # is always a contiguous slice [p, p + 12) - no copying.
        self._buf = {n: np.empty((2 * ORDER, dim)) for n in ("qv", "qe", "v", "a")}
        for n in self._buf:
            src = getattr(history, n)
            self._buf[n][:ORDER] = src
            self._buf[n][ORDER:] = src
        self._p = 0
        self.k = history.k
        self._fast = qt12_fast if fast else None
        self._q = np.empty((3, dim))    # new position (value, error) and work array for qt12_fast.predict

    def _window(self, name):
        return self._buf[name][self._p:self._p + ORDER]

    def history(self):
        return History(self.k, *(self._window(n).copy() for n in ("qv", "qe", "v", "a")))

    def newest(self):
        """(q, v, a) of the newest step."""
        i = self._p + ORDER - 1
        return self._buf["qv"][i] + self._buf["qe"][i], self._buf["v"][i].copy(), self._buf["a"][i].copy()

    def step(self):
        if self._fast is not None:
            b, p, h, qv, qe = self._buf, self._p, self.h, self._q[0], self._q[1]
            self._fast.predict(b["qv"], b["qe"], b["a"], p, h, ALPHA, BETA, BETA_DEN, qv, qe, self._q[2])
            a = self.accel((self.k + 1) * h, qv)
            self._fast.finish(b["qv"], b["qe"], b["v"], b["a"], p, h, CHO_NUM, CHO_DEN, qv, qe, a)
            self._p = (p + 1) % ORDER
            self.k += 1
            return
        h = self.h
        wv, we, wa = self._window("qv"), self._window("qe"), self._window("a")
        # −Σ αⱼ qⱼ in double precision, pairs j, 12 − j from both ends (αⱼ = ±1, ±2: exact products).
        sv, se = -wv[0], -we[0]
        for j, alpha in _ALPHA_PAIRS:
            for i in ((j,) if j == ORDER // 2 else (j, ORDER - j)):
                sv, se = _subtract(sv, se, alpha * wv[i], alpha * we[i])
        acc = BETA[0] * wa[0]
        for j in range(1, ORDER // 2):
            acc = acc + BETA[j] * (wa[j] + wa[ORDER - j])
        acc = acc + BETA[ORDER // 2] * wa[ORDER // 2]
        qv, qe = _increment(sv, se, h * h * acc / BETA_DEN)
        a = self.accel((self.k + 1) * h, qv)
        i_prev = self._p + ORDER - 1
        dv, de = _subtract(qv, qe, self._buf["qv"][i_prev], self._buf["qe"][i_prev])
        # The new step replaces the oldest (row p and its copy p + 12).
        p = self._p
        for n, x in (("qv", qv), ("qe", qe), ("a", a)):
            self._buf[n][p] = x
            self._buf[n][p + ORDER] = x
        self._p = (p + 1) % ORDER
        # Cohen-Hubbard-Oesterwinter, newest acceleration first (rows p + 12, p + 11, ...).
        buf_a = self._buf["a"]
        acc = np.zeros_like(a)
        for i in range(ORDER):
            acc = acc + CHO_NUM[i] * buf_a[p + ORDER - i]
        v = (dv + de) / h + acc * h / CHO_DEN
        self._buf["v"][p] = v
        self._buf["v"][p + ORDER] = v
        self.k += 1


def hermite(t, h, q0, v0, a0, q1, v1, a1):
    """Degree-5 Hermite interpolation between steps (t ∈ [0, h] from the first) -> (q, v)."""
    s = t / h
    s2, s3 = s * s, s * s * s
    s4, s5 = s3 * s, s3 * s2
    h0, h3 = 1 - 10 * s3 + 15 * s4 - 6 * s5, 10 * s3 - 15 * s4 + 6 * s5
    h1 = s - 6 * s3 + 8 * s4 - 3 * s5
    h4 = -4 * s3 + 7 * s4 - 3 * s5
    h2 = 0.5 * (s2 - 3 * s3 + 3 * s4 - s5)
    h5 = 0.5 * (s3 - 2 * s4 + s5)
    d0, d3 = -30 * s2 + 60 * s3 - 30 * s4, 30 * s2 - 60 * s3 + 30 * s4
    d1 = 1 - 18 * s2 + 32 * s3 - 15 * s4
    d4 = -12 * s2 + 28 * s3 - 15 * s4
    d2 = 0.5 * (2 * s - 9 * s2 + 12 * s3 - 5 * s4)
    d5 = 0.5 * (3 * s2 - 8 * s3 + 5 * s4)
    q = h0 * q0 + h1 * h * v0 + h2 * h * h * a0 + h3 * q1 + h4 * h * v1 + h5 * h * h * a1
    v = (d0 * q0 + d3 * q1) / h + d1 * v0 + d4 * v1 + (d2 * a0 + d5 * a1) * h
    return q, v
