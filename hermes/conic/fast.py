"""Objective function of the conic model (Mga1dsm.total_dv) compiled with numba.

The optimizer calls the objective function millions of times, and in Python most of the time was
spent on the calls themselves and on ephemeris interpolation, not on the orbital computations.
Here the whole objective function (ephemerides, free flight, Lambert, flybys) is a single piece of
compiled code.

Algorithms ported from kep3/pykep 3 (Dario Izzo, ESA; MPL-2.0, https://github.com/esa/pykep):
``lambert_problem`` (Izzo 2015, Householder iterations), ``propagate_lagrangian``,
``fb_vout`` and ``fb_dv``. Kepler's equation is solved by the same variant of Newton's method as
``boost::math::tools::newton_raphson_iterate``. Results agree with pykep up to rounding errors
(tests/test_conic_fast.py).

When pykep would raise an exception (e.g. the Lambert arc plane has no angular-momentum component,
Kepler's equation fails to converge) or the instant falls outside the ephemeris table, ``total_dv`` returns
NaN and Mga1dsm computes that point with ``Mga1dsm.trajectory``. Every body is queried from its table
(``EphemerisTable``), so a body without one makes the model use ``Mga1dsm.trajectory`` throughout.

The functions are stored in numba's cache (``cache=True``), so the island processes do not
compile them again.
"""

import math

import numpy as np
from numba import njit

import pykep as pk

MU_SUN = pk.MU_SUN
DAY2SEC = pk.DAY2SEC
PI = math.pi
_FACTOR = 2.0 ** -52          # ldexp(1, 1 - digits), digits = 53 (boost)
_BIG = 1.7976931348623157e308

TARGET_ORBIT, TARGET_RENDEZVOUS, TARGET_FLYBY, TARGET_SUN_ORBIT = 0, 1, 2, 3


# --- 3D vectors as tuples --------------------------------------------------

@njit(cache=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@njit(cache=True)
def _dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# --- Kepler's equation --------------------------------------------------------

@njit(cache=True)
def _kepler(mode, x, p0, p1, p2, p3, p4):
    """(f, f') of Kepler's equation: 1 - in ΔE (kepDE: ΔM, σ₀, √a, a, R), 2 - in ΔH (kepDH: ΔN, σ₀, √-a, a, R)."""
    if mode == 1:
        return (-p0 + x + p1 / p2 * (1 - math.cos(x)) - (1 - p4 / p3) * math.sin(x),
                1 + p1 / p2 * math.sin(x) - (1 - p4 / p3) * math.cos(x))
    return (-p0 - x + p1 / p2 * (math.cosh(x) - 1) + (1 - p4 / p3) * math.sinh(x),
            -1. + p1 / p2 * math.sinh(x) + (1 - p4 / p3) * math.cosh(x))


@njit(cache=True)
def _newton(mode, guess, lo, hi, p0, p1, p2, p3, p4):
    """boost::math::tools::newton_raphson_iterate (digits 53, max_iter 100) -> (x, ok).
    ok = False where pykep raises an exception."""
    result = guess
    delta = delta1 = delta2 = _BIG
    max_range_f = min_range_f = 0.0
    count = 100
    while True:
        delta2 = delta1
        delta1 = delta
        f0, f1 = _kepler(mode, result, p0, p1, p2, p3, p4)
        count -= 1
        if f0 == 0:
            break
        if f1 == 0:
            return result, False
        delta = f0 / f1
        if abs(delta * 2) > abs(delta2):
            shift = (result - lo) / 2 if delta > 0 else (result - hi) / 2
            if result != 0 and abs(shift) > abs(result):
                delta = math.copysign(abs(result), delta)
            else:
                delta = shift
            delta1 = 3 * delta
            delta2 = 3 * delta
        guess = result
        result -= delta
        if result <= lo:
            delta = 0.5 * (guess - lo)
            result = guess - delta
            if result in (lo, hi):
                break
        elif result >= hi:
            delta = 0.5 * (guess - hi)
            result = guess - delta
            if result in (lo, hi):
                break
        if delta > 0:
            hi = guess
            max_range_f = f0
        else:
            lo = guess
            min_range_f = f0
        if max_range_f * min_range_f > 0:
            return result, False
        if not (count > 0 and abs(result * _FACTOR) < abs(delta)):
            break
    return result, count > 0


# --- propagate_lagrangian ------------------------------------------------------

@njit(cache=True)
def propagate_lagrangian(r0, v0, tof, mu):
    """pk.propagate_lagrangian([r0, v0], tof, mu) -> (r, v, ok)."""
    R0 = math.sqrt(_dot(r0, r0))
    V02 = _dot(v0, v0)
    energy = V02 / 2 - mu / R0
    a = -mu / 2.0 / energy
    sigma0 = _dot(r0, v0) / math.sqrt(mu)
    if a > 0:
        sqrta = math.sqrt(a)
        DM = math.sqrt(mu / a ** 3) * tof
        sinDM = math.sin(DM)
        cosDM = math.cos(DM)
        DM_cropped = math.atan2(sinDM, cosDM)
        if DM_cropped < 0:
            DM_cropped += 2 * PI
        s0 = sigma0 / sqrta
        c0 = 1 - R0 / a
        IG = (DM_cropped + c0 * sinDM - s0 * (1 - cosDM)
              + (c0 * cosDM - s0 * sinDM) * (c0 * sinDM + s0 * cosDM - s0)
              + 0.5 * (c0 * sinDM + s0 * cosDM - s0)
              * (2 * (c0 * cosDM - s0 * sinDM) ** 2
                 - (c0 * sinDM + s0 * cosDM - s0) * (c0 * sinDM + s0 * cosDM)))
        DE, ok = _newton(1, IG, IG - PI, IG + PI, DM_cropped, sigma0, sqrta, a, R0)
        Rf = a + (R0 - a) * math.cos(DE) + sigma0 * sqrta * math.sin(DE)
        F = 1 - a / R0 * (1 - math.cos(DE))
        G = a * sigma0 / math.sqrt(mu) * (1 - math.cos(DE)) + R0 * math.sqrt(a / mu) * math.sin(DE)
        Ft = -math.sqrt(mu * a) / (Rf * R0) * math.sin(DE)
        Gt = 1 - a / Rf * (1 - math.cos(DE))
    else:
        sqrta = math.sqrt(-a)
        DN = math.sqrt(-mu / a / a / a) * tof
        IG = 1. if tof > 0. else -1.
        DH, ok = _newton(2, IG, IG - 50, IG + 50, DN, sigma0, sqrta, a, R0)
        Rf = a + (R0 - a) * math.cosh(DH) + sigma0 * sqrta * math.sinh(DH)
        F = 1. - a / R0 * (1. - math.cosh(DH))
        G = a * sigma0 / math.sqrt(mu) * (1. - math.cosh(DH)) + R0 * math.sqrt(-a / mu) * math.sinh(DH)
        Ft = -math.sqrt(-mu * a) / (Rf * R0) * math.sinh(DH)
        Gt = 1. - a / Rf * (1. - math.cosh(DH))
    r = (F * r0[0] + G * v0[0], F * r0[1] + G * v0[1], F * r0[2] + G * v0[2])
    v = (Ft * r0[0] + Gt * v0[0], Ft * r0[1] + Gt * v0[1], Ft * r0[2] + Gt * v0[2])
    return r, v, ok


# --- lambert_problem (Izzo) ------------------------------------------------------

@njit(cache=True)
def _hypergeometric_f(z, tol):
    Sj = 1.0
    Cj = 1.0
    err = 1.0
    j = 0
    while err > tol:
        Cj1 = Cj * (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1)
        Sj = Sj + Cj1
        err = abs(Cj1)
        Cj = Cj1
        j += 1
    return Sj


@njit(cache=True)
def _x2tof2(lam, x, N):
    a = 1.0 / (1.0 - x * x)
    if a > 0:
        alfa = 2.0 * math.acos(x)
        beta = 2.0 * math.asin(math.sqrt(lam * lam / a))
        if lam < 0.0:
            beta = -beta
        return a * math.sqrt(a) * ((alfa - math.sin(alfa)) - (beta - math.sin(beta)) + 2.0 * PI * N) / 2.0
    alfa = 2.0 * math.acosh(x)
    beta = 2.0 * math.asinh(math.sqrt(-lam * lam / a))
    if lam < 0.0:
        beta = -beta
    return -a * math.sqrt(-a) * ((beta - math.sinh(beta)) - (alfa - math.sinh(alfa))) / 2.0


@njit(cache=True)
def _x2tof(lam, x, N):
    dist = abs(x - 1)
    if 0.01 < dist < 0.2:           # Lagrange
        return _x2tof2(lam, x, N)
    K = lam * lam
    E = x * x - 1.0
    rho = abs(E)
    z = math.sqrt(1 + K * E)
    if dist < 0.01:                 # Battin series
        eta = z - lam * x
        S1 = 0.5 * (1.0 - lam - x * eta)
        Q = 4.0 / 3.0 * _hypergeometric_f(S1, 1e-11)
        return (eta * eta * eta * Q + 4.0 * lam * eta) / 2.0 + N * PI / rho ** 1.5
    y = math.sqrt(rho)              # Lancaster
    g = x * z - lam * E
    if E < 0:
        d = N * PI + math.acos(g)
    else:
        d = math.log(y * (z - lam * x) + g)
    return (x - lam * z - d / y) / E


@njit(cache=True)
def _dtdx(lam, x, T):
    l2 = lam * lam
    l3 = l2 * lam
    umx2 = 1.0 - x * x
    y = math.sqrt(1.0 - l2 * umx2)
    y2 = y * y
    y3 = y2 * y
    DT = 1.0 / umx2 * (3.0 * T * x - 2.0 + 2.0 * l3 * x / y)
    DDT = 1.0 / umx2 * (3.0 * T + 5.0 * x * DT + 2.0 * (1.0 - l2) * l3 / y3)
    DDDT = 1.0 / umx2 * (7.0 * x * DDT + 8.0 * DT - 6.0 * (1.0 - l2) * l2 * l3 * x / y3 / y2)
    return DT, DDT, DDDT


@njit(cache=True)
def _householder(lam, T, x0, N, eps, iter_max):
    it = 0
    err = 1.0
    while err > eps and it < iter_max:
        tof = _x2tof(lam, x0, N)
        DT, DDT, DDDT = _dtdx(lam, x0, tof)
        delta = tof - T
        DT2 = DT * DT
        xnew = x0 - delta * (DT2 - delta * DDT / 2.0) / (DT * (DT2 - delta * DDT) + DDDT * delta * delta / 6.0)
        err = abs(x0 - xnew)
        x0 = xnew
        it += 1
    return x0


@njit(cache=True)
def lambert(r0, r1, tof, mu, multi_revs):
    """pk.lambert_problem(r0, r1, tof, mu, False, multi_revs) -> (v0 (n, 3), v1 (n, 3), ok).
    Solution order as in pykep: 0 revolutions, then two for each number of revolutions."""
    empty = np.empty((0, 3))
    if tof <= 0 or mu <= 0:
        return empty, empty, False
    c = _dist(r1, r0)
    Rs = math.sqrt(_dot(r0, r0))
    Rf = math.sqrt(_dot(r1, r1))
    s = (c + Rs + Rf) / 2.0
    irs = (r0[0] / Rs, r0[1] / Rs, r0[2] / Rs)
    irf = (r1[0] / Rf, r1[1] / Rf, r1[2] / Rf)
    ih = _cross(irs, irf)
    n = math.sqrt(_dot(ih, ih))
    ih = (ih[0] / n, ih[1] / n, ih[2] / n)
    if ih[2] == 0:
        return empty, empty, False
    lambda2 = 1.0 - c / s
    lam = math.sqrt(lambda2)
    its = _cross(ih, irs)
    itf = _cross(ih, irf)
    n = math.sqrt(_dot(its, its))
    its = (its[0] / n, its[1] / n, its[2] / n)
    n = math.sqrt(_dot(itf, itf))
    itf = (itf[0] / n, itf[1] / n, itf[2] / n)
    if ih[2] < 0.0:
        lam = -lam
        its = (-its[0], -its[1], -its[2])
        itf = (-itf[0], -itf[1], -itf[2])
    lambda3 = lam * lambda2
    T = math.sqrt(2.0 * mu / s / s / s) * tof
    if not math.isfinite(T):
        # A NaN position or time (e.g. from a degenerate flyby on the leg before): pykep gives NaN velocities, here
        # int(NaN) would be a negative number of revolutions and the allocation below an exception.
        return empty, empty, False

    n_max = min(multi_revs, int(T / PI))
    T00 = math.acos(lam) + lam * math.sqrt(1.0 - lambda2)
    T0 = T00 + n_max * PI
    T1 = 2.0 / 3.0 * (1.0 - lambda3)
    if n_max > 0:
        if T < T0:                  # Halley: minimum flight time for n_max revolutions
            it = 0
            T_min = T0
            x_old = 0.0
            x_new = 0.0
            while True:
                DT, DDT, DDDT = _dtdx(lam, x_old, T_min)
                if DT != 0.0:
                    x_new = x_old - DT * DDT / (DDT * DDT - DT * DDDT / 2.0)
                if abs(x_old - x_new) < 1e-13 or it > 12:
                    break
                T_min = _x2tof(lam, x_new, n_max)
                x_old = x_new
                it += 1
            if T_min > T:
                n_max -= 1
        n_max = min(multi_revs, n_max)

    count = 2 * n_max + 1
    xs = np.empty(count)
    if T >= T00:
        x0 = -(T - T00) / (T - T00 + 4)
    elif T <= T1:
        x0 = T1 * (T1 - T) / (2.0 / 5.0 * (1 - lambda2 * lambda3) * T) + 1
    else:
        x0 = (T / T00) ** (0.69314718055994529 / math.log(T1 / T00)) - 1.0
    xs[0] = _householder(lam, T, x0, 0, 1e-5, 15)
    for i in range(1, n_max + 1):
        tmp = ((i * PI + PI) / (8.0 * T)) ** (2.0 / 3.0)
        xs[2 * i - 1] = _householder(lam, T, (tmp - 1) / (tmp + 1), i, 1e-8, 15)
        tmp = ((8.0 * T) / (i * PI)) ** (2.0 / 3.0)
        xs[2 * i] = _householder(lam, T, (tmp - 1) / (tmp + 1), i, 1e-8, 15)

    gamma = math.sqrt(mu * s / 2.0)
    rho = (Rs - Rf) / c
    sigma = math.sqrt(1 - rho * rho)
    v0 = np.empty((count, 3))
    v1 = np.empty((count, 3))
    for i in range(count):
        x = xs[i]
        y = math.sqrt(1.0 - lambda2 + lambda2 * x * x)
        vrs = gamma * ((lam * y - x) - rho * (lam * y + x)) / Rs
        vrf = -gamma * ((lam * y - x) + rho * (lam * y + x)) / Rf
        vt = gamma * sigma * (y + lam * x)
        vts = vt / Rs
        vtf = vt / Rf
        for j in range(3):
            v0[i, j] = vrs * irs[j] + vts * its[j]
            v1[i, j] = vrf * irf[j] + vtf * itf[j]
    return v0, v1, True


# --- flybys --------------------------------------------------------------------

@njit(cache=True)
def fb_vout(v_in, v_pla, rp, beta, mu):
    """pk.fb_vout."""
    rel = (v_in[0] - v_pla[0], v_in[1] - v_pla[1], v_in[2] - v_pla[2])
    v2 = rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]
    vn = math.sqrt(v2)
    ecc = 1 + rp / mu * v2
    delta = 2 * math.asin(1.0 / ecc)
    i_hat = (rel[0] / vn, rel[1] / vn, rel[2] / vn)
    j_hat = _cross(i_hat, v_pla)
    n = math.sqrt(_dot(j_hat, j_hat))
    j_hat = (j_hat[0] / n, j_hat[1] / n, j_hat[2] / n)
    k_hat = _cross(i_hat, j_hat)
    a = vn * math.cos(delta)
    b = vn * math.cos(beta) * math.sin(delta)
    c = vn * math.sin(beta) * math.sin(delta)
    return (v_pla[0] + a * i_hat[0] + b * j_hat[0] + c * k_hat[0],
            v_pla[1] + a * i_hat[1] + b * j_hat[1] + c * k_hat[1],
            v_pla[2] + a * i_hat[2] + b * j_hat[2] + c * k_hat[2])


@njit(cache=True)
def fb_dv(v_rel_in, v_rel_out, mu, safe_radius):
    """pk.fb_dv."""
    Vin2 = _dot(v_rel_in, v_rel_in)
    Vout2 = _dot(v_rel_out, v_rel_out)
    e_min = 1 + safe_radius / mu * Vin2
    alpha = math.acos(_dot(v_rel_in, v_rel_out) / math.sqrt(Vin2 * Vout2))
    ineq_delta = alpha - 2 * math.asin(1 / e_min)
    if ineq_delta > 0.0:
        return math.sqrt(Vout2 + Vin2 - 2.0 * math.sqrt(Vout2 * Vin2) * math.cos(ineq_delta))
    return abs(math.sqrt(Vout2) - math.sqrt(Vin2))


@njit(cache=True)
def powered_fb_vout(v_in, v_pla, rp, beta, mu, ratio):
    """model.powered_fb_vout -> (v_out, Δv)."""
    rel = (v_in[0] - v_pla[0], v_in[1] - v_pla[1], v_in[2] - v_pla[2])
    vi = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
    vo = ratio * vi
    delta = math.asin(1.0 / (1.0 + rp * vi * vi / mu)) + math.asin(1.0 / (1.0 + rp * vo * vo / mu))
    b1 = (rel[0] / vi, rel[1] / vi, rel[2] / vi)
    b2 = _cross(b1, v_pla)
    n2 = math.sqrt(b2[0] ** 2 + b2[1] ** 2 + b2[2] ** 2)
    b2 = (b2[0] / n2, b2[1] / n2, b2[2] / n2)
    b3 = _cross(b1, b2)
    c1 = vo * math.cos(delta)
    c2 = vo * math.sin(delta) * math.cos(beta)
    c3 = vo * math.sin(delta) * math.sin(beta)
    v_out = (v_pla[0] + c1 * b1[0] + c2 * b2[0] + c3 * b3[0],
             v_pla[1] + c1 * b1[1] + c2 * b2[1] + c3 * b3[1],
             v_pla[2] + c1 * b1[2] + c2 * b2[2] + c3 * b3[2])
    dv = abs(math.sqrt(vo * vo + 2.0 * mu / rp) - math.sqrt(vi * vi + 2.0 * mu / rp))
    return v_out, dv


@njit(cache=True)
def _bend(rp, vi, vo, mu):
    return math.asin(1.0 / (1.0 + rp * vi * vi / mu)) + math.asin(1.0 / (1.0 + rp * vo * vo / mu))


@njit(cache=True)
def powered_flyby(v_rel_in, v_rel_out, mu, rp_min):
    """model.powered_flyby -> Δv."""
    vi = math.sqrt(v_rel_in[0] ** 2 + v_rel_in[1] ** 2 + v_rel_in[2] ** 2)
    vo = math.sqrt(v_rel_out[0] ** 2 + v_rel_out[1] ** 2 + v_rel_out[2] ** 2)
    cos_d = (v_rel_in[0] * v_rel_out[0] + v_rel_in[1] * v_rel_out[1] + v_rel_in[2] * v_rel_out[2]) / (vi * vo)
    delta = math.acos(max(-1.0, min(1.0, cos_d)))
    extra = 0.0
    max_bend = _bend(rp_min, vi, vo, mu)
    if delta < 1e-9:
        return abs(vo - vi)
    if max_bend >= delta:
        lo, hi = rp_min, 2.0 * rp_min
        while _bend(hi, vi, vo, mu) > delta and hi < 1e15:
            lo, hi = hi, 2.0 * hi
        while hi - lo > 1e-7 * lo:
            mid = 0.5 * (lo + hi)
            if _bend(mid, vi, vo, mu) > delta:
                lo = mid
            else:
                hi = mid
        rp = 0.5 * (lo + hi)
    else:
        rp = rp_min
        extra = 2.0 * vo * math.sin(0.5 * (delta - max_bend))
    return abs(math.sqrt(vo * vo + 2.0 * mu / rp) - math.sqrt(vi * vi + 2.0 * mu / rp)) + extra


@njit(cache=True)
def hyperbolic_burn(vinf, mu, rp, e):
    return math.sqrt(vinf ** 2 + 2.0 * mu / rp) - math.sqrt(mu / rp * (1.0 + e))


@njit(cache=True)
def apoapsis_burn(r, v, mu, pe_max, pole, cos_i_min, unbound):
    """final_orbit.apoapsis_burn -> Δv; cos_i_min > 1: no inclination target."""
    rn = math.sqrt(_dot(r, r))
    h = _cross(r, v)
    hn = math.sqrt(_dot(h, h))
    n = (h[0] / hn, h[1] / hn, h[2] / hn)
    vh = _cross(v, h)
    e_vec = (vh[0] / mu - r[0] / rn, vh[1] / mu - r[1] / rn, vh[2] / mu - r[2] / rn)
    e = math.sqrt(_dot(e_vec, e_vec))
    inv_a = 2.0 / rn - _dot(v, v) / mu
    if not (inv_a > 0.0 and e < 1.0):
        return unbound
    a = 1.0 / inv_a
    pe, ap = a * (1.0 - e), a * (1.0 + e)
    if e > 1e-12:
        u = (-e_vec[0] / e, -e_vec[1] / e, -e_vec[2] / e)
    else:
        u = (r[0] / rn, r[1] / rn, r[2] / rn)
    t_hat = _cross(n, u)
    va = hn / ap
    va_t = va if pe <= pe_max else math.sqrt(2.0 * mu * pe_max / (ap * (ap + pe_max)))
    c = _dot(n, pole)
    theta = 0.0
    if c > cos_i_min:
        s = _dot(t_hat, pole)
        big_a = math.sqrt(c * c + s * s)
        phi = math.atan2(s, c)
        base = math.acos(min(1.0, cos_i_min / big_a))
        t1 = (base - phi + PI) % (2.0 * PI) - PI
        t2 = (-base - phi + PI) % (2.0 * PI) - PI
        theta = t1 if abs(t1) <= abs(t2) else t2
    return math.sqrt(max(0.0, va * va + va_t * va_t - 2.0 * va * va_t * math.cos(theta)))


# --- revolutions (resonant legs) -------------------------------------------------

@njit(cache=True)
def _swept(r1, r2, h):
    c = _cross(r1, r2)
    hn = math.sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
    if not hn > 0.0:
        return math.nan
    s = (c[0] * h[0] + c[1] * h[1] + c[2] * h[2]) / hn
    return math.atan2(s, r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2]) % (2.0 * PI)


@njit(cache=True)
def _coast_angle(r0, v0, r1, t, mu):
    h = _cross(r0, v0)
    rn = math.sqrt(r0[0] ** 2 + r0[1] ** 2 + r0[2] ** 2)
    energy = 0.5 * (v0[0] ** 2 + v0[1] ** 2 + v0[2] ** 2) - mu / rn
    full = 0
    if energy < 0:
        a = -mu / (2.0 * energy)
        full = int(t // (2.0 * PI * math.sqrt(a ** 3 / mu)))
    return 2.0 * PI * full + _swept(r0, r1, h)


@njit(cache=True)
def _allowed(k_res, v0s, r1, r2, before):
    """(mask of Lambert solutions to choose from, whether they satisfy the k_res-revolution
    resonance; -1: no resonance)."""
    n = v0s.shape[0]
    mask = np.ones(n, dtype=np.bool_)
    if k_res < 0:
        return mask, True
    found = False
    for s in range(n):
        v0 = (v0s[s, 0], v0s[s, 1], v0s[s, 2])
        revs = (before + 2.0 * PI * ((s + 1) // 2) + _swept(r1, r2, _cross(r1, v0))) / (2.0 * PI)
        mask[s] = math.isfinite(revs) and round(revs) == k_res
        found = found or mask[s]
    if not found:
        mask[:] = True
    return mask, found


# --- ephemerides ---------------------------------------------------------------------

@njit(cache=True)
def _table(tr, tv, n, t0, step, t):
    """EphemerisTable.eph_mjd (Hermite interpolation) -> (r, v)."""
    s = (t - t0) / step
    k = min(int(s), n - 2)
    u = s - k
    hs = step * DAY2SEC
    u2 = u * u
    u3 = u2 * u
    h00, h10, h01, h11 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2
    d00, d10, d01, d11 = (6 * u2 - 6 * u) / hs, 3 * u2 - 4 * u + 1, (6 * u - 6 * u2) / hs, 3 * u2 - 2 * u
    h10 *= hs
    h11 *= hs
    return ((h00 * tr[k, 0] + h10 * tv[k, 0] + h01 * tr[k + 1, 0] + h11 * tv[k + 1, 0],
             h00 * tr[k, 1] + h10 * tv[k, 1] + h01 * tr[k + 1, 1] + h11 * tv[k + 1, 1],
             h00 * tr[k, 2] + h10 * tv[k, 2] + h01 * tr[k + 1, 2] + h11 * tv[k + 1, 2]),
            (d00 * tr[k, 0] + d10 * tv[k, 0] + d01 * tr[k + 1, 0] + d11 * tv[k + 1, 0],
             d00 * tr[k, 1] + d10 * tv[k, 1] + d01 * tr[k + 1, 1] + d11 * tv[k + 1, 1],
             d00 * tr[k, 2] + d10 * tv[k, 2] + d01 * tr[k + 1, 2] + d11 * tv[k + 1, 2]))


@njit(cache=True)
def _eph(b, t, tab_r, tab_v, tab_n, tab_t):
    """Body.eph_mjd of body b (its table) -> (r, v, ok). tab_t[b] = (t0, step, t_end) [MJD2000, days]."""
    if not tab_t[b, 0] <= t <= tab_t[b, 2]:
        zero = (0.0, 0.0, 0.0)
        return zero, zero, False
    r, v = _table(tab_r[b], tab_v[b], tab_n[b], tab_t[b, 0], tab_t[b, 1], t)
    return r, v, True


# --- mid-leg encounters (conic.encounter) ----------------------------------------------------

@njit(cache=True)
def _deflection(b, v, mu):
    return 2.0 * v / math.sqrt(1.0 + (b * v * v / mu) ** 2)


@njit(cache=True)
def _closed_period(r, v, mu):
    """encounter.closed_period: osculating period [s], NaN if the orbit is not closed."""
    a = 1.0 / (2.0 / math.sqrt(_dot(r, r)) - _dot(v, v) / mu)
    if not (a > 0.0 and math.isfinite(a)):
        return math.nan
    return 2.0 * PI * math.sqrt(a ** 3 / mu)


@njit(cache=True)
def _first_candidate(r_ref, v_ref, mu, sign, t_ref, t0, t1, other, same, margin_k):
    """encounter.first_candidate: the period [s] of a family's body if the family has a candidate at all, else 0.
    Only scalars and tuples: most families end here, without the call of ``_encounter_family`` and the passing of
    the ephemeris arrays to it."""
    period = _closed_period(r_ref, v_ref, mu)
    if not period > 0.0:
        return 0.0
    tc = t_ref + sign * period / DAY2SEC
    if tc > t1 or tc < t0 or (same and abs(other - tc) < margin_k * period / DAY2SEC):
        return 0.0
    return period


@njit(cache=True)
def _encounter_family(b, mu_b, mu, period, sign, t_ref, r_ref, v_ref, v_point, r0, v0, t0, t1, t_start, t_end, same,
                      margin_k, filter_k, soi_k, tab_r, tab_v, tab_n, tab_t):
    """encounter.family: the largest mid-leg encounter cost [m/s] of one candidate family of body b, whose period
    ``period`` [s] is from ``_first_candidate``."""
    day = DAY2SEC
    other = t_end if sign > 0 else t_start
    margin = margin_k * period / day
    probe_period = _closed_period(r0, v0, mu)
    if not probe_period > 0.0:
        return 0.0
    rel = (v_point[0] - v_ref[0], v_point[1] - v_ref[1], v_point[2] - v_ref[2])
    rel_n = math.sqrt(_dot(rel, rel))
    c = _cross(v_point, v_ref)
    spread = math.sqrt(_dot(c, c)) / rel_n if rel_n > 0.0 else 0.0
    limit = filter_k * soi_k * math.sqrt(_dot(r_ref, r_ref)) * (mu_b / mu) ** 0.4
    best = 0.0
    j = 1
    while True:
        span = j * period
        tc = t_ref + sign * span / day
        if tc > t1 or tc < t0 or (same and abs(other - tc) < margin):
            break
        j += 1
        delta = span - math.floor(span / probe_period + 0.5) * probe_period
        if abs(delta) * spread > limit:
            continue
        r, v, ok = propagate_lagrangian(r0, v0, (tc - t0) * day, mu)
        if not ok:
            continue
        rb, vb, ok = _eph(b, tc, tab_r, tab_v, tab_n, tab_t)
        if not ok:
            continue
        d = (r[0] - rb[0], r[1] - rb[1], r[2] - rb[2])
        w = (v[0] - vb[0], v[1] - vb[1], v[2] - vb[2])
        ww = _dot(w, w)
        tca = -_dot(d, w) / ww if ww > 0.0 else 0.0
        t_ca = tc + tca / day
        if not t_start < t_ca < t_end or (same and abs(other - t_ca) < margin):
            continue
        miss = math.sqrt((d[0] + w[0] * tca) ** 2 + (d[1] + w[1] * tca) ** 2 + (d[2] + w[2] * tca) ** 2)
        speed = math.sqrt(ww)
        b_cut = soi_k * math.sqrt(_dot(rb, rb)) * (mu_b / mu) ** 0.4
        cost = max(0.0, _deflection(miss, speed, mu_b) - _deflection(b_cut, speed, mu_b))
        if cost > best:
            best = cost
    return best


# --- objective function --------------------------------------------------------------------

@njit(cache=True)
def total_dv(x, seq_start, seq_end, tab_r, tab_v, tab_n, tab_t,
             mu_body, radius, dsm, ratio_index, free, res_k, max_revs,
             rp_min_ratio, free_weight, penalty, target_type, target_rp, target_e,
             flyby_vinf_max, departure_rp, include_departure_burn, vinf_max, leg_mu,
             final_index, pe_max, sun_pole, cos_i_min, enc_margin, enc_filter, enc_soi):
    """Mga1dsm.total_dv. seq_start[i], seq_end[i] - indices of the start and target body of leg i
    in the body arrays, in the frame of that leg's centre (separate indices for the heliocentric
    and barycentric versions of the same body); leg_mu[i] - μ of the leg's centre.
    Target "sun_orbit": x[final_index], x[final_index + 1] - beta and rp/R of the last flyby; pe_max, sun_pole,
    cos_i_min - target perihelion [m], the Sun's pole and the cosine of the target inclination (2: none).
    enc_margin, enc_filter, enc_soi - the constants of the mid-leg encounter cost (conic.encounter).
    NaN: pykep would raise an exception here, or the instant is outside the ephemeris table."""
    day = DAY2SEC
    n_legs = seq_start.shape[0]

    epoch = x[0]
    r_p, v_p, ok = _eph(seq_start[0], epoch, tab_r, tab_v, tab_n, tab_t)
    if not ok:
        return math.nan
    vinf_launch = x[3]
    theta = 2.0 * PI * x[1]
    phi = math.acos(2.0 * x[2] - 1.0) - PI / 2.0
    c_phi = math.cos(phi)
    v_out = (v_p[0] + vinf_launch * c_phi * math.cos(theta),
             v_p[1] + vinf_launch * c_phi * math.sin(theta),
             v_p[2] + vinf_launch * math.sin(phi))
    v_in = (0.0, 0.0, 0.0)
    total = 0.0

    for i in range(n_legs):
        mu = leg_mu[i]
        b = seq_start[i]
        if i > 0 and b != seq_end[i - 1]:
            # Frame junction (a Sun leg meets a barycentre leg): the body and arrival velocity in this leg's frame.
            r_p, v_new, ok = _eph(b, epoch, tab_r, tab_v, tab_n, tab_t)
            if not ok:
                return math.nan
            v_in = (v_in[0] + v_new[0] - v_p[0], v_in[1] + v_new[1] - v_p[1], v_in[2] + v_new[2] - v_p[2])
            v_p = v_new
        j = 6 + 4 * (i - 1)
        beta = rp_ratio = 0.0
        if i == 0:
            eta, tof = x[4], x[5]
        else:
            beta, rp_ratio, eta, tof = x[j], x[j + 1], x[j + 2], x[j + 3]
        t_next = epoch + tof
        r_n, v_n, ok = _eph(seq_end[i], t_next, tab_r, tab_v, tab_n, tab_t)
        if not ok:
            return math.nan

        if dsm[i]:
            if ratio_index[i] >= 0:
                v_out, fdv = powered_fb_vout(v_in, v_p, rp_ratio * radius[b], beta, mu_body[b],
                                             x[ratio_index[i]])
                total += fdv
            elif i > 0:
                v_out = fb_vout(v_in, v_p, rp_ratio * radius[b], beta, mu_body[b])
            r_dsm, v_b, ok = propagate_lagrangian(r_p, v_out, eta * tof * day, mu)
            if not ok:
                return math.nan
            v0s, v1s, ok = lambert(r_dsm, r_n, (1.0 - eta) * tof * day, mu, max_revs)
            if not ok:
                return math.nan
            before = _coast_angle(r_p, v_out, r_dsm, eta * tof * day, mu) if res_k[i] >= 0 else 0.0
            allowed, res_ok = _allowed(res_k[i], v0s, r_dsm, r_n, before)
            best, best_k = math.inf, 0
            for k in range(v0s.shape[0]):
                if allowed[k]:
                    d = math.sqrt((v0s[k, 0] - v_b[0]) ** 2 + (v0s[k, 1] - v_b[1]) ** 2
                                  + (v0s[k, 2] - v_b[2]) ** 2)
                    if d < best:
                        best, best_k = d, k
            total += best
            t_dsm = epoch + eta * tof
            arc_r, arc_v, arc_t = r_dsm, (v0s[best_k, 0], v0s[best_k, 1], v0s[best_k, 2]), t_dsm
            arc1_v, arc1_end = v_out, t_dsm
        else:
            v0s, v1s, ok = lambert(r_p, r_n, tof * day, mu, max_revs)
            if not ok:
                return math.nan
            allowed, res_ok = _allowed(res_k[i], v0s, r_p, r_n, 0.0)
            best, best_k = math.inf, 0
            if i == 0:
                for k in range(v0s.shape[0]):
                    if allowed[k]:
                        d = math.sqrt((v0s[k, 0] - v_p[0]) ** 2 + (v0s[k, 1] - v_p[1]) ** 2
                                      + (v0s[k, 2] - v_p[2]) ** 2)
                        if d < best:
                            best, best_k = d, k
                vinf_launch = best
            else:
                rel_in = (v_in[0] - v_p[0], v_in[1] - v_p[1], v_in[2] - v_p[2])
                rp_min = rp_min_ratio * radius[b]
                for k in range(v0s.shape[0]):
                    if allowed[k]:
                        d = fb_dv(rel_in, (v0s[k, 0] - v_p[0], v0s[k, 1] - v_p[1], v0s[k, 2] - v_p[2]),
                                  mu_body[b], rp_min)
                        if d < best:
                            best, best_k = d, k
                cost = powered_flyby(rel_in, (v0s[best_k, 0] - v_p[0], v0s[best_k, 1] - v_p[1],
                                              v0s[best_k, 2] - v_p[2]), mu_body[b], rp_min)
                total += cost * (free_weight if free[i] else 1.0)
            arc_r, arc_v, arc_t = r_p, (v0s[best_k, 0], v0s[best_k, 1], v0s[best_k, 2]), epoch
            arc1_v, arc1_end = arc_v, t_next
        if not res_ok:
            total += penalty
        # Mid-leg encounters: the origin body on arc 1 (from the leg's start), the target body on arc 2 (to the
        # arrival); the leg pays the larger.
        e, same = seq_end[i], b == seq_end[i]
        v_arr = (v1s[best_k, 0], v1s[best_k, 1], v1s[best_k, 2])
        enc = 0.0
        period = _first_candidate(r_p, v_p, mu, 1, epoch, epoch, arc1_end, t_next, same, enc_margin)
        if period > 0.0:
            enc = _encounter_family(b, mu_body[b], mu, period, 1, epoch, r_p, v_p, arc1_v, r_p, arc1_v, epoch,
                                    arc1_end, epoch, t_next, same, enc_margin, enc_filter, enc_soi,
                                    tab_r, tab_v, tab_n, tab_t)
        period = _first_candidate(r_n, v_n, mu, -1, t_next, arc_t, t_next, epoch, same, enc_margin)
        if period > 0.0:
            enc = max(enc, _encounter_family(e, mu_body[e], mu, period, -1, t_next, r_n, v_n, v_arr, arc_r, arc_v,
                                             arc_t, t_next, epoch, t_next, same, enc_margin, enc_filter, enc_soi,
                                             tab_r, tab_v, tab_n, tab_t))
        total += enc
        v_in = (v1s[best_k, 0], v1s[best_k, 1], v1s[best_k, 2])
        epoch, r_p, v_p = t_next, r_n, v_n

    vinf_arrival = math.sqrt((v_in[0] - v_p[0]) ** 2 + (v_in[1] - v_p[1]) ** 2 + (v_in[2] - v_p[2]) ** 2)
    last = seq_end[n_legs - 1]
    if target_type == TARGET_ORBIT:
        total += hyperbolic_burn(vinf_arrival, mu_body[last], target_rp, target_e)
    elif target_type == TARGET_RENDEZVOUS:
        total += vinf_arrival
    elif target_type == TARGET_SUN_ORBIT:
        v_f = fb_vout(v_in, v_p, x[final_index + 1] * radius[last], x[final_index], mu_body[last])
        total += apoapsis_burn(r_p, v_f, leg_mu[n_legs - 1], pe_max, (sun_pole[0], sun_pole[1], sun_pole[2]),
                               cos_i_min, penalty)
    elif flyby_vinf_max > 0:
        total += max(0.0, vinf_arrival - flyby_vinf_max)

    first = seq_start[0]
    burn = hyperbolic_burn(vinf_launch, mu_body[first], departure_rp, 0.0)
    if include_departure_burn:
        total += burn
    elif not dsm[0]:
        total += max(0.0, burn - hyperbolic_burn(vinf_max, mu_body[first], departure_rp, 0.0))
    return total


@njit(cache=True)
def scan_leg(z, free, samples, t_index, grid, nan_cost, args):
    """Flight-time scan of the growth stage (conic.growth): for every flight time ``grid[a]`` put at
    ``z[t_index]``, the minimum of ``total_dv(z, *args)`` over the rows of ``samples`` put at the indices
    ``free`` of ``z`` (``z`` is changed in place). Returns (minimum per time, index of its first minimal
    sample); NaN counts as ``nan_cost``. The same values as calling ``total_dv`` from Python."""
    n = grid.shape[0]
    cost = np.empty(n)
    best_sample = np.zeros(n, dtype=np.int64)
    for a in range(n):
        z[t_index] = grid[a]
        best, best_s = math.inf, 0
        for s in range(samples.shape[0]):
            for k in range(free.shape[0]):
                z[free[k]] = samples[s, k]
            v = total_dv(z, *args)
            if v != v:
                v = nan_cost
            if v < best:
                best, best_s = v, s
        cost[a], best_sample[a] = best, best_s
    return cost, best_sample


def arguments(udp):
    """Arguments of total_dv (after x) for an Mga1dsm problem, or None if some body cannot be
    computed in numba (then Mga1dsm.trajectory is used)."""
    from hermes.conic.encounter import ENCOUNTER_FILTER, ENCOUNTER_MARGIN, ENCOUNTER_SOI
    from hermes.conic.model import RESONANCE_PENALTY
    frames = [udp.frame_bodies(c) for c in udp.leg_centers]
    ends = [(frames[i][i], frames[i][i + 1]) for i in range(udp.n_legs)]
    unique = []
    for body in (b for pair in ends for b in pair):
        if not any(body is u for u in unique):
            unique.append(body)

    def index(body):
        return next(k for k, u in enumerate(unique) if u is body)

    seq_start = np.array([index(a) for a, _ in ends], dtype=np.int64)
    seq_end = np.array([index(b) for _, b in ends], dtype=np.int64)
    nb = len(unique)
    tab_t = np.zeros((nb, 3))
    tab_n = np.zeros(nb, dtype=np.int64)
    tables = []
    for k, body in enumerate(unique):
        if body.table is None:
            return None
        r, v = body.table._arrays
        tables.append((r, v))
        tab_n[k] = len(r)
        tab_t[k] = (body.table.t0, body.table.step, body.table.t_end)
    rows = max([2] + [len(t[0]) for t in tables])
    tab_r = np.zeros((nb, rows, 3))
    tab_v = np.zeros((nb, rows, 3))
    for k, t in enumerate(tables):
        tab_r[k, :len(t[0])] = t[0]
        tab_v[k, :len(t[1])] = t[1]

    n_legs = udp.n_legs
    ratio_index = np.full(n_legs, -1, dtype=np.int64)
    for i, idx in udp.ratio_index.items():
        ratio_index[i] = idx
    res_k = np.full(n_legs, -1, dtype=np.int64)
    for i, (k, _) in udp.resonance.items():
        res_k[i] = k
    target = {"orbit": TARGET_ORBIT, "rendezvous": TARGET_RENDEZVOUS,
              "sun_orbit": TARGET_SUN_ORBIT}.get(udp.target_type, TARGET_FLYBY)
    i_min = udp.target_sun_inclination
    origin = udp.planets[0]
    return (seq_start, seq_end, tab_r, tab_v, tab_n, tab_t,
            np.array([u.mu_self for u in unique], dtype=float), np.array([u.radius for u in unique], dtype=float),
            np.array(udp.dsm, dtype=np.bool_), ratio_index,
            np.array([i in udp.free for i in range(n_legs)], dtype=np.bool_), res_k, int(udp.max_revs),
            float(udp.config.flyby_rp_bounds[0]), float(udp.FREE_WEIGHT), float(RESONANCE_PENALTY),
            target, float(udp.target_rp), float(udp.target_e), float(udp.flyby_vinf_max),
            float(origin.radius + udp.departure_alt), bool(udp.include_departure_burn), float(udp.vinf_bounds[1]),
            np.array(udp.leg_mu, dtype=float), int(udp.final_index or 0), float(udp.target_perihelion),
            np.array(udp.sun_pole, dtype=float), 2.0 if i_min is None else math.cos(math.radians(i_min)),
            float(ENCOUNTER_MARGIN), float(ENCOUNTER_FILTER), float(ENCOUNTER_SOI))

