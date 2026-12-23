"""QT12 step arithmetic (``qt12.Integrator.step``) compiled with numba.

A step of the Solar System body table is one call of the heyoka force function (a few µs) and the
multistep sums around it; in Python the sums (dozens of small numpy operations) took several times
longer than the forces. Here they are two compiled kernels around the force call:

  * ``predict``: the new position (Σ −αⱼqⱼ in double precision + h·h·Σβⱼaⱼ/β_den),
  * ``finish``: stores the new step in the ring buffer and computes its velocity
    (Cohen-Hubbard-Oesterwinter).

The scalar operations and their order are exactly those of ``qt12.Integrator.step`` (Principia's order,
see the ``qt12`` docstring), without ``fastmath``, so the results are bit for bit the same
(tests/test_ephemeris.py). The coefficients come as arguments, so this module does not import ``qt12``.

The functions are stored in numba's cache (``cache=True``).
"""

from numba import njit


@njit(cache=True)
def _two_difference(a, b):
    s = a - b
    v = s - a
    return s, (a - (s - v)) - (b + v)


@njit(cache=True)
def _quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


@njit(cache=True)
def _subtract(lv, le, rv, re):
    s, se = _two_difference(lv, rv)
    t, te = _two_difference(le, re)
    v, ve = _quick_two_sum(s, se + t)
    return _quick_two_sum(v, te + ve)


@njit(cache=True)
def predict(buf_qv, buf_qe, buf_a, p, h, alpha, beta, beta_den, out_qv, out_qe, acc):
    """New position (value, error) from the window rows [p, p + 12) of the doubled ring buffer.
    acc: work array of the same length. The loops over elements are innermost (vectorized); each element
    sees the same scalar operations in the same order as in qt12."""
    order = 12
    half = order // 2
    n = buf_qv.shape[1]
    for d in range(n):
        out_qv[d] = -alpha[0] * buf_qv[p, d]
        out_qe[d] = -alpha[0] * buf_qe[p, d]
    for j in range(1, half + 1):
        if alpha[j] == 0.0:
            continue
        for k in range(1 if j == half else 2):          # pair j, 12 − j (j = 6 alone)
            i = p + j if k == 0 else p + order - j
            for d in range(n):
                out_qv[d], out_qe[d] = _subtract(out_qv[d], out_qe[d],
                                                 alpha[j] * buf_qv[i, d], alpha[j] * buf_qe[i, d])
    for d in range(n):
        acc[d] = beta[0] * buf_a[p, d]
    for j in range(1, half):
        for d in range(n):
            acc[d] = acc[d] + beta[j] * (buf_a[p + j, d] + buf_a[p + order - j, d])
    hh = h * h
    for d in range(n):
        acc[d] = acc[d] + beta[half] * buf_a[p + half, d]
        y = out_qe[d] + hh * acc[d] / beta_den
        value = out_qv[d] + y
        out_qe[d] = (out_qv[d] - value) + y
        out_qv[d] = value


@njit(cache=True)
def finish(buf_qv, buf_qe, buf_v, buf_a, p, h, cho_num, cho_den, qv, qe, a):
    """Store the new step in row p and its copy p + 12 (replacing the oldest) and compute its velocity."""
    order = 12
    i_prev = p + order - 1
    for d in range(buf_qv.shape[1]):
        dv, de = _subtract(qv[d], qe[d], buf_qv[i_prev, d], buf_qe[i_prev, d])
        buf_qv[p, d] = qv[d]
        buf_qv[p + order, d] = qv[d]
        buf_qe[p, d] = qe[d]
        buf_qe[p + order, d] = qe[d]
        buf_a[p, d] = a[d]
        buf_a[p + order, d] = a[d]
        # Newest acceleration first: the new step (row p + 12), then rows p + 11, ..., p + 1.
        acc = 0.0
        for i in range(order):
            acc = acc + cho_num[i] * buf_a[p + order - i, d]
        v = (dv + de) / h + acc * h / cho_den
        buf_v[p, d] = v
        buf_v[p + order, d] = v
