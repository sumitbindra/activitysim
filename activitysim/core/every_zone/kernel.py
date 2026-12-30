# ActivitySim
# See full license in LICENSE.txt.
"""
Destination choice over every zone: the compiled loops, and the only compiled code.

A chooser's utility for zone d is

    base(d) + sum over legs of weight[leg] * logsum over modes of mode utility(leg, d)

where the base and every mode's utility are "forms": a number plus (chooser number) x
(row of a zone table), added up. A tour has one leg (home to d and back), a stop on the
way two (origin to d, then d onwards).

Nothing here depends on a model: its specs, coefficients, modes and nests arrive as
arrays. So this file is compiled once per machine (Numba keeps the result on disk), and
never again when a model changes.

Forms are numbered: leg 0's modes, leg 1's modes, ..., the base. Form f has the slots
form_start[f] to form_start[f + 1]; slot s reads the row of `z` that starts at
place[s, zone], for the chooser's own zone number slot_row[s] (NOTHING: a row with no
zone the form is possible for). `constant` and `x` are the choosers' numbers per form and
slot. The nests are listed children first: kind 0 is a mode (the next form), 1 the end of
a nest; `level` is the parent's.
"""
from __future__ import annotations

import functools

import numba
import numpy as np

# Numba's default checks every division for zero, and that stops the loops from
# being vectorized
njit = functools.partial(numba.njit, error_model="numpy", cache=True)

LN2_HI, LN2_LO = 6.93147180369123816490e-01, 1.90821492927058770002e-10
INV_LN2 = 1.44269504088896340736
U = np.uint64
# 1.5 * 2^52: adding it rounds to an integer held in the low bits
SHIFT = 6755399441055744.0
NOTHING = U(0xFFFFFFFFFFFFFFFF)
# ln 1e-300 (logit.UTIL_MIN): what has this utility or less can't be chosen
LEAST = -690.7755278982137
W = np.uint32
# the Mersenne Twister's words, and where the second one of each twist is
STATE, SECOND = 624, 397


@njit(inline="always")
def bits(x):
    return np.float64(x).view(np.uint64)


@njit(inline="always")
def from_bits(i):
    return np.uint64(i).view(np.float64)


@njit(inline="always")
def fast_exp(x):
    """
    exp without branches, so that loops over it are vectorized; 0 below -700.

    The relative error is under 1e-15 on [-700, 700].
    """
    y = x if x > -700.0 else -700.0
    z = y * INV_LN2 + SHIFT
    k = z - SHIFT
    r = (y - k * LN2_HI) - k * LN2_LO
    p = 1.6059043836821613e-10
    p = p * r + 2.08767569878681e-09
    p = p * r + 2.505210838544172e-08
    p = p * r + 2.755731922398589e-07
    p = p * r + 2.7557319223985893e-06
    p = p * r + 2.48015873015873e-05
    p = p * r + 0.0001984126984126984
    p = p * r + 0.001388888888888889
    p = p * r + 0.008333333333333333
    p = p * r + 0.041666666666666664
    p = p * r + 0.16666666666666666
    p = p * r + 0.5
    p = p * r + 1.0
    p = p * r + 1.0
    v = from_bits(bits(p) + (bits(z) << U(52)))
    return v if x > -700.0 else 0.0


@njit(inline="always")
def fast_ln(x):
    """
    ln without branches, for positive normal x.

    The error is under 1e-15, relative or (near ln 1 = 0) absolute.
    """
    b = bits(x)
    # exponent + 1023, for m in [0.71, 1.41]
    e = (b - U(0x3FE6A09E667F3BCD) + U(0x3FF0000000000000)) >> U(52)
    m = from_bits(b - (e << U(52)) + U(0x3FF0000000000000))
    f = m - 1.0
    s = f / (2.0 + f)
    q = s * s
    p = 0.043478260869565216
    p = p * q + 0.047619047619047616
    p = p * q + 0.05263157894736842
    p = p * q + 0.058823529411764705
    p = p * q + 0.06666666666666667
    p = p * q + 0.07692307692307693
    p = p * q + 0.09090909090909091
    p = p * q + 0.1111111111111111
    p = p * q + 0.14285714285714285
    p = p * q + 0.2
    p = p * q + 0.3333333333333333
    # e as a float, without a conversion instruction
    k = from_bits(e | U(0x4330000000000000)) - 4503599627371519.0
    return k * LN2_HI + (2.0 * s + (2.0 * s * q * p + k * LN2_LO))


@njit
def evaluate(z, place, form_start, slot_row, x, constant, rows, n, i, f, out):
    """Form f of chooser i for every zone; False (`out` untouched) if none is possible."""
    c = constant[i, f]
    if c < -1e300:
        return False
    lo, hi = form_start[f], form_start[f + 1]
    for s in range(lo, hi):
        if x[i, s] != 0.0 and place[s, rows[i, slot_row[s]]] == NOTHING:
            return False
    used = 0
    x1, a = 0.0, z[:0]
    for s in range(lo, hi):
        if x[i, s] == 0.0:
            continue
        used += 1
        y, at = x[i, s], place[s, rows[i, slot_row[s]]]
        b = z[at : at + U(n)]
        if used == 1:
            x1, a = y, b
        elif used == 2:
            for d in range(n):
                out[d] = c + x1 * np.float64(a[d]) + y * np.float64(b[d])
        else:
            for d in range(n):
                out[d] += y * np.float64(b[d])
    if used == 0:
        for d in range(n):
            out[d] = c
    elif used == 1:
        for d in range(n):
            out[d] = c + x1 * np.float64(a[d])
    return True


@njit
def join(v, total, state, level):
    """
    Add a child's log value to its nest.

    A nest with one child takes no exponentials; from the second child on it is a sum.
    """
    out = total[level]
    if state[level] == 0:
        for d in range(len(v)):
            out[d] = v[d]
        state[level] = 1
    elif state[level] == 1:
        for d in range(len(v)):
            out[d] = fast_exp(out[d]) + fast_exp(v[d])
        state[level] = 2
    else:
        for d in range(len(v)):
            out[d] += fast_exp(v[d])


@njit
def leg_logsum(forms, nests, numbers, n, n_modes, i, leg, v, total, state, ls):
    """The mode choice logsum of chooser i for one leg, to every zone."""
    kind, level, theta = nests
    mode = leg * n_modes
    state[:] = 0
    last = len(kind) - 1
    for e in range(len(kind)):
        if kind[e] == 0:
            if evaluate(*forms, *numbers, n, i, mode, v):
                join(v, total, state, level[e])
            mode += 1
            continue
        mine = 0 if e == last else level[e] + 1
        inside, mine_state, th = total[mine], state[mine], theta[e]
        state[mine] = 0
        if mine_state == 1:
            for d in range(n):
                v[d] = th * inside[d]
        elif mine_state == 2:
            for d in range(n):
                t = inside[d]
                w = th * fast_ln(t if t > 1e-300 else 1e-300)
                v[d] = w if t > 1e-300 else -1e6
        if e == last:
            for d in range(n):
                ls[d] = -1e6 if mine_state == 0 else v[d]
        elif mine_state != 0:
            join(v, total, state, level[e])


_ARRAYS = (
    "float32[::1],uint64[:,::1],int64[::1],int64[::1],int64[::1],int64[::1],"
    "float64[::1],float64[:,::1],float64[:,::1],int64[:,::1],float64[:,::1],"
    "float64[:,::1],int64[:,::1],int64[::1],float64[::1],float64[:,::1],int64,int64,"
    "int64,float64[::1]"
)


# the types are written out so that no call can start another compilation
@njit(f"void({_ARRAYS})")
def choose(
    z,
    place,
    form_start,
    slot_row,
    kind,
    level,
    theta,
    x,
    constant,
    rows,
    weight,
    rand,
    order,
    choice,
    logsum,
    chosen_logsum,
    n,
    n_legs,
    n_modes,
    least_logsum,
):
    """
    Choose a zone for each chooser.

    `rand` has a random number for each chooser, or with explicit error terms one for
    each chooser and zone, or none if only the logsums are wanted. With one, the zones have
    their turn in the chooser's `order`, if there is any. `choice` gets the zone's position
    (-1: no zone is possible), `logsum` the logsum over zones and `chosen_logsum` the mode
    choice logsum of each leg for the zone chosen.
    """
    utility, v, ls = np.empty(n), np.empty(n), np.empty((n_legs, n))
    total, state = np.empty((8, n)), np.zeros(8, np.int64)
    forms, nests = (z, place, form_start, slot_row), (kind, level, theta)
    numbers = (x, constant, rows)
    for i in range(len(choice)):
        choice[i], logsum[i] = -1, -np.inf
        if not evaluate(*forms, *numbers, n, i, n_legs * n_modes, utility):
            continue
        for leg in range(n_legs):
            leg_logsum(
                forms, nests, numbers, n, n_modes, i, leg, v, total, state, ls[leg]
            )
            w, least, mine = weight[i, leg], least_logsum[leg], ls[leg]
            for d in range(n):
                utility[d] = -1e6 if mine[d] < least else utility[d] + w * mine[d]
        d = -1
        if rand.shape[1] > 1:  # explicit error terms: the largest utility with them
            for k in range(n):
                u = rand[i, k]
                v[k] = utility[k] - fast_ln(-fast_ln(u if u > 1e-300 else 1e-300))
            d = np.argmax(v)
        s = 0.0
        for k in range(n):
            utility[k] = fast_exp(utility[k])
        for k in range(n):
            s += utility[k]
        if not s > 0.0:
            continue
        logsum[i] = np.log(s)
        if rand.shape[1] == 1:
            left = rand[i, 0]
            for k in range(n):
                at = order[i, k] if len(order) else k
                left -= utility[at] / s
                if left <= 0.0:
                    d = at
                    break
            if d < 0:  # rounding left it just above zero: the likeliest zone
                d = np.argmax(utility)
        choice[i] = d
        for leg in range(n_legs):
            chosen_logsum[i, leg] = ls[leg, d]


@njit(
    "void(int64[::1],int64[::1],float64[:,::1],int64[::1],float64[:,::1],int64[:,::1])"
)
def pick(start, small, share, kind, rand, picked):
    """
    Draw a small zone in each big zone for each chooser, by size.

    Big zone d has the small ones small[start[d]] to small[start[d + 1] - 1], with these
    shares of its size, for each kind of size. `rand` has a number per chooser and big zone.
    """
    for i in range(len(rand)):
        for d in range(rand.shape[1]):
            so_far, found = 0.0, start[d]
            for k in range(start[d], start[d + 1]):
                so_far += share[kind[i], k]
                if so_far > rand[i, d]:
                    found = k
                    break
            picked[i, d] = small[found]


@njit("void(uint32[:,::1],float64[:,:,::1])")
def first_draws(seeds, out):
    """
    The first random numbers of many streams: NumPy's RandomState(seed).rand(k).

    out[i, :, d] gets the k numbers for seeds[i, d], the same to the last bit. What takes
    the time is setting a stream up, in steps that need the one before: it is done for many
    streams side by side.
    """
    words, across = 2 * out.shape[1], 256
    last = SECOND - 1 + words if words <= STATE - SECOND else STATE - 1
    state, now = np.empty((STATE, across), W), np.empty(across, W)
    high = np.empty(across, W)
    for i in range(len(seeds)):
        for start in range(0, seeds.shape[1], across):
            n = min(across, seeds.shape[1] - start)
            for d in range(n):
                now[d] = seeds[i, start + d]
            state[0] = now
            for at in range(1, last + 1):
                step = W(at)
                for d in range(n):
                    now[d] = W(W(now[d] ^ (now[d] >> W(30))) * W(1812433253)) + step
                state[at] = now
            for w in range(words):
                at = w % STATE
                here, after = state[at], state[(at + 1) % STATE]
                second = state[(at + SECOND) % STATE]
                for d in range(n):
                    y = (here[d] & W(0x80000000)) | (after[d] & W(0x7FFFFFFF))
                    here[d] = second[d] ^ (y >> W(1)) ^ W((y & W(1)) * W(0x9908B0DF))
                    y = here[d]
                    y ^= y >> W(11)
                    y ^= W(y << W(7)) & W(0x9D2C5680)
                    y ^= W(y << W(15)) & W(0xEFC60000)
                    now[d] = y ^ (y >> W(18))
                if w % 2 == 0:
                    high[:] = now
                    continue
                for d in range(n):
                    both = np.float64(high[d] >> W(5)) * 67108864.0
                    both += np.float64(now[d] >> W(6))
                    out[i, w // 2, start + d] = both / 9007199254740992.0


@njit(
    "void(float64[:,:,::1],int64,float64[:,::1],float64[:,::1],float64[:,:,::1],"
    "boolean,boolean,boolean,int64[:,::1])"
)
def pick_lots(tables, first, x, constant, rand, shift, none_is_fine, error_terms, lot):
    """
    The park and ride lot that choosers from the same zone would use for every zone.

    tables[s, j, d] is by lot j and zone d. A lot's utility is constant[i, 0] plus x[i, s]
    times these for the slots before `first`. The others, added to constant[i, 1] for the
    first lot, say who may use one at all (more than 0.5). `rand` has a number for each
    chooser and zone or, with explicit error terms, one for each lot.

    `lot` gets -1 for none, -2 for none where there should be one, and -3 for utilities that
    are endless or no number. Choosers with the same numbers as the last one have the same
    probabilities.
    """
    n_lots, n = tables.shape[1:]
    u, total = np.empty((n_lots, n)), np.empty(n)
    most, left, best, part = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(len(x)):
        if i == 0 or (constant[i] != constant[i - 1]).any() or (x[i] != x[i - 1]).any():
            most[:] = -np.inf
            for j in range(n_lots):
                v = u[j]
                v[:] = constant[i, 0]
                for s in range(first):
                    if x[i, s] != 0.0:
                        a, w = tables[s, j], x[i, s]
                        for d in range(n):
                            v[d] += w * a[d]
                for d in range(n):
                    most[d] = v[d] if v[d] > most[d] else most[d]
            total[:] = 0.0
            for j in range(n_lots):
                v = u[j]
                for d in range(n):
                    if error_terms:
                        # what is out of reach stays so, whatever its error term
                        no_number = v[d] != v[d]
                        v[d] = v[d] if v[d] > LEAST else -1e6
                        total[d] += np.nan if no_number else v[d] > LEAST
                    else:
                        y = v[d] - most[d] if shift else v[d]
                        e = fast_exp(y if y < 700.0 else 700.0)
                        e = np.inf if y > 709.0 else e if e > 1e-300 else 0.0
                        v[d] = np.nan if y != y else e
                        total[d] += v[d]
            part[:] = constant[i, 1]
            for s in range(first, x.shape[1]):
                if x[i, s] != 0.0:
                    part += x[i, s] * tables[s, 0]
        mine = lot[i]
        if error_terms:
            best[:] = -np.inf
            for j in range(n_lots):
                v, r = u[j], rand[i, j]
                for d in range(n):
                    e = v[d] - fast_ln(-fast_ln(r[d] if r[d] > 1e-300 else 1e-300))
                    mine[d] = j if e > best[d] else mine[d]
                    best[d] = max(e, best[d])
        else:
            mine[:] = -1
            left[:] = rand[i, 0]
            for j in range(n_lots):
                v = u[j]
                for d in range(n):
                    left[d] -= v[d] / total[d]
                    mine[d] = j if left[d] <= 0.0 and mine[d] < 0 else mine[d]
            for d in range(n):
                if mine[d] < 0:  # rounding left it just above zero: the likeliest lot
                    mine[d] = np.argmax(u[:, d])
        for d in range(n):
            if not part[d] > 0.5:
                mine[d] = -1
            elif total[d] == 0.0:
                mine[d] = -1 if none_is_fine else -2
            elif not total[d] < np.inf:
                mine[d] = -3
