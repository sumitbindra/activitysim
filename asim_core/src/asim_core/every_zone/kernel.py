"""
Destination choice over every zone: the compiled loops, and the only compiled code. A traveller's utility for zone d is

    base(d) + sum over legs of weight[leg] * logsum over modes of mode utility(leg, d)

where the base and every mode's utility are "forms": a number plus (traveller number) x (row of a zone table), added up.
One leg is a tour's destination (home to d and back), two legs a stop on the way (origin to d, then d onwards).

Nothing here depends on a model: its specs, coefficients, modes and nests arrive as arrays. So this file is compiled
once per machine (a few seconds; Numba keeps the result on disk) and never again when a model changes. choose_some has
its types written out, so that no call can start another compilation.

Forms are numbered: leg 0's modes, leg 1's modes, ..., the base, the minutes. Form f has the slots
form_start[f]..form_start[f + 1]; slot s reads the row of `z` that starts at place[s, zone], for the traveller's zone
number slot_row[s] (NOTHING: a row with no zone the form is possible for). `constant` and `x`: the travellers' numbers
per form and slot. The nests are listed children first: kind 0 a mode (the next form), 1 the end of a nest; `level` is
the parent's.
"""

import functools

import numba
import numpy as np
from numba import prange

# Numba's default checks every division for zero, and that branch stops the loops from vectorizing.
njit = functools.partial(numba.njit, error_model="numpy", cache=True)

LN2_HI, LN2_LO, INV_LN2 = 6.93147180369123816490e-01, 1.90821492927058770002e-10, 1.44269504088896340736
U = np.uint64
SHIFT = 6755399441055744.0  # 1.5 * 2^52: adding it rounds to an integer held in the low bits
LEAST = -690.7755278982137  # ln 1e-300: what has this utility or less can't be chosen (choices.UTIL_MIN)


@njit(inline="always")
def bits(x):
    return np.float64(x).view(np.uint64)


@njit(inline="always")
def from_bits(i):
    return np.uint64(i).view(np.float64)


@njit(inline="always")
def fast_exp(x):
    """exp without branches; 0 below -700. Relative error under 1e-15 on [-700, 700]."""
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
    """ln without branches for positive normal x. Error under 1e-15, relative or (near ln 1 = 0) absolute."""
    b = bits(x)
    e = (b - U(0x3FE6A09E667F3BCD) + U(0x3FF0000000000000)) >> U(52)  # exponent + 1023, for m in [0.71, 1.41]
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
    k = from_bits(e | U(0x4330000000000000)) - 4503599627371519.0  # e to float, without a conversion instruction
    return k * LN2_HI + (2.0 * s + (2.0 * s * q * p + k * LN2_LO))


NOTHING = U(0xFFFFFFFFFFFFFFFF)


@njit(inline="always")
def across(z, at, n, s, other, k):
    """The table row at `at` for the n zones on offer. In two-zone models a table by the other kind of zone
    is read through `to`: each zone's big one, or the small one drawn in it."""
    via, to, first, second = other
    if via[s] == 0:
        return z[at : at + U(n)]
    out = first if k == 1 else second
    for d in range(n):
        out[d] = z[at + U(to[d])]
    return out


@njit
def evaluate(z, place, form_start, slot_row, other, x, constant, rows, n, i, f, out):
    """Form f of traveller i for every zone; False (and nothing written) if no zone is possible."""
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
        b = across(z, at, n, s, other, used)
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
    """Adds a child's log value to its nest: a plain logarithm for one child, a sum of exps from the second on."""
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
def leg_logsum(
    z,
    place,
    form_start,
    slot_row,
    other,
    kind,
    level,
    theta,
    x,
    constant,
    rows,
    n,
    n_modes,
    i,
    leg,
    v,
    total,
    state,
    ls,
):
    mode = leg * n_modes
    state[:] = 0
    last = len(kind) - 1
    for e in range(len(kind)):
        if kind[e] == 0:
            if evaluate(z, place, form_start, slot_row, other, x, constant, rows, n, i, mode, v):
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


@njit
def choose_one(
    z,
    place,
    form_start,
    slot_row,
    other,
    none,
    big_of,
    picking,
    kind,
    level,
    theta,
    x,
    constant,
    rows,
    weight,
    room,
    rand,
    n,
    n_legs,
    n_modes,
    least_logsum,
    i,
    v,
    total,
    state,
    utility,
    minutes,
    ls,
):
    base, to = n_legs * n_modes, other[1]
    if not evaluate(z, place, form_start, slot_row, other, x, constant, rows, n, i, base, utility):
        return -1, 0.0
    if picking:
        for d in range(n):
            utility[d] = -1e6 if none[d] else utility[d]
    for leg in range(n_legs):
        leg_logsum(
            z,
            place,
            form_start,
            slot_row,
            other,
            kind,
            level,
            theta,
            x,
            constant,
            rows,
            n,
            n_modes,
            i,
            leg,
            v,
            total,
            state,
            ls,
        )
        w, least = weight[i, leg], least_logsum[leg]
        for d in range(n):
            utility[d] = -1e6 if ls[d] < least else utility[d] + w * ls[d]
    if room[i] < 1e300 and evaluate(z, place, form_start, slot_row, other, x, constant, rows, n, i, base + 1, minutes):
        most, fits = room[i], 0
        for d in range(n):
            fits += (minutes[d] <= most) & (utility[d] > -500.0)
        if fits:  # someone who can't reach any possible zone in time may go anywhere, as asim_core's day_state has it
            for d in range(n):
                utility[d] = utility[d] if minutes[d] <= most else -1e6
    by_zone = rand.shape[1] > 1  # explicit error terms: the largest utility once each zone has its own
    if by_zone:
        for d in range(n):
            u = rand[i, to[d] if picking else d]
            v[d] = utility[d] - fast_ln(-fast_ln(u if u > 1e-300 else 1e-300))
    for d in range(n):
        utility[d] = fast_exp(utility[d])
    s = 0.0
    for d in range(n):
        s += utility[d]
    if not s > 0.0:
        return -1, 0.0
    if by_zone:
        d = np.argmax(v)
        return to[d] if picking else d, np.log(s)
    left = rand[i, 0]
    if picking:  # in the small zones' order, as if they were the ones on offer
        for m in range(len(big_of)):
            d = big_of[m]
            if to[d] == m and not none[d]:
                left -= utility[d] / s
                if left <= 0.0:
                    return m, np.log(s)
        return to[np.argmax(utility)], np.log(s)
    for d in range(n):
        left -= utility[d] / s
        if left <= 0.0:
            return d, np.log(s)
    return np.argmax(utility), np.log(s)  # rounding left it just above zero: the likeliest zone


_ARRAYS = (
    "float32[::1],uint64[:,::1],int64[::1],int64[::1],int64[::1],int64[::1],float64[::1],"
    "int64[::1],int64[::1],float64[:,::1],float64[:,::1],int64[:,::1],float64[:,::1],float64[::1],float64[:,::1],"
    "int64[:,::1],"
    "int64[::1],float64[::1],int64,int64,int64,float64[::1]"
)


@njit(f"void({_ARRAYS},int64,int64)")
def choose_some(
    z,
    place,
    form_start,
    slot_row,
    kind,
    level,
    theta,
    via,
    big_of,
    x,
    constant,
    rows,
    weight,
    room,
    rand,
    picked,
    choice,
    logsum,
    n,
    n_legs,
    n_modes,
    least_logsum,
    first,
    last,
):
    """Travellers first..last - 1. choice: a zone's position, or -1 if no zone is possible."""
    v, utility, minutes, ls = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    total, state = np.empty((8, n)), np.zeros(8, np.int64)
    none = np.zeros(n, np.bool_)
    picking = len(picked) > 0
    to = np.empty(n, np.int64) if picking else big_of  # drawn for each traveller, or always the same
    other = (via, to, np.empty(n, np.float32), np.empty(n, np.float32))
    for i in range(first, last):
        if picking:
            for d in range(n):
                none[d] = picked[i, d] < 0
                to[d] = max(picked[i, d], 0)
        choice[i], logsum[i] = choose_one(
            z,
            place,
            form_start,
            slot_row,
            other,
            none,
            big_of,
            picking,
            kind,
            level,
            theta,
            x,
            constant,
            rows,
            weight,
            room,
            rand,
            n,
            n_legs,
            n_modes,
            least_logsum,
            i,
            v,
            total,
            state,
            utility,
            minutes,
            ls,
        )


@njit("void(int64[::1],int64[::1],float64[:,::1],int64[::1],float64[:,::1],int64[:,::1])")
def pick(start, small, share, kind, which, picked):
    """Two-zone models: each traveller's small zone in each big one, by size; -1 where none is of use to them."""
    for i in range(len(which)):
        for d in range(which.shape[1]):
            so_far, found = 0.0, -1
            for k in range(start[d], start[d + 1]):
                so_far += share[kind[i], k]
                if so_far > which[i, d]:
                    found = k
                    break
            if found < 0 and so_far > 0.0:  # rounding left it just below the number drawn
                found = start[d]
            picked[i, d] = small[found] if found >= 0 else -1


W = np.uint32
STATE, SECOND = 624, 397  # the Mersenne Twister's words, and where the second one of each twist is


@njit("void(uint32[:,::1],float64[:,:,::1])")
def first_draws(seeds, out):
    """NumPy's RandomState(seed).rand(k), bit for bit, for a seed per traveller and zone: out[traveller, :, zone].
    What takes the time is setting a stream up (397 steps, one after the other): done for many zones side by side."""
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
            for pos in range(1, last + 1):
                step = W(pos)
                for d in range(n):
                    now[d] = W(W(now[d] ^ (now[d] >> W(30))) * W(1812433253)) + step
                if pos <= words or pos >= SECOND or last == STATE - 1:
                    state[pos] = now
            for w in range(words):
                at = w % STATE
                here, after, second = state[at], state[(at + 1) % STATE], state[(at + SECOND) % STATE]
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
                    both = np.float64(high[d] >> W(5)) * 67108864.0 + np.float64(now[d] >> W(6))
                    out[i, w // 2, start + d] = both / 9007199254740992.0


@njit(
    "void(float64[:,:,::1],int64[::1],float64[:,::1],float64[::1],int64[::1],float64[:,::1],float64[::1],"
    "float64[:,:,::1],boolean,boolean,boolean,int64[:,::1])"
)
def pick_lots(tables, slots, x, constant, keep_slots, keep_x, keep_constant, rand, shift, none_is_fine, by_lot, lot):
    """Travellers from the same zone: the park-and-ride lot each would use for every zone, as park_and_ride.LotChoice
    chooses it (-1: none; -2: none, and there should be one; -3: endless utilities). `tables[slot, lot, zone]`;
    a traveller's
    utility is constant + x * tables[slots], and they take part where keep_constant + keep_x * tables[keep_slots, 0] is
    more than 0.5. `rand[traveller, :, zone]`: one number, or `by_lot` (explicit error terms) one for each lot. The next
    traveller with the same numbers has the same probabilities."""
    n_lots, n = tables.shape[1:]
    u, total, most, left = np.empty((n_lots, n)), np.empty(n), np.empty(n), np.empty(n)
    keep, best = np.empty(n), np.empty(n)
    for i in range(len(x)):
        if i == 0 or constant[i] != constant[i - 1] or (x[i] != x[i - 1]).any():
            most[:] = -np.inf
            for j in range(n_lots):
                v = u[j]
                v[:] = constant[i]
                for s in range(len(slots)):
                    if x[i, s] != 0.0:
                        a, w = tables[slots[s], j], x[i, s]
                        for d in range(n):
                            v[d] += w * a[d]
                for d in range(n):
                    most[d] = max(most[d], v[d])
            total[:] = 0.0
            for j in range(n_lots):
                v = u[j]
                for d in range(n):
                    if by_lot:  # (one out of reach stays out of reach, whatever its error term)
                        v[d] = v[d] if v[d] > LEAST else -1e6
                        total[d] += v[d] > LEAST
                    else:
                        y = v[d] - most[d] if shift else v[d]
                        e = fast_exp(y if y < 700.0 else 700.0)
                        v[d] = np.inf if y > 709.0 else e if e > 1e-300 else 0.0
                        total[d] += v[d]
        if i == 0 or keep_constant[i] != keep_constant[i - 1] or (keep_x[i] != keep_x[i - 1]).any():
            keep[:] = keep_constant[i]
            for s in range(len(keep_slots)):
                if keep_x[i, s] != 0.0:
                    keep += keep_x[i, s] * tables[keep_slots[s], 0]
        mine = lot[i]
        if by_lot:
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
                if mine[d] < 0:  # rounding left the draw just above the total: the likeliest lot
                    mine[d] = np.argmax(u[:, d])
        for d in range(n):
            if not keep[d] > 0.5:
                mine[d] = -1
            elif not 0.0 < total[d] < np.inf:
                mine[d] = -3 if not most[d] <= LEAST else -1 if none_is_fine else -2


@njit(parallel=True)  # compiled when first used: most runs have a thread per process
def choose_threaded(
    z,
    place,
    form_start,
    slot_row,
    kind,
    level,
    theta,
    via,
    big_of,
    x,
    constant,
    rows,
    weight,
    room,
    rand,
    picked,
    choice,
    logsum,
    n,
    n_legs,
    n_modes,
    least_logsum,
):
    count, block = len(rand), 64
    for b in prange((count + block - 1) // block):
        choose_some(
            z,
            place,
            form_start,
            slot_row,
            kind,
            level,
            theta,
            via,
            big_of,
            x,
            constant,
            rows,
            weight,
            room,
            rand,
            picked,
            choice,
            logsum,
            n,
            n_legs,
            n_modes,
            least_logsum,
            b * block,
            min(count, (b + 1) * block),
        )
