#!/usr/bin/env python3
"""Pick the replicate that sits where the distribution is densest.

One sequence is folded N times. Each replicate has a pLDDT and a Ca-RMSD
against the folded wild type. The question this answers is: which of the N
structures is the typical one - the one the model keeps producing - rather
than an outlier that happens to score well.

How:

  1. Put both measures on one scale. pLDDT runs 0 to 1, the RMSD is in
     Angstrom, so they cannot be compared as they stand. Each is centred on
     its own median and divided by its own spread (the median absolute
     deviation, scaled to be comparable to a standard deviation).
  2. Estimate the density with a Gaussian kernel: every replicate gets a
     score that is the sum of exp(-d^2 / 2h^2) over all replicates, with d
     the distance in that standardised plane. A replicate in the middle of a
     crowd scores high, a lone one scores low.
  3. The bandwidth h comes from Silverman's rule for the number of
     replicates and two dimensions, with a floor so that a very tight set
     does not collapse to h = 0.
  4. The winner is the replicate with the highest score. It is a real
     structure, never a constructed average.

It also reports what the distribution looks like, because a single winner
says nothing about whether the model agreed with itself:

  share    the fraction of replicates belonging to the winner's crowd. Every
           replicate walks uphill along the density until it stops; those
           that arrive together form one crowd.
  n_modes  1 when the replicates form one crowd, 2 when a further group of
           at least five percent sits apart from it
  second   how far that other group's centre lies from the winner's, measured
           in bandwidths. Read it as a ratio, not an absolute: the scale is
           the spread of the replicates themselves. A large value means the
           other group is nowhere near the main one - in a 70/30 split of two
           tight groups it comes out above 20, because the majority's own
           scatter is tiny. Values near 1 mean the two groups almost touch.

A share near 1.0 with one crowd means the prediction is settled. A share of
0.7 with a second crowd a few bandwidths away means the model found two
different answers, and the winner represents the larger group only.

This module is imported by scripts/consensus.py. The same arithmetic is
inlined in modal/fold_on_modal.py, because that code runs on modal.com where
this file is not present - if one is changed, change the other.
"""
import math


def _median(xs):
    ys = sorted(xs)
    n = len(ys)
    if n == 0:
        return float('nan')
    return ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2])


def density_pick(rows, bandwidth=None):
    """rows: one (plddt, rmsd) pair per replicate. NaN is allowed.

    Returns a dict:
      index      the winning replicate (0-based), or None if nothing is usable
      share      fraction of replicates within one bandwidth of the winner
      n_modes    how many separate crowds were found
      second_at  distance from the winner to the next crowd, in bandwidths
      bandwidth  the h that was used
      scores     the density score per replicate (NaN rows get None)
    """
    usable = [i for i, r in enumerate(rows)
              if all(v is not None and v == v for v in r)]
    if not usable:
        return {'index': None, 'share': '', 'n_modes': '', 'second_at': '',
                'bandwidth': '', 'scores': [None] * len(rows)}
    if len(usable) == 1:
        return {'index': usable[0], 'share': 1.0, 'n_modes': 1, 'second_at': '',
                'bandwidth': '', 'scores': [None] * len(rows)}

    dims = len(rows[usable[0]])
    # 1. standardise each measure on its own median and spread
    z = []
    scales = []
    for d in range(dims):
        vals = [rows[i][d] for i in usable]
        med = _median(vals)
        mad = _median([abs(v - med) for v in vals]) * 1.4826
        scales.append(mad if mad > 1e-9 else 1.0)
    for i in usable:
        z.append([(rows[i][d] - _median([rows[j][d] for j in usable])) / scales[d]
                  for d in range(dims)])

    # 3. bandwidth: Silverman for n points in `dims` dimensions
    n = len(usable)
    h = bandwidth or max(0.25, n ** (-1.0 / (dims + 4)))

    # 2. Gaussian kernel density at every replicate
    scores = []
    for a in z:
        acc = 0.0
        for b in z:
            d2 = sum((x - y) ** 2 for x, y in zip(a, b))
            acc += math.exp(-d2 / (2 * h * h))
        scores.append(acc)
    best_local = max(range(n), key=lambda i: scores[i])
    winner = usable[best_local]

    def dist(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    # 4. Which replicates belong to the winner's crowd, and is there another?
    #
    # Counting the points within one bandwidth would be wrong: in a single
    # unimodal cloud that is only about a tenth of them, which says nothing.
    # Instead every replicate walks uphill along the density (mean shift)
    # until it stops moving; replicates that arrive at the same place belong
    # to the same crowd. The share is then the size of the winner's crowd.
    def shift(point, rounds=40):
        cur = list(point)
        for _ in range(rounds):
            num = [0.0] * dims
            den = 0.0
            for b in z:
                w = math.exp(-dist(cur, b) ** 2 / (2 * h * h))
                den += w
                for d in range(dims):
                    num[d] += w * b[d]
            if den == 0:
                break
            nxt = [num[d] / den for d in range(dims)]
            if dist(cur, nxt) < 1e-4:
                cur = nxt
                break
            cur = nxt
        return cur

    peaks = [shift(p_) for p_ in z]
    # group the peaks that landed in the same spot
    modes = []            # list of (peak, [member indices])
    for i, pk in enumerate(peaks):
        for m in modes:
            if dist(pk, m[0]) <= h:
                m[1].append(i)
                break
        else:
            modes.append((pk, [i]))
    modes.sort(key=lambda m: -len(m[1]))

    own = next((m for m in modes if best_local in m[1]), modes[0])
    share = len(own[1]) / n

    # The number of crowds and their distance are reported in the simplest
    # form that cannot mislead: is the set split, and if so, how far apart.
    # Counting every mean-shift peak would be fragile - stragglers stop a
    # little apart and would show up as crowds of their own.
    rest = [i for i in range(n) if i not in own[1]]
    floor = max(2, int(round(0.05 * n)))
    n_modes, second_at = 1, ''
    if len(rest) >= floor:
        n_modes = 2
        # measured between the two groups' centres of mass, not between the
        # mean-shift peaks: a peak can drift far from its own crowd
        centre = [sum(z[i][d] for i in rest) / len(rest) for d in range(dims)]
        mine = [sum(z[i][d] for i in own[1]) / len(own[1]) for d in range(dims)]
        second_at = round(dist(mine, centre) / h, 2)

    out_scores = [None] * len(rows)
    for k, i in enumerate(usable):
        out_scores[i] = round(scores[k], 3)
    return {'index': winner, 'share': round(share, 3), 'n_modes': n_modes,
            'second_at': second_at, 'bandwidth': round(h, 3),
            'scores': out_scores}
