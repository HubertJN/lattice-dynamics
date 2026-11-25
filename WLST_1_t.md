# WLST with 1/t: paper plan

Working title: *Scaling of 1/t weight learning in nonreversible simulated tempering*

Builds on Nishikawa & Hukushima, arXiv:2610.08598 (WLST: Wang-Landau feedback, lifted
temperature moves, l attempts per step, halving rule at 80 % flatness).

## Claim

Using the 1/t schedule (Belardinelli & Pereyra 2007; M/t is SAMS-optimal, Tan 2017) in lifted
WLST, we show
1. how the convergence of g_r scales with l, R (number of rungs) and N (system size);
2. whether t should count WL updates (attempts) or steps when l > 1;
3. as supporting results, not new claims: 1/t removes the saturation of halving (as Lidmar
   2012 found for reversible ST) and makes the cost predictable.

Open gap: no published work combines lifted temperature moves, l > 1 and a decreasing-gain
schedule, and nobody has studied finite l between l = 1 and the Gibbs limit l -> infinity.

## Setup

- **Reference system:** 2D Ising, L x L periodic. Exact ln Z (Kaufman 1949, corrected form of
  Denbleyker et al. 2014), checked against enumeration at L = 4 and Beale 1996.
- **Phase 1 (Belardinelli-Pereyra):** halve log f when every rung has been visited at least
  once (checked after every rung move), reset the histogram, and switch to log f = R/t once
  log f < R/t. No 80 % flatness check. In code: `all_visited=True, one_over_t=True`.
- **Error metric:** max |g - g_exact| against sweeps (direct), plus Nishikawa-Hukushima's
  tau_c from round-trip times (Eq. 20) for comparability.
- **Baselines:** halving WLST; on-the-fly TI (NOD-TI / Sakai-Hukushima 2016).

## What to show

1. **Scaling with l:**
   - l ~ 1, sqrt(R), R at fixed N, then a few N;
   - sweeps vs wall-clock (O(l) work per step);
   - t counting attempts vs steps, against the gain-prefactor theory (Fort et al. 2015).
2. **Halving vs 1/t:** error against sweeps. Halving freezes, 1/t keeps falling.
3. **Cost consistency:** over many seeds, the cost distribution and the error at equal cost.
   Address the phase-1 tunnelling cost (Shchur 2019; Egorov & Kryzhanovsky 2024).
4. **Baselines:** all of the above against halving WLST and on-the-fly TI.

## Possible extensions

- AWH (Lidmar 2012), about 10x better than 1/t for reversible ST.
- Gibbs temperature sampler (Chodera & Shirts 2011), the l -> infinity limit.

## Outlook

Point to the alloy models (up to a few thousand atoms) in my other work as where these
methods apply. No alloy results in this paper.

## Key references

- Nishikawa & Hukushima, arXiv:2610.08598 (WLST).
- Sakai & Hukushima, arXiv:1601.04286; J. Phys. Conf. Ser. 750, 012013 (2016).
- Belardinelli & Pereyra, J. Chem. Phys. 127, 184105 (2007); PRE 93 (2016) on parallel walkers.
- Lidmar, PRE 85, 056708 (2012), arXiv:1108.3302.
- Tan, J. Comput. Graph. Stat. 26, 54 (2017) (SAMS).
- Schneider, Mueller & Janke, Comput. Phys. Commun. 216, 1 (2017).
- Fort, Jourdain, Kuhn, Lelievre & Stoltz (2015), WL convergence and gain prefactor.
- Atchade & Liu (2010), WL convergence with stochastic approximation.
- Chodera & Shirts, J. Chem. Phys. 135, 194110 (2011); Faizi et al. (2020); Martinsson et al. (2019).
- Egorov & Kryzhanovsky, arXiv:2412.00809; Shchur (2019).
- Nguyen, Okamoto & Derreumaux, J. Chem. Phys. 138, 061102 (2013) (NOD-TI).
- Kaufman, Phys. Rev. 76, 1232 (1949); Denbleyker et al., PRD 89, 016008 (2014);
  Beale, PRL 76, 78 (1996).
