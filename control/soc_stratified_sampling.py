"""V2-only initial-SOC sampler for a frozen historical-surrogate PPO study.

Only the reset distribution changes. PPO, state transitions, rewards, action
space, observation scaling, and historical data are owned by unchanged modules.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def validate_strata(strata: Sequence[dict], train_range) -> None:
    """Validate a disjoint, half-open, full-coverage partition and probabilities."""
    if not isinstance(strata, (tuple, list)) or not strata:
        raise ValueError('SOC strata must be a nonempty sequence')
    if len(train_range) != 2:
        raise ValueError('Expected two SOC range endpoints')
    low, high = [float(x) for x in train_range]
    if not (math.isfinite(low) and math.isfinite(high) and 0 <= low < high < 80):
        raise ValueError('SOC training range must be finite, below 80%, increasing')
    names = []
    total_p = 0.
    last_hi = low
    for stratum in strata:
        if set(stratum) != {'name', 'low', 'high', 'probability'}:
            raise ValueError('Unexpected SOC stratum fields')
        name = stratum['name']
        if not isinstance(name, str) or not name.strip():
            raise ValueError('SOC stratum name must be a string')
        lo, hi, p = [float(stratum[k]) for k in ('low', 'high', 'probability')]
        if not all(map(math.isfinite, (lo, hi, p))):
            raise ValueError('Nonfinite stratum boundary/probability')
        if not (lo == last_hi and lo < hi and 0 < p <= 1):
            raise ValueError('SOC strata overlap, have gaps, or invalid probabilities')
        names.append(name)
        last_hi = hi
        total_p += p
    if len(set(names)) != len(names):
        raise ValueError('Duplicate SOC stratum names')
    if last_hi != high or abs(total_p - 1.) > 1e-12:
        raise ValueError('SOC strata must cover train range with probabilities summing to 1')


def sample_stratified_soc(rng: np.random.Generator, strata: Sequence[dict]):
    """Return (SOC%, stratum name) using one categorical and one uniform draw.

    The caller validates the frozen strata once when the wrapper is created.
    Uses the provided RNG only, never the global NumPy RNG.
    """
    p = float(rng.random())
    cumulative = 0.
    for i, item in enumerate(strata):
        cumulative += item['probability']
        if p < cumulative or i == len(strata)-1:
            lo, hi = item['low'], item['high']
            soc = float(rng.uniform(lo, hi))
            # Maintain half-open bounds if a numerical endpoint rounds upward.
            if soc >= hi:
                soc = float(np.nextafter(hi, lo))
            return soc, item['name']
    raise AssertionError('Unreachable sampler branch')


def stratified_gym_env(*, mode='terminal', strata):
    """Create v2 training wrapper without changing learning.py or HistoricalEnv.

    reset(seed=N) restarts the wrapper's RNG; subsequent reset(seed=None)
    advances its state. Inner Gymnasium reset receives the sampled fixed SOC
    via its existing validated options contract. A reset override is not
    accepted because this adapter is exclusively for randomized training.
    """
    import gymnasium as gym
    from learning import gym_env

    validate_strata(strata, (strata[0]['low'], strata[-1]['high']))

    class StratifiedGymWrapper(gym.Wrapper):
        def __init__(self):
            super().__init__(gym_env(mode=mode, initial_soc_pct=60.))
            self._soc_rng = None
            self._last_stratum = None

        def reset(self, *, seed=None, options=None):
            if options not in (None, {}):
                raise ValueError('Training SOC override is forbidden in stratified wrapper')
            if self._soc_rng is None or seed is not None:
                self._soc_rng = np.random.default_rng(seed)
            soc, name = sample_stratified_soc(self._soc_rng, strata)
            obs, info = self.env.reset(seed=seed, options={'initial_soc_pct': soc})
            self._last_stratum = name
            info = dict(info)
            info['soc_sampling_stratum'] = name
            return obs, info

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            info = dict(info)
            info['soc_sampling_stratum'] = self._last_stratum
            return obs, reward, terminated, truncated, info

    return StratifiedGymWrapper()
