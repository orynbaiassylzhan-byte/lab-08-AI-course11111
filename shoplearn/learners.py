from __future__ import annotations

import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum_{s2} P[a, s, s2] * v[s2]."""
    p = np.asarray(p_next, dtype=float)
    r = np.asarray(reward, dtype=float)
    val = np.asarray(v, dtype=float)
    return r + float(gamma) * np.einsum("ast,t->sa", p, val)


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """With probability epsilon return a uniformly random legal order, else the best legal order."""
    legal = np.flatnonzero(np.asarray(mask[state], dtype=bool))
    if legal.size == 0:
        raise ValueError(f"no legal actions for state {state}")
    if float(rng.random()) < float(epsilon):
        return int(legal[int(rng.integers(0, legal.size))])
    scores = np.where(np.asarray(mask[state], dtype=bool), np.asarray(q[state], dtype=float), -np.inf)
    return int(np.argmax(scores))


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Update q[state, action] in place with one Q-learning step."""
    next_mask = np.asarray(mask[next_state], dtype=bool)
    next_vals = np.asarray(q[next_state], dtype=float)[next_mask]
    best_next = float(np.max(next_vals)) if next_vals.size > 0 else 0.0
    target = float(reward) + float(gamma) * best_next
    current = float(q[state, action])
    q[state, action] = current + float(alpha) * (target - current)
