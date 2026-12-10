"""shoplearn package for persistent shop Q-learning and policy evaluation."""

from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

__all__ = ["bellman_backup", "epsilon_greedy", "q_update"]
