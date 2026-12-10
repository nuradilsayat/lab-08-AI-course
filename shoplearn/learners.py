"""The three learning functions from Lab 07."""
import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return expected immediate reward plus discounted next-state value."""
    q = reward + gamma * (p_next @ v).T
    return q


def epsilon_greedy(q, state, epsilon, mask, rng):
    """Explore uniformly among legal actions, otherwise choose the best."""
    legal_actions = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))
    return int(legal_actions[np.argmax(q[state, legal_actions])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update just the visited state-action pair in place."""
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
