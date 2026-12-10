"""Train, serialize and restore a learner without replaying days."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update

GAMMA = 0.95
VERSION = 1
DEFAULTS = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}


def validate_settings(settings):
    for name in ("fee", "seed"):
        if type(settings[name]) is not int or settings[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not 0 < settings["alpha"] <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if not settings["half_life"] > 0:
        raise ValueError("half-life must be positive")
    if not 0 <= settings["epsilon"] <= 1:
        raise ValueError("epsilon must be in [0, 1]")


class Learner:
    def __init__(self, settings):
        validate_settings(settings)
        self.settings = dict(settings)
        self.params = ShopParams(order_fixed_cost=settings["fee"])
        self.mask = legal_mask(self.params)
        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf
        self.visits = np.zeros(self.mask.shape)
        self.env = InventoryEnv(self.params)
        env_seed, agent_seed = np.random.SeedSequence(settings["seed"]).spawn(2)
        self.rng = np.random.default_rng(agent_seed)
        self.env.reset(seed=env_seed)
        self.days = 0

    def train(self, days):
        state = self.env.get_state()["stock"]
        for _ in range(days):
            action = epsilon_greedy(self.q, state, self.settings["epsilon"], self.mask, self.rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = self.settings["alpha"] / (1.0 + self.visits[state, action] / self.settings["half_life"])
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, self.mask)
            state = next_state
            if terminated or truncated:
                state, _ = self.env.reset()
            self.days += 1

    def payload(self):
        settings = dict(self.settings)
        if np.isposinf(settings["half_life"]):
            settings["half_life"] = "inf"
        return {
            "version": VERSION, "settings": settings, "days_trained": self.days,
            "q": np.where(self.mask, self.q, 0.0).tolist(),
            "visits": self.visits.tolist(), "env": self.env.get_state(),
            "agent_rng": self.rng.bit_generator.state,
        }

    @classmethod
    def restore(cls, data):
        if type(data["version"]) is not int or data["version"] != VERSION:
            raise ValueError("unsupported checkpoint version")
        settings = dict(data["settings"])
        if settings["half_life"] == "inf":
            settings["half_life"] = float("inf")
        learner = cls(settings)
        days = data["days_trained"]
        if type(days) is not int or days < 1:
            raise ValueError("invalid days_trained")
        q = np.asarray(data["q"], dtype=float)
        visits = np.asarray(data["visits"], dtype=float)
        if q.shape != learner.mask.shape or visits.shape != learner.mask.shape:
            raise ValueError("invalid table shape")
        if not np.isfinite(q).all() or (q[~learner.mask] != 0).any():
            raise ValueError("invalid Q table")
        if (not np.isfinite(visits).all() or (visits < 0).any()
                or (visits != np.floor(visits)).any() or (visits[~learner.mask] != 0).any()
                or visits.sum() != days):
            raise ValueError("invalid visit counts")
        q[~learner.mask] = -np.inf
        learner.q, learner.visits, learner.days = q, visits, days
        learner.env.set_state(data["env"])
        env = learner.env.get_state()
        if env["stock"] is None or env["rng"] is None or env["day"] != days % learner.params.horizon:
            raise ValueError("invalid environment state")
        learner.rng.bit_generator.state = data["agent_rng"]
        return learner


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def save(learner, filename):
    path = Path(filename)
    payload = learner.payload()
    document = {"payload": payload, "sha256": hashlib.sha256(canonical(payload)).hexdigest()}
    # Replace only after the complete new file is written, even when resuming in place.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(canonical(document))
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def load(filename):
    try:
        document = json.loads(Path(filename).read_text(encoding="utf-8"))
        payload = document["payload"]
        if type(payload["version"]) is not int or payload["version"] != VERSION:
            raise ValueError("unsupported checkpoint version")
        if hashlib.sha256(canonical(payload)).hexdigest() != document["sha256"]:
            raise ValueError("checkpoint checksum mismatch")
        return Learner.restore(payload)
    except FileNotFoundError as exc:
        raise ValueError(f"checkpoint not found: {filename}") from exc
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError(f"invalid checkpoint: {exc}") from exc
