"""Command line interface for the shop learner."""
import argparse
import hashlib
import json
import sys

import numpy as np
from lab08_core import (ShopParams, compare_strategies, greedy_policy, score_policy,
                        run_value_iteration)
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA, DEFAULTS, Learner, load, save, validate_settings


def integer_at_least(minimum):
    def parse(value):
        number = int(value)
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return number
    return parse


def parser():
    result = argparse.ArgumentParser(prog="shoplearn")
    commands = result.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--fee", type=integer_at_least(0), required=True)
    train.add_argument("--days", type=integer_at_least(1), required=True)
    train.add_argument("--seed", type=integer_at_least(0), required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=float)
    train.add_argument("--half-life", type=float)
    train.add_argument("--epsilon", type=float)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("file")
    compare = commands.add_parser("compare")
    compare.add_argument("--fee", type=integer_at_least(0), required=True)
    compare.add_argument("--days", type=integer_at_least(1), required=True)
    compare.add_argument("--n-seeds", type=integer_at_least(2), required=True)
    return result


def train_command(args):
    if args.resume:
        learner = load(args.resume)
        for name in ("fee", "seed", *DEFAULTS):
            value = getattr(args, name)
            if value is not None and value != learner.settings[name]:
                raise ValueError(f"resume setting mismatch: {name}")
    else:
        settings = {"fee": args.fee, "seed": args.seed}
        settings.update({name: default if getattr(args, name) is None else getattr(args, name)
                         for name, default in DEFAULTS.items()})
        validate_settings(settings)
        learner = Learner(settings)
    learner.train(args.days)
    save(learner, args.out)


def evaluate_command(args):
    learner = load(args.file)
    policy = greedy_policy(learner.q, learner.mask)
    score = score_policy(learner.params, policy, GAMMA)
    optimum = run_value_iteration(learner.params, GAMMA, bellman_backup).score
    q_bytes = np.ascontiguousarray(learner.q, dtype="<f8").tobytes()
    return {"days_trained": learner.days, "fee": learner.settings["fee"],
            "seed": learner.settings["seed"], "score": score, "optimum": optimum,
            "regret": optimum - score, "policy": policy.probs.argmax(axis=1).tolist(),
            "q_sha256": hashlib.sha256(q_bytes).hexdigest()}


def compare_command(args):
    comparison = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)))
    routes = comparison.rows()
    for row in routes:
        row.pop("seconds_per_run")  # Wall-clock timing is not deterministic.
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": comparison.optimum, "routes": routes}


def main():
    args = parser().parse_args()
    try:
        if args.command == "train":
            train_command(args)
        else:
            output = evaluate_command(args) if args.command == "evaluate" else compare_command(args)
            print(json.dumps(output, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, OverflowError, ArithmeticError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
