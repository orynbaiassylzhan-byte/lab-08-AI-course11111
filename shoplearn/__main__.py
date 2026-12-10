from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
CHECKPOINT_VERSION = 1


class UserError(Exception):
    """Expected CLI, argument, checkpoint, or compatibility error."""


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _load_core() -> Any:
    for mod_name in ("lab08_core", "shoplearn.lab08_core"):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    raise UserError("lab08_core module not found")


def _validate_train_args(args: argparse.Namespace) -> None:
    if args.fee < 0:
        raise UserError("--fee must be an integer >= 0")
    if args.days < 1:
        raise UserError("--days must be an integer >= 1")
    if args.seed < 0:
        raise UserError("--seed must be an integer >= 0")
    if not (0.0 < args.alpha <= 1.0) or math.isnan(args.alpha):
        raise UserError("--alpha must be in (0, 1]")
    if math.isnan(args.half_life) or args.half_life <= 0.0:
        raise UserError("--half-life must be > 0 (or inf)")
    if not (0.0 <= args.epsilon <= 1.0) or math.isnan(args.epsilon):
        raise UserError("--epsilon must be in [0, 1]")


def _validate_compare_args(args: argparse.Namespace) -> None:
    if args.fee < 0:
        raise UserError("--fee must be an integer >= 0")
    if args.days < 1:
        raise UserError("--days must be an integer >= 1")
    if args.n_seeds < 2:
        raise UserError("--n-seeds must be an integer >= 2")


def _read_checkpoint(path_str: str, core: Any) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists() or not path.is_file():
        raise UserError(f"checkpoint file not found: {path_str}")
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise UserError(f"damaged or unreadable checkpoint file: {path_str}") from exc

    if not isinstance(data, dict):
        raise UserError("invalid checkpoint structure: root must be a JSON object")
    if data.get("version") != CHECKPOINT_VERSION:
        raise UserError(f"unsupported checkpoint version: {data.get('version')!r}")

    required = {
        "fee",
        "seed",
        "days_trained",
        "alpha",
        "half_life",
        "epsilon",
        "q",
        "visits",
        "env_state",
        "agent_rng_state",
    }
    if not required.issubset(data.keys()):
        raise UserError("checkpoint is missing required fields")

    try:
        q = np.asarray(data["q"], dtype="<f8")
        visits = np.asarray(data["visits"], dtype="<f8")
        params = core.ShopParams(order_fixed_cost=int(data["fee"]))
        expected_shape = (params.n_states, params.n_actions)
        if q.shape != expected_shape or visits.shape != expected_shape:
            raise UserError("checkpoint table dimensions do not match shop parameters")
        days_trained = int(data["days_trained"])
        if days_trained < 0:
            raise UserError("checkpoint days_trained must be non-negative")
    except UserError:
        raise
    except Exception as exc:
        raise UserError("checkpoint contains invalid numeric fields") from exc

    return data


def _write_checkpoint(path_str: str, payload: dict[str, Any]) -> None:
    path = Path(path_str)
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, default=_json_default),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except Exception as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise UserError(f"failed to write checkpoint: {path_str}") from exc


def _check_resume_match(ckpt: dict[str, Any], args: argparse.Namespace) -> None:
    if int(ckpt["fee"]) != int(args.fee):
        raise UserError("--fee does not match checkpoint")
    if int(ckpt["seed"]) != int(args.seed):
        raise UserError("--seed does not match checkpoint")
    if args.alpha is not None and not math.isclose(
        float(ckpt["alpha"]), float(args.alpha), rel_tol=0.0, abs_tol=1e-12
    ):
        raise UserError("--alpha does not match checkpoint")
    if args.half_life is not None:
        ck_hl = float(ckpt["half_life"])
        arg_hl = float(args.half_life)
        if math.isinf(ck_hl) or math.isinf(arg_hl):
            if math.isinf(ck_hl) != math.isinf(arg_hl):
                raise UserError("--half-life does not match checkpoint")
        elif not math.isclose(ck_hl, arg_hl, rel_tol=0.0, abs_tol=1e-12):
            raise UserError("--half-life does not match checkpoint")
    if args.epsilon is not None and not math.isclose(
        float(ckpt["epsilon"]), float(args.epsilon), rel_tol=0.0, abs_tol=1e-12
    ):
        raise UserError("--epsilon does not match checkpoint")


def _run_train(args: argparse.Namespace, core: Any) -> None:
    if args.fee is None or args.seed is None or args.days is None:
        raise UserError("--fee, --days, and --seed are required")
    if args.days < 1:
        raise UserError("--days must be an integer >= 1")
    if args.fee < 0:
        raise UserError("--fee must be an integer >= 0")
    if args.seed < 0:
        raise UserError("--seed must be an integer >= 0")

    params = core.ShopParams(order_fixed_cost=args.fee)
    mask = core.legal_mask(params)

    if args.resume is not None:
        ckpt = _read_checkpoint(args.resume, core)
        _check_resume_match(ckpt, args)
        alpha = float(ckpt["alpha"])
        half_life = float(ckpt["half_life"])
        epsilon = float(ckpt["epsilon"])
        days_trained = int(ckpt["days_trained"])
        q = np.asarray(ckpt["q"], dtype="<f8").copy()
        visits = np.asarray(ckpt["visits"], dtype="<f8").copy()

        env = core.InventoryEnv(params)
        try:
            env.set_state(ckpt["env_state"])
        except ValueError as exc:
            raise UserError(f"invalid environment state in checkpoint: {exc}") from exc

        agent_rng = np.random.default_rng()
        try:
            agent_rng.bit_generator.state = ckpt["agent_rng_state"]
        except Exception as exc:
            raise UserError("invalid RNG state in checkpoint") from exc

        env_snapshot = env.get_state()
        if env_snapshot["stock"] is None:
            env_seed, _ = np.random.SeedSequence(args.seed).spawn(2)
            state, _ = env.reset(seed=env_seed)
        else:
            state = int(env_snapshot["stock"])
    else:
        args.alpha = 0.5 if args.alpha is None else args.alpha
        args.half_life = 50.0 if args.half_life is None else args.half_life
        args.epsilon = 0.2 if args.epsilon is None else args.epsilon
        _validate_train_args(args)

        alpha = float(args.alpha)
        half_life = float(args.half_life)
        epsilon = float(args.epsilon)
        days_trained = 0

        env_seed, agent_seed = np.random.SeedSequence(args.seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = core.InventoryEnv(params)
        q = np.zeros(mask.shape, dtype="<f8")
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype="<f8")
        state, _ = env.reset(seed=env_seed)

    for _ in range(args.days):
        action = int(epsilon_greedy(q, int(state), epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step_size = alpha / (1.0 + float(visits[state, action]) / half_life)
        visits[state, action] += 1.0
        q_update(q, int(state), action, float(reward), int(next_state), step_size, GAMMA, mask)
        state = next_state
        days_trained += 1
        if terminated or truncated:
            state, _ = env.reset()

    serialized_hl = "inf" if math.isinf(half_life) else half_life
    payload = {
        "version": CHECKPOINT_VERSION,
        "fee": int(args.fee),
        "seed": int(args.seed),
        "days_trained": int(days_trained),
        "alpha": alpha,
        "half_life": serialized_hl,
        "epsilon": epsilon,
        "q": q.tolist(),
        "visits": visits.tolist(),
        "env_state": env.get_state(),
        "agent_rng_state": agent_rng.bit_generator.state,
    }
    _write_checkpoint(args.out, payload)


def _run_evaluate(args: argparse.Namespace, core: Any) -> None:
    ckpt = _read_checkpoint(args.checkpoint, core)
    fee = int(ckpt["fee"])
    seed = int(ckpt["seed"])
    days_trained = int(ckpt["days_trained"])
    q = np.asarray(ckpt["q"], dtype="<f8")

    params = core.ShopParams(order_fixed_cost=fee)
    mask = core.legal_mask(params)
    q_clean = np.where(mask, q, -np.inf)

    policy = core.greedy_policy(q_clean, mask, "Q-learning")
    score = float(core.score_policy(params, policy, GAMMA))
    vi_res = core.run_value_iteration(params, GAMMA, bellman_backup)
    optimum = float(vi_res.score)
    regret = float(optimum - score)
    policy_orders = [int(x) for x in policy.probs.argmax(axis=1).tolist()]
    q_sha256 = hashlib.sha256(np.ascontiguousarray(q_clean, dtype="<f8").tobytes()).hexdigest()

    output = {
        "days_trained": days_trained,
        "fee": fee,
        "seed": seed,
        "score": score,
        "optimum": optimum,
        "regret": regret,
        "policy": policy_orders,
        "q_sha256": q_sha256,
    }
    print(json.dumps(output))


def _run_compare(args: argparse.Namespace, core: Any) -> None:
    _validate_compare_args(args)
    params = core.ShopParams(order_fixed_cost=args.fee)
    seeds = tuple(range(args.n_seeds))
    cmp_res = core.compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=args.days,
        seeds=seeds,
    )
    routes = [
        {
            "route": str(row["route"]),
            "runs": int(row["runs"]),
            "regret_mean": float(row["regret_mean"]),
            "score_sd": float(row["score_sd"]),
        }
        for row in cmp_res.rows()
    ]
    output = {
        "fee": int(args.fee),
        "days": int(args.days),
        "n_seeds": int(args.n_seeds),
        "optimum": float(cmp_res.optimum),
        "routes": routes,
    }
    print(json.dumps(output))


class _QuietArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise UserError(message)


def _build_parser() -> argparse.ArgumentParser:
    parser = _QuietArgumentParser(prog="python -m shoplearn", add_help=True)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--fee", type=int, required=False, default=None)
    p_train.add_argument("--days", type=int, required=False, default=None)
    p_train.add_argument("--seed", type=int, required=False, default=None)
    p_train.add_argument("--out", type=str, required=True)
    p_train.add_argument("--resume", type=str, required=False, default=None)
    p_train.add_argument("--alpha", type=float, required=False, default=None)
    p_train.add_argument("--half-life", dest="half_life", type=float, required=False, default=None)
    p_train.add_argument("--epsilon", type=float, required=False, default=None)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("checkpoint", type=str)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--fee", type=int, required=True)
    p_cmp.add_argument("--days", type=int, required=True)
    p_cmp.add_argument("--n-seeds", dest="n_seeds", type=int, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        core = _load_core()
        if args.command == "train":
            _run_train(args, core)
        elif args.command == "evaluate":
            _run_evaluate(args, core)
        elif args.command == "compare":
            _run_compare(args, core)
        else:
            raise UserError(f"unknown command: {args.command}")
        return 0
    except SystemExit as exc:
        if exc.code in (0, None):
            return 0
        print(f"error: invalid arguments (exit code {exc.code})", file=sys.stderr)
        return 1
    except UserError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
