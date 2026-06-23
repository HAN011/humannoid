#!/usr/bin/env python3
"""Causal DR experiment entry points.

Subcommands:
- plan: generate experiment assets and shell command lists.
- train: launch training with a selected DR profile.
- screen: evaluate interventional sensitivity on a checkpoint.
- eval: evaluate a checkpoint under ID/OOD scenarios.

Runtime Isaac Gym imports are intentionally deferred until a subcommand that
needs simulation actually runs.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humanoid.experiments.causal_dr import (
    BOOTSTRAP_RANKING,
    CANDIDATE_PARAMS,
    build_run_name,
    build_train_profile,
    describe_profile,
    load_ranking_file,
    parse_subset_arg,
    write_plan_artifacts,
)


def _set_attr_path(obj: Any, attr_path: str, value: Any) -> None:
    current = obj
    parts = attr_path.split(".")
    for part in parts[:-1]:
        current = getattr(current, part)
    setattr(current, parts[-1], value)


def _configure_domain_rand(env_cfg: Any, profile: dict[str, Any]) -> None:
    dr = env_cfg.domain_rand
    active = set(profile["active_params"])
    for param in CANDIDATE_PARAMS:
        if param.toggle_attr is not None:
            setattr(dr, param.toggle_attr, param.name in active)
        setattr(dr, param.value_attr, profile["scaled_values"][param.name])
    dr.push_robots = profile["push_training"]
    env_cfg.noise.add_noise = profile["add_noise"]
    env_cfg.terrain.mesh_type = profile["terrain"]
    env_cfg.terrain.curriculum = profile["terrain_curriculum"]


def _candidate_param(name: str) -> Any:
    for param in CANDIDATE_PARAMS:
        if param.name == name:
            return param
    raise ValueError(f"Unsupported DR parameter: {name}")


def _set_if_present(obj: Any, attr: str, value: Any) -> None:
    if hasattr(obj, attr):
        setattr(obj, attr, value)


def _reset_domain_rand_to_nominal(env_cfg: Any, terrain: str = "plane") -> None:
    """Set a method-independent nominal evaluation baseline."""
    nominal = build_train_profile(
        method="no_dr",
        difficulty=0.0,
        terrain=terrain,
        terrain_curriculum=False,
        push_training=False,
        add_noise=True,
    )
    _configure_domain_rand(env_cfg, nominal)
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.action_delay = 0.0
    env_cfg.domain_rand.action_noise = 0.0
    env_cfg.noise.add_noise = True
    _set_if_present(env_cfg.noise, "curriculum", False)
    _set_if_present(env_cfg.noise, "noise_level", 0.5)
    env_cfg.terrain.curriculum = False


def _set_fixed_domain_param(env_cfg: Any, name: str, value: float) -> None:
    """Apply a deterministic held-out value using the existing DR plumbing."""
    param = _candidate_param(name)
    dr = env_cfg.domain_rand
    if param.toggle_attr is not None:
        setattr(dr, param.toggle_attr, True)
        setattr(dr, param.value_attr, [float(value), float(value)])
    else:
        setattr(dr, param.value_attr, float(value))


def _domain_rand_summary(env_cfg: Any) -> dict[str, Any]:
    dr = env_cfg.domain_rand
    keys = [
        "randomize_friction",
        "friction_range",
        "randomize_restitution",
        "restitution_range",
        "randomize_base_mass",
        "added_mass_range",
        "randomize_com_displacement",
        "com_displacement_range",
        "randomize_joint_friction",
        "joint_friction_range",
        "randomize_joint_armature",
        "joint_armature_range",
        "randomize_joint_pos_bias",
        "joint_pos_bias_range",
        "randomize_joint_kp",
        "joint_kp_range",
        "randomize_joint_kd",
        "joint_kd_range",
        "push_robots",
        "push_duration",
        "max_push_vel_xy",
        "max_push_ang_vel",
        "action_delay",
        "action_noise",
    ]
    return {key: deepcopy(getattr(dr, key)) for key in keys if hasattr(dr, key)}


def _eval_scenario_summary(env_cfg: Any, scenario: str) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "seed": getattr(env_cfg, "seed", None),
        "terrain": {
            "mesh_type": env_cfg.terrain.mesh_type,
            "curriculum": env_cfg.terrain.curriculum,
            "num_rows": getattr(env_cfg.terrain, "num_rows", None),
            "num_cols": getattr(env_cfg.terrain, "num_cols", None),
            "terrain_proportions": deepcopy(getattr(env_cfg.terrain, "terrain_proportions", None)),
        },
        "noise": {
            "add_noise": env_cfg.noise.add_noise,
            "noise_level": getattr(env_cfg.noise, "noise_level", None),
            "curriculum": getattr(env_cfg.noise, "curriculum", None),
        },
        "domain_rand": _domain_rand_summary(env_cfg),
    }


def _apply_eval_scenario(env_cfg: Any, scenario: str) -> None:
    scenario = scenario.lower()
    _reset_domain_rand_to_nominal(env_cfg, terrain="plane")
    if scenario == "id":
        env_cfg.terrain.mesh_type = "plane"
        env_cfg.terrain.curriculum = False
        env_cfg.terrain.num_rows = 5
        env_cfg.terrain.num_cols = 5
        env_cfg.domain_rand.push_robots = False
        env_cfg.noise.add_noise = True
        _set_if_present(env_cfg.noise, "noise_level", 0.5)
        return
    if scenario == "mixed":
        env_cfg.terrain.mesh_type = "trimesh"
        env_cfg.terrain.curriculum = False
        env_cfg.terrain.num_rows = 10
        env_cfg.terrain.num_cols = 10
        env_cfg.terrain.terrain_proportions = [0.25, 0.25, 0.3, 0.1, 0.1, 0, 0]
        _set_fixed_domain_param(env_cfg, "friction", 0.08)
        _set_fixed_domain_param(env_cfg, "base_mass", 6.0)
        _set_fixed_domain_param(env_cfg, "action_delay", 0.55)
        _set_fixed_domain_param(env_cfg, "action_noise", 0.025)
        env_cfg.domain_rand.push_robots = False
        env_cfg.noise.add_noise = True
        _set_if_present(env_cfg.noise, "noise_level", 0.6)
        return
    if scenario == "stress":
        env_cfg.terrain.mesh_type = "trimesh"
        env_cfg.terrain.curriculum = False
        env_cfg.terrain.num_rows = 12
        env_cfg.terrain.num_cols = 12
        env_cfg.terrain.terrain_proportions = [0.2, 0.3, 0.3, 0.1, 0.1, 0, 0]
        _set_fixed_domain_param(env_cfg, "friction", 0.05)
        _set_fixed_domain_param(env_cfg, "base_mass", 8.0)
        _set_fixed_domain_param(env_cfg, "base_com_displacement", 0.07)
        _set_fixed_domain_param(env_cfg, "joint_friction", 1.7)
        _set_fixed_domain_param(env_cfg, "action_delay", 0.65)
        _set_fixed_domain_param(env_cfg, "action_noise", 0.035)
        env_cfg.domain_rand.push_robots = True
        env_cfg.domain_rand.push_duration = [0.1, 0.15, 0.2, 0.25]
        env_cfg.domain_rand.max_push_vel_xy = 0.35
        env_cfg.domain_rand.max_push_ang_vel = 0.6
        env_cfg.noise.add_noise = True
        _set_if_present(env_cfg.noise, "noise_level", 0.8)
        return
    raise ValueError(f"Unsupported scenario: {scenario}")


def _apply_single_param_ood(env_cfg: Any, param_name: str, value: float, terrain: str = "plane") -> None:
    """Evaluate one held-out DR dimension from a clean nominal baseline."""
    _reset_domain_rand_to_nominal(env_cfg, terrain=terrain)
    env_cfg.terrain.mesh_type = terrain
    env_cfg.terrain.curriculum = False
    if terrain == "trimesh":
        env_cfg.terrain.num_rows = 10
        env_cfg.terrain.num_cols = 10
        env_cfg.terrain.terrain_proportions = [0.25, 0.25, 0.3, 0.1, 0.1, 0, 0]
    else:
        env_cfg.terrain.num_rows = 5
        env_cfg.terrain.num_cols = 5
    _set_fixed_domain_param(env_cfg, param_name, value)
    env_cfg.domain_rand.push_robots = False


def _load_env_and_runner_modules():
    import humanoid.envs  # noqa: F401
    from humanoid.utils import get_args, task_registry

    return get_args, task_registry


def _build_runtime_args(
    task: str,
    headless: bool,
    num_envs: Optional[int],
    seed: Optional[int],
    max_iterations: Optional[int],
    resume: bool = False,
    load_run: Optional[str] = None,
    checkpoint: Optional[int] = None,
) -> Any:
    get_args, _ = _load_env_and_runner_modules()
    original_argv = list(sys.argv)
    try:
        sys.argv = [original_argv[0]]
        cli_args = get_args()
    finally:
        sys.argv = original_argv
    cli_args.task = task
    cli_args.headless = headless
    if num_envs is not None:
        cli_args.num_envs = num_envs
    if seed is not None:
        cli_args.seed = seed
    if max_iterations is not None:
        cli_args.max_iterations = max_iterations
    cli_args.resume = resume
    if load_run is not None:
        cli_args.load_run = load_run
    if checkpoint is not None:
        cli_args.checkpoint = checkpoint
    return cli_args


def _ranking_from_args(args: argparse.Namespace) -> list[str]:
    if args.ranking_file:
        return load_ranking_file(args.ranking_file)
    return list(BOOTSTRAP_RANKING)


def _prepare_cfgs(
    task: str,
    headless: bool,
    num_envs: Optional[int],
    seed: Optional[int],
    max_iterations: Optional[int],
    resume: bool = False,
    load_run: Optional[str] = None,
    checkpoint: Optional[int] = None,
) -> tuple[Any, Any, Any]:
    _, task_registry = _load_env_and_runner_modules()
    env_cfg, train_cfg = task_registry.get_cfgs(name=task)
    env_cfg = deepcopy(env_cfg)
    train_cfg = deepcopy(train_cfg)
    args = _build_runtime_args(task, headless, num_envs, seed, max_iterations, resume, load_run, checkpoint)
    if seed is not None:
        env_cfg.seed = seed
        train_cfg.seed = seed
    return env_cfg, train_cfg, args


def _apply_live_domain_rand(env: Any) -> None:
    for env_id, (env_handle, actor_handle) in enumerate(zip(env.envs, env.actor_handles)):
        shape_props = env.gym.get_actor_rigid_shape_properties(env_handle, actor_handle)
        for prop in shape_props:
            if env.cfg.domain_rand.randomize_friction:
                prop.friction = float(env.friction_coeffs[env_id].item())
            if env.cfg.domain_rand.randomize_restitution:
                prop.restitution = float(env.restitution_coeffs[env_id].item())
        env.gym.set_actor_rigid_shape_properties(env_handle, actor_handle, shape_props)

        dof_props = env.gym.get_actor_dof_properties(env_handle, actor_handle)
        for i in range(env.num_dof):
            if env.cfg.domain_rand.randomize_joint_friction:
                dof_props["friction"][i] = (
                    env.original_friction[i] * env.joint_friction_coeffs[env_id, i]
                ).item()
            else:
                dof_props["friction"][i] = env.original_friction[i].item()
            if env.cfg.domain_rand.randomize_joint_armature:
                dof_props["armature"][i] = (
                    env.original_armature[i] * env.joint_armature_coeffs[env_id, i]
                ).item()
            else:
                dof_props["armature"][i] = env.original_armature[i].item()
        env.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)

        body_props = env.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
        if env.cfg.domain_rand.randomize_base_mass:
            body_props[0].mass = env.original_base_mass + env.base_mass_coeffs[env_id].item()
        else:
            body_props[0].mass = env.original_base_mass
        if env.cfg.domain_rand.randomize_com_displacement:
            body_props[0].com.x = env.original_base_com[0] + env.base_com_coeffs[env_id, 0].item()
            body_props[0].com.y = env.original_base_com[1] + env.base_com_coeffs[env_id, 1].item()
            body_props[0].com.z = env.original_base_com[2] + env.base_com_coeffs[env_id, 2].item()
        else:
            body_props[0].com.x = env.original_base_com[0]
            body_props[0].com.y = env.original_base_com[1]
            body_props[0].com.z = env.original_base_com[2]
        env.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)


def _reset_after_domain_rand(env: Any) -> None:
    env.init_domain_randomization()
    _apply_live_domain_rand(env)
    env.reset()


def cmd_plan(args: argparse.Namespace) -> int:
    written = write_plan_artifacts(args.output_dir, command_prefix=args.command_prefix)
    payload = {name: str(path) for name, path in written.items()}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_describe(args: argparse.Namespace) -> int:
    ranking = _ranking_from_args(args)
    subset = parse_subset_arg(args.subset)
    profile = build_train_profile(
        method=args.method,
        k=args.k,
        ranking=ranking,
        subset=subset,
        random_seed=args.seed,
        difficulty=args.difficulty,
        terrain=args.terrain,
        terrain_curriculum=args.terrain_curriculum,
        push_training=args.push_training,
        add_noise=not args.disable_noise,
    )
    print(json.dumps(describe_profile(profile), indent=2, ensure_ascii=False))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    ranking = _ranking_from_args(args)
    subset = parse_subset_arg(args.subset)
    profile = build_train_profile(
        method=args.method,
        k=args.k,
        ranking=ranking,
        subset=subset,
        random_seed=args.seed,
        difficulty=args.difficulty,
        terrain=args.terrain,
        terrain_curriculum=args.terrain_curriculum,
        push_training=args.push_training,
        add_noise=not args.disable_noise,
    )
    env_cfg, train_cfg, runtime_args = _prepare_cfgs(
        task=args.task,
        headless=args.headless,
        num_envs=args.num_envs,
        seed=args.seed,
        max_iterations=args.max_iterations,
        resume=args.resume,
        load_run=args.load_run,
        checkpoint=args.checkpoint,
    )
    _configure_domain_rand(env_cfg, profile)
    if args.learning_rate is not None:
        train_cfg.algorithm.learning_rate = args.learning_rate
    if args.entropy_coef is not None:
        train_cfg.algorithm.entropy_coef = args.entropy_coef
    if args.symm_loss_coef is not None:
        train_cfg.algorithm.symm_loss_coef = args.symm_loss_coef
    if args.experiment_name:
        train_cfg.runner.experiment_name = args.experiment_name
    else:
        train_cfg.runner.experiment_name = f"causal_dr_{args.method}"
    if args.run_name:
        train_cfg.runner.run_name = args.run_name
    else:
        train_cfg.runner.run_name = build_run_name(
            method=args.method,
            stage=args.stage,
            seed=args.seed,
            k=None if args.method in {"no_dr", "full_dr"} else args.k,
            difficulty=args.difficulty,
            terrain=args.terrain,
        )

    _, task_registry = _load_env_and_runner_modules()
    env, _ = task_registry.make_env(name=args.task, args=runtime_args, env_cfg=env_cfg)
    from humanoid.utils import set_seed

    set_seed(train_cfg.seed)
    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=runtime_args,
        train_cfg=train_cfg,
    )
    if args.resume and args.checkpoint is not None:
        runner.current_learning_iteration = args.checkpoint
    remaining_iterations = train_cfg.runner.max_iterations - runner.current_learning_iteration
    if remaining_iterations <= 0:
        print(
            f"[train] checkpoint is already at iteration {runner.current_learning_iteration}; "
            f"target is {train_cfg.runner.max_iterations}. Nothing to do."
        )
        return 0
    runner.learn(num_learning_iterations=remaining_iterations, init_at_random_ep_len=True)
    return 0


def _load_policy_from_checkpoint(
    task: str,
    checkpoint_path: str,
    headless: bool,
    num_envs: int,
    seed: int,
    terrain: str,
    scenario: Optional[str] = None,
    ood_param: Optional[str] = None,
    ood_value: Optional[float] = None,
    ood_terrain: str = "plane",
) -> tuple[Any, Any, Any]:
    env_cfg, train_cfg, runtime_args = _prepare_cfgs(
        task=task,
        headless=headless,
        num_envs=num_envs,
        seed=seed,
        max_iterations=1,
    )
    env_cfg.terrain.mesh_type = terrain
    env_cfg.terrain.curriculum = False
    env_cfg.env.num_envs = num_envs
    if scenario:
        _apply_eval_scenario(env_cfg, scenario)
    if ood_param is not None:
        if ood_value is None:
            raise ValueError("--ood-value is required when --ood-param is set")
        _apply_single_param_ood(env_cfg, ood_param, ood_value, terrain=ood_terrain)
    scenario_label = f"ood_{ood_param}_{ood_value:g}" if ood_param is not None else (scenario or terrain)
    scenario_summary = _eval_scenario_summary(env_cfg, scenario_label)
    _, task_registry = _load_env_and_runner_modules()
    env, _ = task_registry.make_env(name=task, args=runtime_args, env_cfg=env_cfg)
    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=task,
        args=runtime_args,
        train_cfg=train_cfg,
        log_root=None,
    )
    runner.load(checkpoint_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)
    return env, runner, policy, scenario_summary


def _apply_fixed_command(env: Any, fixed_command: Optional[tuple[float, float, float, float]]) -> None:
    if fixed_command is None:
        return
    env.commands[:, 0] = fixed_command[0]
    env.commands[:, 1] = fixed_command[1]
    env.commands[:, 2] = fixed_command[2]
    if env.commands.shape[1] > 3:
        env.commands[:, 3] = fixed_command[3]


def _rollout_metrics(
    env: Any,
    policy: Any,
    target_episodes: int,
    fixed_command: Optional[tuple[float, float, float, float]] = None,
) -> dict[str, float]:
    import torch

    obs = env.get_observations()
    cur_reward = torch.zeros(env.num_envs, device=env.device)
    cur_tracking = torch.zeros(env.num_envs, device=env.device)
    cur_length = torch.zeros(env.num_envs, device=env.device)
    episode_rewards = []
    episode_tracking = []
    episode_survival = []
    episode_falls = []
    max_steps = max(int(env.max_episode_length) * max(1, target_episodes), int(env.max_episode_length))

    for _ in range(max_steps):
        _apply_fixed_command(env, fixed_command)
        with torch.no_grad():
            actions = policy(obs.detach())
            obs, _, rewards, dones, infos = env.step(actions.detach())
        obs = obs.to(env.device)
        cur_reward += rewards
        tracking_error = torch.norm(env.commands[:, :2] - env.base_lin_vel[:, :2], dim=1)
        cur_tracking += tracking_error
        cur_length += 1
        if torch.any(dones > 0):
            done_mask = (dones > 0).bool()
            timeout_mask = infos.get("time_outs", torch.zeros_like(done_mask)).bool()
            done_ids = done_mask.nonzero(as_tuple=False).flatten()
            lengths = torch.clamp(cur_length[done_ids], min=1.0)
            episode_rewards.extend(cur_reward[done_ids].detach().cpu().tolist())
            episode_tracking.extend((cur_tracking[done_ids] / lengths).detach().cpu().tolist())
            episode_survival.extend((lengths * env.dt).detach().cpu().tolist())
            episode_falls.extend((~timeout_mask[done_ids]).float().detach().cpu().tolist())
            cur_reward[done_ids] = 0.0
            cur_tracking[done_ids] = 0.0
            cur_length[done_ids] = 0.0
        if len(episode_rewards) >= target_episodes:
            break

    if not episode_rewards:
        lengths = torch.clamp(cur_length, min=1.0)
        episode_rewards = cur_reward.detach().cpu().tolist()
        episode_tracking = (cur_tracking / lengths).detach().cpu().tolist()
        episode_survival = (lengths * env.dt).detach().cpu().tolist()
        episode_falls = [0.0 for _ in episode_rewards]

    episode_rewards = episode_rewards[:target_episodes]
    episode_tracking = episode_tracking[:target_episodes]
    episode_survival = episode_survival[:target_episodes]
    episode_falls = episode_falls[:target_episodes]

    return {
        "mean_episode_reward": float(sum(episode_rewards) / len(episode_rewards)),
        "mean_tracking_error": float(sum(episode_tracking) / len(episode_tracking)),
        "fall_rate": float(sum(episode_falls) / len(episode_falls)),
        "mean_survival_time": float(sum(episode_survival) / len(episode_survival)),
        "completed_episodes": int(len(episode_rewards)),
        "num_envs": int(env.num_envs),
        "max_steps": int(max_steps),
    }


def cmd_screen(args: argparse.Namespace) -> int:
    ranking = _ranking_from_args(args)
    env, _, policy, _ = _load_policy_from_checkpoint(
        task=args.task,
        checkpoint_path=args.checkpoint_path,
        headless=args.headless,
        num_envs=args.num_envs,
        seed=args.seed,
        terrain=args.terrain,
    )
    nominal_profile = build_train_profile(
        method="no_dr",
        k=args.k,
        ranking=ranking,
        difficulty=0.0,
        terrain=args.terrain,
        push_training=args.push_training,
        add_noise=not args.disable_noise,
    )
    _configure_domain_rand(env.cfg, nominal_profile)
    _reset_after_domain_rand(env)
    baseline = _rollout_metrics(env, policy, args.episodes)

    results = []
    for param in CANDIDATE_PARAMS:
        subset_profile = build_train_profile(
            method="causal_subset",
            k=1,
            subset=[param.name],
            ranking=ranking,
            difficulty=args.difficulty,
            terrain=args.terrain,
            push_training=args.push_training,
            add_noise=not args.disable_noise,
        )
        _configure_domain_rand(env.cfg, subset_profile)
        _reset_after_domain_rand(env)
        metrics = _rollout_metrics(env, policy, args.episodes)
        reward_drop = max(0.0, baseline["mean_episode_reward"] - metrics["mean_episode_reward"])
        tracking_increase = max(0.0, metrics["mean_tracking_error"] - baseline["mean_tracking_error"])
        fall_increase = max(0.0, metrics["fall_rate"] - baseline["fall_rate"])
        survival_drop = max(0.0, baseline["mean_survival_time"] - metrics["mean_survival_time"])
        score = (
            0.4 * reward_drop
            + 0.3 * tracking_increase
            + 0.2 * fall_increase
            + 0.1 * survival_drop
        )
        results.append(
            {
                "param": param.name,
                "score": round(float(score), 6),
                "reward_drop": round(float(reward_drop), 6),
                "tracking_error_increase": round(float(tracking_increase), 6),
                "fall_rate_increase": round(float(fall_increase), 6),
                "survival_drop": round(float(survival_drop), 6),
                "metrics": metrics,
            }
        )

    results.sort(key=lambda item: item["score"], reverse=True)
    payload = {
        "task": args.task,
        "checkpoint_path": args.checkpoint_path,
        "terrain": args.terrain,
        "episodes": args.episodes,
        "difficulty": args.difficulty,
        "baseline": baseline,
        "ranking": results,
        "ranked_params": [item["param"] for item in results],
    }
    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.ranking_out:
        ranking_payload = {
            "metadata": {
                "source": "stage1_screening",
                "checkpoint_path": args.checkpoint_path,
                "terrain": args.terrain,
            },
            "ranking": [{"param": item["param"], "score": item["score"]} for item in results],
        }
        Path(args.ranking_out).write_text(
            json.dumps(ranking_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    env, _, policy, scenario_config = _load_policy_from_checkpoint(
        task=args.task,
        checkpoint_path=args.checkpoint_path,
        headless=args.headless,
        num_envs=args.num_envs,
        seed=args.seed,
        terrain="plane" if args.scenario == "id" else "trimesh",
        scenario=args.scenario,
        ood_param=args.ood_param,
        ood_value=args.ood_value,
        ood_terrain=args.ood_terrain,
    )
    fixed_command = None
    if args.fixed_command_x is not None:
        fixed_command = (
            args.fixed_command_x,
            args.fixed_command_y,
            args.fixed_command_yaw,
            args.fixed_command_heading,
        )
    metrics = _rollout_metrics(env, policy, args.episodes, fixed_command=fixed_command)
    payload = {
        "task": args.task,
        "checkpoint_path": args.checkpoint_path,
        "scenario": args.scenario,
        "ood_param": args.ood_param,
        "ood_value": args.ood_value,
        "ood_terrain": args.ood_terrain,
        "scenario_config": scenario_config,
        "fixed_command": fixed_command,
        "episodes": args.episodes,
        "metrics": metrics,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Causal DR experiment helper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="Generate experiment assets and command lists")
    plan_parser.add_argument("--output-dir", default="experiments/causal_dr")
    plan_parser.add_argument("--command-prefix", default="")
    plan_parser.set_defaults(func=cmd_plan)

    describe_parser = subparsers.add_parser("describe", help="Describe a DR profile without importing Isaac Gym")
    describe_parser.add_argument("--method", required=True)
    describe_parser.add_argument("--k", type=int, default=4)
    describe_parser.add_argument("--difficulty", type=float, default=1.0)
    describe_parser.add_argument("--terrain", default="plane")
    describe_parser.add_argument("--terrain-curriculum", action="store_true")
    describe_parser.add_argument("--push-training", action="store_true")
    describe_parser.add_argument("--disable-noise", action="store_true")
    describe_parser.add_argument("--subset", default="")
    describe_parser.add_argument("--ranking-file")
    describe_parser.add_argument("--seed", type=int, default=1)
    describe_parser.set_defaults(func=cmd_describe)

    common_runtime = argparse.ArgumentParser(add_help=False)
    common_runtime.add_argument("--task", default="miao_armhalf_ppo")
    common_runtime.add_argument("--headless", action="store_true")
    common_runtime.add_argument("--num-envs", type=int, default=2048)
    common_runtime.add_argument("--seed", type=int, default=1)
    common_runtime.add_argument("--terrain", default="plane")

    train_parser = subparsers.add_parser("train", parents=[common_runtime], help="Train with a selected DR profile")
    train_parser.add_argument("--method", required=True)
    train_parser.add_argument("--stage", default="sX")
    train_parser.add_argument("--k", type=int, default=4)
    train_parser.add_argument("--difficulty", type=float, default=1.0)
    train_parser.add_argument("--terrain-curriculum", action="store_true")
    train_parser.add_argument("--push-training", action="store_true")
    train_parser.add_argument("--disable-noise", action="store_true")
    train_parser.add_argument("--subset", default="")
    train_parser.add_argument("--ranking-file")
    train_parser.add_argument("--max-iterations", type=int, default=1500)
    train_parser.add_argument("--experiment-name", default="")
    train_parser.add_argument("--run-name", default="")
    train_parser.add_argument("--resume", action="store_true")
    train_parser.add_argument("--load-run")
    train_parser.add_argument("--checkpoint", type=int)
    train_parser.add_argument("--learning-rate", type=float)
    train_parser.add_argument("--entropy-coef", type=float)
    train_parser.add_argument("--symm-loss-coef", type=float)
    train_parser.set_defaults(func=cmd_train)

    screen_parser = subparsers.add_parser("screen", parents=[common_runtime], help="Sensitivity screening for a checkpoint")
    screen_parser.add_argument("--checkpoint-path", required=True)
    screen_parser.add_argument("--episodes", type=int, default=24)
    screen_parser.add_argument("--difficulty", type=float, default=1.0)
    screen_parser.add_argument("--push-training", action="store_true")
    screen_parser.add_argument("--disable-noise", action="store_true")
    screen_parser.add_argument("--k", type=int, default=4)
    screen_parser.add_argument("--ranking-file")
    screen_parser.add_argument("--output")
    screen_parser.add_argument("--ranking-out")
    screen_parser.set_defaults(func=cmd_screen)

    eval_parser = subparsers.add_parser("eval", parents=[common_runtime], help="Evaluate a checkpoint under a scenario")
    eval_parser.add_argument("--checkpoint-path", required=True)
    eval_parser.add_argument("--episodes", type=int, default=32)
    eval_parser.add_argument("--scenario", choices=["id", "mixed", "stress"], default="mixed")
    eval_parser.add_argument("--ood-param", choices=[param.name for param in CANDIDATE_PARAMS])
    eval_parser.add_argument("--ood-value", type=float)
    eval_parser.add_argument("--ood-terrain", choices=["plane", "trimesh"], default="plane")
    eval_parser.add_argument("--fixed-command-x", type=float)
    eval_parser.add_argument("--fixed-command-y", type=float, default=0.0)
    eval_parser.add_argument("--fixed-command-yaw", type=float, default=0.0)
    eval_parser.add_argument("--fixed-command-heading", type=float, default=0.0)
    eval_parser.add_argument("--output")
    eval_parser.set_defaults(func=cmd_eval)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
