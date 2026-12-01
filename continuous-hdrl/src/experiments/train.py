"""Training loop and experiment setup; visualization is run separately."""

import importlib
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from hdrl.core import AgentLike, EnvLike
from hdrl.agents import flatsac, hdsac

from . import recorder
from .callbacks import NullCallback, TrainingCallback


class Sampler:
    """Keep the training episode state across evaluation calls."""

    def __init__(self):
        self.need_reset = True

    def step(self, env: EnvLike, agent: AgentLike):
        if self.need_reset:
            result = env.reset()
            self.state = result.state
            self.observation = result.observation
            self.context = agent.reset(self.observation, evaluate=False)
            self.need_reset = False
        action, next_context = agent.predict(
            self.observation, self.context, evaluate=False
        )
        result = env.step(self.state, action)
        agent.collect(
            self.observation, action, result.observation,
            result.reward, result.discount, next_context,
        )
        if result.status.is_end:
            end_episode = getattr(agent, "end_episode", None)
            if callable(end_episode):
                end_episode()
        self.need_reset = result.status.is_end
        self.observation = result.observation
        self.state = result.state
        self.context = next_context
        return result.status, result.reward.sum()


def evaluate(env: EnvLike, agent: AgentLike, num_episodes: int, max_steps: int):
    """Return reward, episode length, and success statistics without learning."""
    ep_rews = np.zeros(num_episodes, dtype=np.float32)
    ep_lens = np.zeros(num_episodes, dtype=np.float32)
    num_success = 0
    for episode in range(num_episodes):
        st = env.reset()
        ctx = agent.reset(st.observation, evaluate=True)
        for _ in range(max_steps):
            action, ctx = agent.predict(st.observation, ctx, evaluate=True)
            st = env.step(st.state, action)
            ep_rews[episode] += st.reward.sum()
            ep_lens[episode] += 1
            if st.status.is_end:
                break
        num_success += 1 if st.status.is_success else 0
    ep_rew_mean = ep_rews.mean()
    ep_rew_std = ep_rews.std()
    ep_len_mean = ep_lens.mean()
    ep_len_std = ep_lens.std()
    success_rate = num_success / num_episodes
    return ep_rew_mean, ep_rew_std, ep_len_mean, ep_len_std, num_success, success_rate


def learn(
    env: EnvLike,
    agent: AgentLike,
    config: dict,
    verbose: int = 0,
    callback=None,
):
    """Collect experience and train, notifying the callback at each step."""
    total_timesteps = config.get("total_timesteps", 1_000_000)
    eval_episodes = config.get("eval_episodes", 100)
    eval_interval = config.get("eval_interval", 10_000)
    eval_maxsteps = config.get("eval_maxsteps", 1_000)
    for name, value in (
        ("total_timesteps", total_timesteps), ("eval_episodes", eval_episodes),
        ("eval_interval", eval_interval), ("eval_maxsteps", eval_maxsteps),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    callback = NullCallback() if callback is None else callback
    timestep = 0
    train_recorder = recorder.TrainRecorder()
    evaluate_recorder = recorder.EvaluateRecorder(
        num_episodes=eval_episodes, max_steps=eval_maxsteps
    )
    sampler = Sampler()
    losses_last = 0.0

    while timestep < total_timesteps:
        status, reward = sampler.step(env, agent)
        train_recorder.add(timestep, status, reward)

        if timestep % eval_interval == 0:
            evaluate_results = evaluate(env, agent, eval_episodes, eval_maxsteps)
            ep_rew_mean, ep_len_mean, success_rate = evaluate_recorder.add(
                timestep, evaluate_results
            )
            on_evaluate = getattr(callback, "on_evaluate", None)
            if callable(on_evaluate):
                on_evaluate(timestep, agent, evaluate_results)
            if verbose >= 1:
                print(
                    f"timestep={timestep}: reward_mean={ep_rew_mean:6.2f}, "
                    f"length_mean={ep_len_mean:6.2f}, "
                    f"success_rate={success_rate:6.2f}, losses={losses_last:6.2f}"
                )

        losses = agent.learn()
        callback(timestep, status, agent, losses)
        if losses is not None:
            losses_last = sum(losses.values())
        timestep += 1
    on_train_end = getattr(callback, "on_train_end", None)
    if callable(on_train_end):
        on_train_end(timestep - 1, agent)
    return train_recorder.df(), evaluate_recorder.df()


def dateid() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def set_seeds(base_seed: int) -> dict[str, int]:
    """Generate reproducible seeds and initialize global RNGs."""
    seed_sequence = np.random.SeedSequence(base_seed)
    python_seed, numpy_seed, torch_seed = [
        int(seed)
        for seed in seed_sequence.generate_state(3, dtype=np.uint32)
    ]
    random.seed(python_seed)
    np.random.seed(numpy_seed)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)
    return {
        "python": python_seed,
        "numpy": numpy_seed,
        "torch": torch_seed,
    }


def save_agent(config: dict, agent, path: Path):
    print(f"save trained checkpoint: {path}")
    torch.save({"config": config, "agent": agent.state_dict()}, path)


def run_train(
    config_path: str,
    base_seed: int,
    total_timesteps: int,
    verbose: int,
    output: str,
    checkpoint: str = "best",
):
    with open(config_path, "rb") as file:
        config = json.load(file)
    suite_name = config["meta"]["suite_name"]
    experiment_name = config["meta"]["experiment_name"]

    config["base_seed"] = base_seed
    config["seed"] = set_seeds(base_seed)
    if total_timesteps > 0:
        config["learn"]["total_timesteps"] = total_timesteps
    timestamp = dateid()
    config["meta"]["timestamp"] = timestamp

    env_module = importlib.import_module(f"hdrl.envs.{config['env_name']}")
    env: EnvLike = env_module.Environment(config.get("env_config"))
    if config["agent_name"] == "hdsac":
        agent = hdsac.build(env.spec, config["agent"])
    elif config["agent_name"] == "flatsac":
        agent = flatsac.build(env.spec, config["agent"])
    else:
        raise ValueError(f"Unknown agent: {config['agent_name']}")

    print(f"suite: '{suite_name}', experiment: '{experiment_name}'")
    print(
        f"start experiments. timestamp='{timestamp}', "
        f"base_seed='{base_seed}'."
    )

    run_root_path = (
        Path(output) / suite_name / experiment_name / f"seed{base_seed}"
    )
    run_root_path.mkdir(parents=True, exist_ok=True)
    config_save_path = run_root_path / "config.json"
    with config_save_path.open("w") as file:
        json.dump(config, file, indent=2)

    callback = TrainingCallback(
        run_root_path, agent, config=config, checkpoint_mode=checkpoint,
    )
    df_train, df_evals = learn(
        env,
        agent,
        config["learn"],
        verbose=verbose,
        callback=callback,
    )

    save_agent(config, agent, run_root_path / "agent.pt")
    df_evals.to_csv(run_root_path / "eval.dat")
    df_train.to_csv(run_root_path / "train.dat")
