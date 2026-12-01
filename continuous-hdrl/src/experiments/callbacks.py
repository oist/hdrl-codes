import csv
from pathlib import Path
from typing import Literal

import numpy as np
import torch


CheckpointMode = Literal["best", "every"]


class NullCallback:
    def __call__(self, timestep, status, agent, losses):
        pass

    def on_evaluate(self, timestep, agent, evaluation_results):
        pass

    def on_train_end(self, timestep, agent):
        pass


class TrainingCallback:
    """Log agent-provided diagnostics and save periodic/evaluation checkpoints."""

    evaluation_names = (
        "reward_mean",
        "reward_std",
        "length_mean",
        "length_std",
        "num_success",
        "success_rate",
    )

    def __init__(
        self,
        path: Path,
        agent,
        config: dict | None = None,
        log_interval: int = 1_000,
        checkpoint_interval: int = 100_000,
        checkpoint_mode: CheckpointMode = "best",
    ):
        if checkpoint_mode not in ("best", "every"):
            raise ValueError(
                "checkpoint_mode must be either 'best' or 'every'"
            )
        if log_interval <= 0 or checkpoint_interval <= 0:
            raise ValueError("log and checkpoint intervals must be positive")
        self.loss_keys = tuple(agent.loss_keys)
        self.metric_keys = tuple(agent.metric_keys)
        self.root_path = path
        self.config = config
        self.log_interval = log_interval
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_mode = checkpoint_mode
        self.diagnostic_path = self.root_path / "diagnostics"
        self.checkpoint_path = self.diagnostic_path / "checkpoints"
        self.evaluation_checkpoint_path = self.root_path / "checkpoints"
        self.metrics_path = self.diagnostic_path / "train_metrics.csv"
        self.best_checkpoint_path = self.root_path / "best_agent.pt"
        self.best_score = (-np.inf, -np.inf)
        self.checkpoint_path.mkdir(parents=True, exist_ok=True)

        self.loss_sum = dict.fromkeys(self.loss_keys, 0.0)
        self.pending_steps = 0
        self.num_updates = 0
        self.num_episodes = 0
        self.num_successes = 0
        self.num_failures = 0
        self.num_truncations = 0

        columns = ["timestep", "num_updates", *self.loss_keys, *self.metric_keys]
        columns += ["episodes", "successes", "failures", "truncations"]
        with self.metrics_path.open("w", newline="") as file:
            csv.writer(file).writerow(columns)

    def __call__(self, timestep, status, agent, losses):
        self.pending_steps += 1
        if losses is not None:
            if losses.keys() != self.loss_sum.keys():
                raise ValueError("agent losses must match loss_keys")
            num_updates = agent.last_num_updates
            for key in self.loss_keys:
                self.loss_sum[key] += float(losses[key]) * num_updates
            self.num_updates += num_updates

        if status.is_end:
            self.num_episodes += 1
            if status.is_success:
                self.num_successes += 1
            elif status.is_failure:
                self.num_failures += 1
            else:
                self.num_truncations += 1

        if timestep > 0 and timestep % self.log_interval == 0:
            self._write_metrics(timestep, agent)

        if timestep > 0 and timestep % self.checkpoint_interval == 0:
            checkpoint = {
                "config": self.config,
                "timestep": timestep,
                "agent": agent.state_dict(),
            }
            temporary_path = self.checkpoint_path / "latest.tmp"
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(self.checkpoint_path / "latest.pt")

    def _write_metrics(self, timestep, agent):
        metrics = agent.metrics()
        if metrics.keys() != set(self.metric_keys):
            raise ValueError("agent metrics must match metric_keys")
        row = [timestep, self.num_updates]
        row += [self.loss_sum[key] / max(self.num_updates, 1) for key in self.loss_keys]
        row += [metrics[key] for key in self.metric_keys]
        row += [self.num_episodes, self.num_successes, self.num_failures, self.num_truncations]
        with self.metrics_path.open("a", newline="") as file:
            csv.writer(file).writerow(row)
        self.loss_sum = dict.fromkeys(self.loss_keys, 0.0)
        self.num_updates = 0
        self.num_episodes = 0
        self.num_successes = 0
        self.num_failures = 0
        self.num_truncations = 0
        self.pending_steps = 0

    def on_train_end(self, timestep, agent):
        if self.pending_steps:
            self._write_metrics(timestep, agent)

    def on_evaluate(self, timestep, agent, evaluation_results):
        if len(evaluation_results) != len(self.evaluation_names):
            raise ValueError(
                "evaluation results must contain reward, length, and success "
                "statistics"
            )

        evaluation = dict(zip(self.evaluation_names, evaluation_results))
        evaluation = {
            name: (
                int(value)
                if name == "num_success"
                else float(value)
            )
            for name, value in evaluation.items()
        }
        score = (evaluation["success_rate"], evaluation["reward_mean"])
        is_best = score > self.best_score
        if self.checkpoint_mode == "best" and not is_best:
            return

        checkpoint = {
            "config": self.config,
            "timestep": int(timestep),
            "evaluation": evaluation,
            "agent": agent.state_dict(),
        }
        if self.checkpoint_mode == "every":
            self.evaluation_checkpoint_path.mkdir(parents=True, exist_ok=True)
            checkpoint_path = (
                self.evaluation_checkpoint_path
                / f"agent_{int(timestep):09d}.pt"
            )
            temporary_path = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)

        if not is_best:
            return

        temporary_path = self.best_checkpoint_path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(self.best_checkpoint_path)
        self.best_score = score
