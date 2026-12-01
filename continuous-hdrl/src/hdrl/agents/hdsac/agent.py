from .model import build_policy
from .optim import build_optims
from .buffer import Buffer
from dataclasses import dataclass

import torch
import numpy as np
import numpy.typing as npt

from hdrl.core import EnvironmentSpec

type NumpyBatch = tuple[np.ndarray, ...]

def as_tensors(*tensors):
    return tuple(torch.as_tensor(t, dtype=torch.float32) for t in tensors)

@dataclass
class HDModuleArch:
    observation_indices: npt.NDArray[np.int32]
    context_indices: npt.NDArray[np.int32]
    command_indices: npt.NDArray[np.int32]
    reward_indices: npt.NDArray[np.int32]
    is_abstract: bool
    def in_features(self) -> int:
        return len(self.observation_indices) + len(self.context_indices)
    def make_observation(self, observation, target_observation):
        return np.hstack([observation[..., self.observation_indices], (target_observation - observation)[..., self.context_indices]])
    def make_discount(self, discounts):
        return discounts[..., self.reward_indices].prod(axis=-1)
    def make_rewards(self, rewards):
        return rewards[..., self.reward_indices].sum(axis=-1)
    def make_differences(self, observations, target_observations):
        return (target_observations - observations)[..., self.context_indices]
    @staticmethod
    def from_dict(observation_indices: list[int], context_indices: list[int], command_indices: list[int], reward_indices: list[int]) -> HDModuleArch:
        return HDModuleArch(
            observation_indices = np.array(observation_indices, dtype=np.int32),
            context_indices = np.array(context_indices, dtype=np.int32),
            command_indices = np.array(command_indices, dtype=np.int32),
            reward_indices = np.array(reward_indices, dtype=np.int32),
            is_abstract = len(command_indices) > 0
        )

class HDModule(object):
    arch: HDModuleArch
    gamma: float
    tau: float
    use_hindsight_action: bool
    use_hindsight_context: bool
    use_residual_command: bool
    def __init__(self, arch: dict, action_ranges, policy_config, optim_args: dict, reward_args: dict, gamma, tau, use_hindsight_action: bool, use_hindsight_context: bool, use_residual_command: bool = True, use_deterministic_eval: bool = False, original_context_ratio: float = 0.0):
        self.arch = HDModuleArch.from_dict(**arch)
        self.policy = build_policy(self.arch.in_features(), action_ranges, (256, 256), policy_config)
        self.optims = build_optims(self.policy, **optim_args)
        # Names are accepted only for loading existing experiment configurations.
        reward_name = reward_args.get("name")
        if reward_name not in (None, "dummy_reward", "gauss_punish", "diag_gauss_punish"):
            raise ValueError(f"Unsupported context reward: {reward_name}")
        self.reward_alpha = 0 if reward_name == "dummy_reward" else reward_args.get("alpha", 1)
        self.reward_beta = np.array(reward_args.get("beta", 1), dtype=np.float32)
        self.gamma = gamma
        self.tau = tau
        self.use_hindsight_action = use_hindsight_action
        self.use_hindsight_context = use_hindsight_context
        self.use_residual_command = use_residual_command
        self.use_deterministic_eval = use_deterministic_eval
        self.original_context_ratio = original_context_ratio
        
    def predict(self, observation, context, evaluate: bool = False):
        z = self.arch.make_observation(observation, context)
        deterministic = evaluate and self.use_deterministic_eval
        action = self.policy.predict(z, deterministic=deterministic)
        if not self.arch.is_abstract:
            return action
        if self.use_residual_command:
            context[..., self.arch.command_indices] = observation[..., self.arch.command_indices] + action
        else:
            context[..., self.arch.command_indices] = action
        return context
        
    def as_actions(self, actions, observations, target_observations):
        if not self.arch.is_abstract:
            return actions
        if self.use_residual_command:
            return (target_observations - observations)[..., self.arch.command_indices]
        else:
            return target_observations[..., self.arch.command_indices]

    def context_reward(self, differences: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Diagonal Gaussian penalty; a zero coefficient disables shaping."""
        if self.reward_alpha == 0:
            return np.array(0, dtype=np.float32)
        # Preserve the original operation order and float32 beta. A scalar beta
        # broadcasts to all context dimensions, including CPNavi's single one.
        return self.reward_alpha * (
            np.exp((-0.5 * (self.reward_beta * differences) ** 2).sum(axis=-1)) - 1
        )
        
    def process_batch(self, batch):
        observations, actions, next_observations, rewards, discounts, future_observations, attempted_observations = batch
        if not self.use_hindsight_context:
            context_target_observation = attempted_observations
        elif self.original_context_ratio <= 0.0:
            context_target_observation = future_observations
        elif self.original_context_ratio >= 1.0:
            context_target_observation = attempted_observations
        else:
            use_original_flags = np.random.random(len(observations)) < self.original_context_ratio
            context_target_observation = np.where(use_original_flags[:, None], attempted_observations, future_observations)
        command_target_observation = future_observations if self.use_hindsight_action else attempted_observations
        differences = self.arch.make_differences(next_observations, context_target_observation)
        x = self.arch.make_observation(observations, context_target_observation)
        u = self.as_actions(actions, observations, command_target_observation)
        xn = self.arch.make_observation(next_observations, context_target_observation)
        r = self.arch.make_rewards(rewards) + (1 - self.gamma) * self.context_reward(differences)
        d = self.gamma * self.arch.make_discount(discounts)
        always_realized = self.as_actions(actions, observations, future_observations) # for pruning only ablation
        return as_tensors(x, u, xn, r, d, always_realized)
        
    def learn(self, batch: NumpyBatch):
        actor_loss, critic_loss, alpha_loss, phi_loss = self.policy.compute_loss(*self.process_batch(batch))
        self.optims.step(actor_loss, critic_loss, alpha_loss, phi_loss)
        self.policy.critic.update(self.tau)
        return actor_loss.item(), critic_loss.item(), alpha_loss.item(), phi_loss.item()

    def state_dict(self):
        return {'policy':self.policy.state_dict(), 'optims':self.optims.state_dict()}
    def load_state_dict(self, state):
        self.policy.load_state_dict(state['policy'])
        self.optims.load_state_dict(state['optims'])

@dataclass
class LearningParams:
    learning_starts: int
    batch_size: int
    train_freq: int

class HDAgent:
    loss_keys = tuple(
        f"{module}_{name}"
        for module in ("hi", "lo")
        for name in ("actor_loss", "critic_loss", "alpha_loss", "phi_loss")
    )
    metric_keys = ("hi_alpha", "lo_alpha")

    def metrics(self) -> dict[str, float]:
        return {
            "hi_alpha": self.hi.policy.log_alpha.detach().exp().item(),
            "lo_alpha": self.lo.policy.log_alpha.detach().exp().item(),
        }

    hi: HDModule
    lo: HDModule
    buffer: Buffer
    params: LearningParams
    def __init__(self, hi, lo, buffer, params):
        self.hi = hi
        self.lo = lo
        self.buffer = buffer
        self.params = params
        self.learning_step: int = 0
        self.last_num_updates = 0

    def reset(self, observation, evaluate: bool = False):
        context = observation.copy()
        context = self.hi.predict(observation, context, evaluate=evaluate)
        if not evaluate:
            # Preserve the old relabel timing: commit on the next training
            # reset, after predicting the initial context, never on evaluation.
            self.buffer.finish_episode()
        return context
        
    def predict(self, observation, context, evaluate: bool = False):
        context = context.copy()
        context = self.hi.predict(observation, context, evaluate=evaluate)
        action = self.lo.predict(observation, context, evaluate=evaluate)
        return action, context
    
    def collect(self, observation, action, next_observation, reward, discount, context):
        self.buffer.add(observation, action, next_observation, reward, discount, context)
    
    def learn(self) -> dict[str, float] | None:
        self.last_num_updates = 0
        losses = None
        if self.params.learning_starts < self.buffer.available and self.learning_step % self.params.train_freq == 0:
            batch = self.buffer.sample(self.params.batch_size)
            hi_losses = self.hi.learn(batch)
            lo_losses = self.lo.learn(batch)
            losses = dict(zip(self.loss_keys, (*hi_losses, *lo_losses), strict=True))
            self.last_num_updates = 1
        self.learning_step = self.learning_step + 1
        return losses
    
    def state_dict(self):
        return {"hi": self.hi.state_dict(), "lo": self.lo.state_dict()}
    
    def load_state_dict(self, state):
        self.hi.load_state_dict(state["hi"])
        self.lo.load_state_dict(state["lo"])

def build(spec: EnvironmentSpec, config: dict):
    hi = HDModule(**config["modules"]["hi"])
    lo = HDModule(**config["modules"]["lo"])
    params = LearningParams(**config["params"])
    buffer = Buffer(spec, config["buffer"], config["strategy"])
    return HDAgent(hi, lo, buffer, params)
