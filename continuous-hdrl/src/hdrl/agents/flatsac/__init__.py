from .model import build_policy, Policy
from .optim import build_optims, Optims
from .buffer import build_buffer, Buffer
from dataclasses import dataclass

import torch
import numpy as np
import numpy.typing as npt
from typing import Any

from hdrl.core import EnvironmentSpec

type NumpyBatch = tuple[np.ndarray, ...]

def as_tensors(*tensors):
    return tuple(torch.as_tensor(t, dtype=torch.float32) for t in tensors)
        
@dataclass
class LearningParams:
    learning_starts: int
    batch_size: int
    train_freq: int
    gamma: float
    tau: float
    use_deterministic_eval: bool = True

class FlatAgent:
    loss_keys = ("actor_loss", "critic_loss", "alpha_loss")
    metric_keys = ("alpha",)

    def metrics(self) -> dict[str, float]:
        return {"alpha": self.policy.log_alpha.detach().exp().item()}

    policy: Policy
    optims: Optims
    buffer: Buffer
    params: LearningParams
    def __init__(self, policy, optims, buffer, params):
        self.policy = policy
        self.optims = optims
        self.buffer = buffer
        self.params = params
        self.learning_step: int = 0
        self.last_num_updates = 0

    def reset(self, observation, evaluate: bool = False):
        return None
        
    def predict(self, observation, context: Any = None, evaluate: bool = False):
        deterministic = evaluate and self.params.use_deterministic_eval
        action = self.policy.predict(observation, deterministic=deterministic)
        return action, None
    
    def collect(self, observation, action, next_observation, reward, discount, context):
        self.buffer.add(observation, action, next_observation, reward.sum(axis=-1), self.params.gamma * discount.prod(axis=-1))
    
    def learn(self) -> dict[str, float] | None:
        self.last_num_updates = 0
        losses = None
        if self.params.learning_starts < self.buffer.available and self.learning_step % self.params.train_freq == 0:
            batch = self.buffer.sample(self.params.batch_size)
            tensor_batch = as_tensors(*batch)
            tensor_losses = self.policy.compute_loss(*tensor_batch)
            float_losses = self.optims.step(*tensor_losses)
            self.policy.critic.update(self.params.tau)
            losses = dict(zip(self.loss_keys, float_losses, strict=True))
            self.last_num_updates = 1
        self.learning_step = self.learning_step + 1
        return losses
    
    def state_dict(self):
        return {"policy": self.policy.state_dict(), "optims":self.optims.state_dict()}
    
    def load_state_dict(self, state):
        self.policy.load_state_dict(state["policy"])
        self.optims.load_state_dict(state["optims"])

def build(spec: EnvironmentSpec, config: dict):
    policy = build_policy(spec.observation.ndim, spec.action.ndim, spec.action.scale, spec.action.bias, (256, 256))
    optims = build_optims(policy, **config["optims"])
    buffer = build_buffer(spec, **config["buffer"])
    params = LearningParams(**config["params"])
    return FlatAgent(policy, optims, buffer, params)