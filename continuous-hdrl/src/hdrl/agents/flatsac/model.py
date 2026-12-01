"""
SAC Architectures
"""

import torch
import numpy as np

def build_mlp(dims : tuple[int, ...], activation: type[torch.nn.Module] = torch.nn.ReLU) -> torch.nn.Sequential:
    """Build a multi-layer perceptron (MLP) with the given dimensions."""
    l: list[torch.nn.Module] = [torch.nn.Linear(dims[0], dims[1])]
    for i in range(1, len(dims)-1):
        l.append(activation())
        l.append(torch.nn.Linear(dims[i], dims[i+1]))
    return torch.nn.Sequential(*l)

def freeze_module(module: torch.nn.Module) -> None:
    """Freeze the parameters of a module, preventing them from being updated during training."""
    if not isinstance(module, torch.nn.Module):
        raise TypeError(f"[ERROR] wrong type {type(module)} detected: module must be a torch.nn.Module to freeze.")
    for p in module.parameters():
        p.requires_grad_(False)
    module.train(False)

class DoubleQ(torch.nn.Module):
    def __init__(self, observation_dim : int, action_dim : int, hidden_dims : tuple[int, ...]):
        super().__init__()
        self.q1 = build_mlp((observation_dim + action_dim, *hidden_dims, 1))
        self.q2 = build_mlp((observation_dim + action_dim, *hidden_dims, 1))
        
    def forward(self, observation : torch.Tensor, action : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat((observation, action), dim=-1)
        return self.q1(z).squeeze(-1), self.q2(z).squeeze(-1)
    
    def clipped(self, observation : torch.Tensor, action : torch.Tensor) -> torch.Tensor:
        q1, q2 = self(observation, action)
        return torch.min(q1, q2)
        
class TwinCritic(torch.nn.Module):
    def __init__(self, observation_dim : int, action_dim : int, hidden_dims : tuple[int, ...]):
        super().__init__()
        self.online = DoubleQ(observation_dim, action_dim, hidden_dims)
        self.target = DoubleQ(observation_dim, action_dim, hidden_dims)
        self.target.load_state_dict(self.online.state_dict())
        freeze_module(self.target)

    def forward(self, observation : torch.Tensor, action : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.online(observation, action), self.target(observation, action)
    
    @torch.no_grad()
    def update(self, tau: float) -> None:
        for param_online, param_target in zip(self.online.parameters(), self.target.parameters()):
            param_target.data.copy_(tau * param_online.data + (1 - tau) * param_target.data)

    @torch.no_grad()
    def predict(self, observation : torch.Tensor, action : torch.Tensor) -> torch.Tensor:
        return self.online.clipped(observation, action)

class Actor(torch.nn.Module):
    def __init__(self, observation_dim : int, action_dim : int , hidden_dims : tuple[int, ...]):
        super().__init__()
        self.network = build_mlp((observation_dim, *hidden_dims, action_dim * 2))
        
    def distribution(self, observation: torch.Tensor) -> torch.distributions.normal.Normal:
        mean, logstd = self.network(observation).hsplit(2)
        logstd = torch.clamp(logstd, -20, 2)
        return torch.distributions.normal.Normal(mean, logstd.exp())
        
    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logstd = self.network(observation).hsplit(2)
        logstd = torch.clamp(logstd, -20, 2)
        normal = torch.distributions.normal.Normal(mean, logstd.exp())
        z = normal.rsample()
        action = torch.tanh(z)
        log_prob = (normal.log_prob(z) - (1 - action**2 + 1e-6).log()).sum(dim=1)
        return action, log_prob, mean
  
    @torch.no_grad()
    def predict(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict the probability of an action given an observation using the actor's distribution."""
        normal = self.distribution(observation)
        probs = torch.exp(normal.log_prob(action).sum(-1))
        return probs

class Policy(torch.nn.Module):
    target_entropy: torch.Tensor
    action_scale: torch.Tensor
    action_bias: torch.Tensor
    def __init__(self, observation_dim : int, action_dim : int, hidden_dims : tuple[int, ...], action_scale : np.ndarray, action_bias : np.ndarray):
        super().__init__()
        self.actor = Actor(observation_dim, action_dim, hidden_dims)
        self.critic = TwinCritic(observation_dim, action_dim, hidden_dims)
        self.log_alpha = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer('target_entropy', torch.tensor(-action_dim, dtype=torch.float32))
        self.register_buffer('action_scale', torch.tensor(action_scale, dtype=torch.float32))
        self.register_buffer('action_bias', torch.tensor(action_bias, dtype=torch.float32))

    @torch.no_grad()
    def predict(self, observation : np.ndarray, deterministic : bool = False) -> np.ndarray:
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32)
        normal = self.actor.distribution(observation_tensor)
        action = normal.mean if deterministic else normal.sample()
        action = self.action_scale * torch.tanh(action) + self.action_bias
        return action.numpy()
    
    def compute_loss(self, observations : torch.Tensor, actions : torch.Tensor, next_observations : torch.Tensor, rewards : torch.Tensor, discounts : torch.Tensor):
        with torch.no_grad():
            actions = torch.clamp((actions - self.action_bias) / self.action_scale, -1, 1)
            alpha = self.log_alpha.exp()
            next_actions_pi, next_log_probs_pi, _ = self.actor(next_observations)
            next_q_values = self.critic.target.clipped(next_observations, next_actions_pi)
            target_q_values = rewards + discounts * (next_q_values - alpha * next_log_probs_pi)
        q1, q2 = self.critic.online(observations, actions)
        q1_loss = torch.nn.functional.mse_loss(q1, target_q_values)
        q2_loss = torch.nn.functional.mse_loss(q2, target_q_values)
        critic_loss =  0.5 * (q1_loss + q2_loss)
        actions_pi, log_probs_pi, _ = self.actor(observations)
        q_values_pi = self.critic.online.clipped(observations, actions_pi)
        actor_loss = (alpha * log_probs_pi - q_values_pi).mean()
        alpha_loss = -(self.log_alpha * (log_probs_pi + self.target_entropy).detach()).mean()

        return actor_loss, critic_loss, alpha_loss

def build_policy(observation_dim, action_dim, action_scale, action_bias, hidden_dims: tuple[int, ...] = (256, 256)) -> Policy:
    policy = Policy(observation_dim, action_dim, hidden_dims, action_scale, action_bias)
    return policy