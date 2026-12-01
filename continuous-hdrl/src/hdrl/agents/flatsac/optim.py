import torch

class Optims(object):
    def __init__(self, policy, lr_actor, lr_critic, lr_alpha):
        self.optim_actor = torch.optim.Adam(policy.actor.parameters(), lr=lr_actor)
        self.optim_critic = torch.optim.Adam(policy.critic.parameters(), lr=lr_critic)
        self.optim_alpha = torch.optim.Adam([policy.log_alpha], lr=lr_alpha)
    def step(self, actor_loss, critic_loss, alpha_loss):
        self.optim_actor.zero_grad()
        actor_loss.backward()
        self.optim_actor.step()
        self.optim_critic.zero_grad()
        critic_loss.backward()
        self.optim_critic.step()
        self.optim_alpha.zero_grad()
        alpha_loss.backward()
        self.optim_alpha.step()
        return actor_loss.item(), critic_loss.item(), alpha_loss.item()

    def state_dict(self):
        return {'actor':self.optim_actor.state_dict(),
                'critic':self.optim_critic.state_dict(),
                'alpha':self.optim_alpha.state_dict()}
        
    def load_state_dict(self, state):
        self.optim_actor.load_state_dict(state['actor'])
        self.optim_critic.load_state_dict(state['critic'])
        self.optim_alpha.load_state_dict(state['alpha'])

def build_optims(policy, lr_actor=3e-4, lr_critic=3e-4, lr_alpha=3e-4):
    return Optims(policy, lr_actor, lr_critic, lr_alpha)