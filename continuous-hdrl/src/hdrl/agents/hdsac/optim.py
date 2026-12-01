import torch

class Optims(object):
    def __init__(self, policy, lr_actor, lr_critic, lr_alpha, lr_phi):
        self.optim_actor = torch.optim.Adam(policy.actor.parameters(), lr=lr_actor)
        self.optim_critic = torch.optim.Adam(policy.critic.parameters(), lr=lr_critic)
        self.optim_alpha = torch.optim.Adam([policy.log_alpha], lr=lr_alpha)
        self.optim_phi = torch.optim.Adam(policy.phi.parameters(), lr=lr_phi)
    def step(self, actor_loss, critic_loss, alpha_loss, phi_loss):
        self.optim_actor.zero_grad()
        actor_loss.backward()
        self.optim_actor.step()
        self.optim_critic.zero_grad()
        critic_loss.backward()
        self.optim_critic.step()
        self.optim_alpha.zero_grad()
        alpha_loss.backward()
        self.optim_alpha.step()
        self.optim_phi.zero_grad()
        phi_loss.backward()
        self.optim_phi.step()

    def state_dict(self):
        return {'actor':self.optim_actor.state_dict(),
                'critic':self.optim_critic.state_dict(),
                'alpha':self.optim_alpha.state_dict(),
                'phi':self.optim_phi.state_dict()}
        
    def load_state_dict(self, state):
        self.optim_actor.load_state_dict(state['actor'])
        self.optim_critic.load_state_dict(state['critic'])
        self.optim_alpha.load_state_dict(state['alpha'])
        self.optim_phi.load_state_dict(state['phi'])

def build_optims(policy, lr_actor=3e-4, lr_critic=3e-4, lr_alpha=3e-4, lr_phi=3e-4):
    return Optims(policy, lr_actor, lr_critic, lr_alpha, lr_phi)