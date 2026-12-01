import pandas as pd
from typing import Any

from hdrl.core import StepStatus
    
class TrainRecorder:
    def __init__(self):
        self.columns = ("timestep", "episode", "rewards", "length")
        self.ep_records = []
        self.episodes = 0
        self.last_ep_rew = 0.0
        self.last_ep_len = 0.0
        self.rew_accum = 0.0
        self.len_accum = 0.0
    def add(self, timestep: int, status: StepStatus, reward: float):
        self.rew_accum += reward
        self.len_accum += 1.0
        if status.is_end:
            self.ep_records.append((timestep, self.episodes, self.rew_accum, self.len_accum))
            self.episodes += 1
            self.ep_rew_last = self.rew_accum
            self.ep_len_last = self.len_accum
            self.rew_accum = 0.0
            self.len_accum = 0.0
    def df(self):
        return pd.DataFrame(self.ep_records, columns=self.columns)
    def last(self):
        return self.rew_accum, self.len_accum

class EvaluateRecorder:
    def __init__(self, num_episodes: int, max_steps: int):
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.rows = []
        self.columns = ("total_timesteps","num_episodes","reward_mean","reward_std","length_mean","length_std","num_success","success_rate")
    def add(self, total_timesteps: int, results: tuple[Any, ...]):
        ep_rew_mean, ep_rew_std, ep_len_mean, ep_len_std, num_success, success_rate = results
        self.rows.append((total_timesteps, self.num_episodes, ep_rew_mean, ep_rew_std, ep_len_mean, ep_len_std, num_success, success_rate))
        return ep_rew_mean, ep_len_mean, success_rate
    def df(self):
        return pd.DataFrame.from_records(self.rows, columns=self.columns)
