import numpy as np

from hdrl.core import EnvironmentSpec

class Buffer:
    def __init__(self, buffer_size: int, observation_dim: int, action_dim: int):
        self.buffer_size = buffer_size
        self.head = 0
        self.full = False
        
        self.observations = np.ndarray((buffer_size, observation_dim), dtype=np.float32)
        self.actions = np.ndarray((buffer_size, action_dim), dtype=np.float32)
        self.next_observations = np.ndarray((buffer_size, observation_dim), dtype=np.float32)
        self.rewards = np.ndarray((buffer_size,), dtype=np.float32)
        self.discounts = np.ndarray((buffer_size,), dtype=np.float32)
    
    def clear(self) -> None:
        self.head = 0
        self.full = False
        
    def add(self, observation: np.ndarray, action: np.ndarray, next_observation: np.ndarray, reward: float, discount: float) -> None:
        self.observations[self.head] = observation.flatten()
        self.actions[self.head] = action.flatten()
        self.next_observations[self.head] = next_observation.flatten()
        self.rewards[self.head] = reward
        self.discounts[self.head] = discount
        self.head += 1
        
        if self.head >= self.buffer_size:
            self.full = True
            self.head = 0
    
    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        indices = np.random.randint(0, self.available, size=batch_size)
        return (self.observations[indices],
                self.actions[indices],
                self.next_observations[indices],
                self.rewards[indices],
                self.discounts[indices])
    
    @property
    def available(self) -> int:
        return self.last
    
    @property
    def last(self) -> int:
        return self.buffer_size if self.full else self.head

def build_buffer(spec: EnvironmentSpec, buffer_size: int):
    return Buffer(buffer_size, spec.observation.ndim, spec.action.ndim)