"""Episode-aware replay with MultiFuture or HER targets selected at sampling."""

import numpy as np

from hdrl.core import EnvironmentSpec


class Buffer:
    def __init__(self, spec: EnvironmentSpec, config: dict, strategy: dict):
        self.buffer_size = config["buffer_size"]
        self.window_size = config["window_size"]
        self.mode = strategy["name"]
        if self.mode == "MultiFuture":
            self.future_windows = np.asarray(strategy.get("window_size", [50]))
            if (
                self.future_windows.ndim != 1
                or not len(self.future_windows)
                or self.future_windows.dtype.kind not in "iu"
                or np.any(self.future_windows <= 0)
            ):
                raise ValueError("MultiFuture window_size must be a nonempty list of positive steps")
            # Preserve the original MultiFuture meaning of a nonpositive replay window.
            if self.window_size <= 0:
                self.window_size = self.buffer_size
        elif self.mode == "HerFuture":
            self.future_window = strategy.get("future_window", 50)
        else:
            raise ValueError(f"Unsupported replay strategy: {self.mode}")

        self.head = 0
        self._available = 0
        self.full = False
        self.observations = np.empty((self.buffer_size, spec.observation.ndim), dtype=np.float32)
        self.actions = np.empty((self.buffer_size, spec.action.ndim), dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.rewards = np.empty((self.buffer_size, spec.reward.ndim), dtype=np.float32)
        self.discounts = np.empty_like(self.rewards)
        self.contexts = np.empty_like(self.observations)
        # Exclusive episode end for each committed transition. Unfinished
        # episodes are not sampled, so their entries need not be initialized.
        self.episode_end = np.empty(self.buffer_size, dtype=np.int64)

    def clear(self) -> None:
        self.head = 0
        self._available = 0
        self.full = False

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        next_observation: np.ndarray,
        reward: np.ndarray,
        discount: np.ndarray,
        context: np.ndarray,
    ) -> None:
        self.observations[self.head] = observation.flatten()
        self.actions[self.head] = action.flatten()
        self.next_observations[self.head] = next_observation.flatten()
        self.rewards[self.head] = reward.flatten()
        self.discounts[self.head] = discount.flatten()
        self.contexts[self.head] = context.flatten()
        self.head += 1
        if self.head >= self.buffer_size:
            self.full = True

    def finish_episode(self) -> None:
        """Make the pending episode available, without drawing random numbers."""
        self.episode_end[self._available:self.head] = self.head
        self._available = self.head

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        lower_bound = np.maximum(self.available - self.window_size, 0)
        indices = np.random.randint(lower_bound, self.available, size=batch_size)
        if self.mode == "MultiFuture":
            # Keep both randint calls (including the single-candidate case) in
            # the original order to preserve NumPy's global random stream.
            choices = np.random.randint(0, len(self.future_windows), size=batch_size)
            future_indices = np.minimum(
                indices + self.future_windows[choices] - 1,
                self.episode_end[indices] - 1,
            )
        else:
            remaining = np.minimum(self.episode_end[indices] - indices, self.future_window)
            future_indices = indices + np.random.randint(0, remaining)
        return (
            self.observations[indices],
            self.actions[indices],
            self.next_observations[indices],
            self.rewards[indices],
            self.discounts[indices],
            self.next_observations[future_indices],
            self.contexts[indices],
        )

    @property
    def available(self) -> int:
        return self._available

    @property
    def last(self) -> int:
        return self.buffer_size if self.full else self.head
