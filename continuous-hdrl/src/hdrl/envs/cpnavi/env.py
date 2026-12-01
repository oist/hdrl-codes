"""Navigate a cart-pole to a target position and velocity while balancing."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from hdrl.core import Action, EnvironmentSpec, StepResult, StepStatus

from .system import CartPoleSystem


@dataclass
class State:
    """Mutable physical state: position, velocity, angle, angular velocity."""

    value: npt.NDArray[np.float32]
    timestep: int = 0


class Environment:
    def __init__(self, config: dict | None = None):
        config = {} if config is None else config
        self.system = CartPoleSystem(config.get("params"))
        self.initializer_low = np.array(
            config.get("initializer_low", [-4.0, -1.0, -0.1, -0.1]), dtype=np.float32
        )
        self.initializer_high = np.array(
            config.get("initializer_high", [4.0, 1.0, 0.1, 0.1]), dtype=np.float32
        )
        self.episode_length = config.get("episode_length", 500)

        observation_high = np.array([10.0, 6.0, 0.5, 6.0], dtype=np.float32)
        action_high = np.ones(1, dtype=np.float32)
        self.spec = EnvironmentSpec.build(
            (-observation_high, observation_high), (-action_high, action_high), 4, 4
        )

        goal_position = np.array(config.get("goal_position", [0.0, 0.0]), dtype=np.float32)
        goal_width = np.array(config.get("goal_width", [1.0, 0.6]), dtype=np.float32)
        self.goal_lo = goal_position - goal_width
        self.goal_hi = goal_position + goal_width

    def reset(self) -> StepResult:
        # Exclude states that have already reached the position/velocity goal.
        while True:
            value = np.random.uniform(self.initializer_low, self.initializer_high).astype(np.float32)
            if not self.check_goal(value):
                break
        state = State(value=value)
        return StepResult.initial(self.spec, state, self.observation(state.value))

    def step(self, state: State, action: Action) -> StepResult:
        self.system.step(state.value, action)
        state.timestep += 1

        inside_bounds = self.is_inside_bounds(state.value)
        discount = inside_bounds.astype(np.float32)
        reward = np.where(inside_bounds, 0.0, -10.0)
        reward[0] -= 0.0001 * abs(state.value[0])

        # Failure takes precedence over goal arrival and the time limit.
        if not inside_bounds.all():
            status = StepStatus.TERMINATE_FAILURE
        elif self.check_goal(state.value):
            reward[0] = 10.0
            discount[0] = 0.0
            status = StepStatus.TERMINATE_SUCCESS
        elif state.timestep >= self.episode_length:
            status = StepStatus.TRUNCATE_TIMELIMIT
        else:
            status = StepStatus.CONTINUE

        return StepResult(
            status=status,
            state=state,
            observation=self.observation(state.value),
            reward=reward,
            discount=discount,
        )

    def observation(self, state: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return state.copy()

    def is_inside_bounds(self, value: npt.NDArray[np.float32]) -> npt.NDArray[np.bool_]:
        return (self.spec.observation.lo <= value) & (value <= self.spec.observation.hi)

    def check_goal(self, value: npt.NDArray[np.float32]) -> bool:
        return bool(((self.goal_lo <= value[:2]) & (value[:2] <= self.goal_hi)).all())
