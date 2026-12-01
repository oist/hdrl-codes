from dataclasses import dataclass
import numpy as np
import numpy.typing as npt
from typing import Protocol, Any
from enum import IntEnum

@dataclass(frozen=True)
class BoxSpec:
    lo: npt.NDArray[np.float32]
    hi: npt.NDArray[np.float32]
    def __post_init__(self):
        assert(self.lo.dtype == np.float32)
        assert(self.hi.dtype == np.float32)
        assert(self.lo.ndim == 1)
        assert(self.hi.ndim == 1)
        assert(self.lo.size == self.hi.size)
        assert((self.lo <= self.hi).all())
    @property
    def bias(self) -> npt.NDArray[np.float32]:
        return 0.5 * (self.hi + self.lo)
    @property
    def scale(self) -> npt.NDArray[np.float32]:
        return 0.5 * (self.hi - self.lo)
    @property
    def ndim(self) -> int:
        return self.lo.size

@dataclass(frozen=True)
class DimSpec:
    ndim: int

ObservationSpec = BoxSpec
ActionSpec = BoxSpec
RewardSpec = DimSpec
DiscountSpec = DimSpec

type Observation = npt.NDArray[np.float32]
type Action = npt.NDArray[np.float32]
type Reward = npt.NDArray[np.float32]
type Discount = npt.NDArray[np.float32]
type EnvState = Any

@dataclass(frozen=True)
class EnvironmentSpec:
    """
    # Environment specification.
    - observation[ndarray] shape (observation_dim,)
    - action[ndarray]: shape (action_dim,)
    - reward[ndarray]: shape (reward_dim,)
    - discount[ndarray]: shape (discount_dim,). 0 for terminal state, 1 for non-terminal state
    """

    observation: ObservationSpec
    action: ActionSpec
    reward: RewardSpec
    discount: DiscountSpec

    @staticmethod
    def build(observation_bounds: Any, action_bounds: Any, reward_dim: int, discount_dim: int) -> EnvironmentSpec:
        observation_bounds = np.array(observation_bounds, dtype=np.float32)
        action_bounds = np.array(action_bounds, dtype=np.float32)
        return EnvironmentSpec(
            ObservationSpec(lo=observation_bounds[0], hi=observation_bounds[1]),
            ActionSpec(lo=action_bounds[0], hi=action_bounds[1]),
            RewardSpec(reward_dim),
            DiscountSpec(discount_dim)
        )

class StepStatus(IntEnum):
    CONTINUE = 0
    UNDEFINED = 1
    TERMINATE = 2
    TRUNCATE = 3
    TERMINATE_SUCCESS = 4
    TERMINATE_FAILURE = 5
    TRUNCATE_TIMELIMIT = 6
    TRUNCATE_SUCCESS = 7
    TRUNCATE_FAILURE = 8
    @property
    def is_end(self) -> bool:
        return self is not StepStatus.CONTINUE
    @property
    def is_success(self) -> bool:
        return self is StepStatus.TERMINATE_SUCCESS or self is StepStatus.TRUNCATE_SUCCESS
    @property
    def is_failure(self) -> bool:
        return self is StepStatus.TERMINATE_FAILURE or self is StepStatus.TRUNCATE_FAILURE

@dataclass(frozen=True)
class StepResult:
    status: StepStatus
    state: Any
    observation: Observation
    reward: Reward
    discount: Discount
    info: Any|None = None

    @staticmethod
    def initial(spec: EnvironmentSpec, state: Any, observation: Observation, info = None):
        reward = np.zeros(spec.reward.ndim, dtype=np.float32)
        discount = np.ones(spec.discount.ndim, dtype=np.float32)
        return StepResult(StepStatus.CONTINUE, state, observation, reward, discount, info)
