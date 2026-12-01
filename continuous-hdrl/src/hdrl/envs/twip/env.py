"""Two-wheeled inverted-pendulum navigation with a continual goal."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import numpy.typing as npt

from hdrl.core import Action, EnvironmentSpec, StepResult, StepStatus

from .config import Config
from .observation import ObservationProcessor


@dataclass
class State:
    mjdata: mujoco.MjData
    timestep: int = 0
    goalstep: int = 0


class Environment:
    def __init__(self, config: dict | None = None):
        self.config = Config.from_dict(config)
        self.goal_position = np.array(
            [self.config.goal_position_x, self.config.goal_position_y],
            dtype=np.float64,
        )

        self.mjmodel = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("model.xml")))
        self.mjmodel.site("goal").pos[:2] = self.goal_position
        self.mjmodel.site("goal").size[0] = self.config.goal_size_pos

        observation_high = np.array(
            [
                self.config.position_max,
                self.config.position_max,
                1.0,
                1.0,
                self.config.forward_velocity_max,
                self.config.yaw_velocity_max,
                self.config.pole_angle_max,
                self.config.pole_angular_velocity_max,
                self.config.wheel_velocity_max,
                self.config.wheel_velocity_max,
            ],
            dtype=np.float32,
        )
        action_bounds = np.asarray(self.mjmodel.actuator_ctrlrange.T, dtype=np.float32)
        self.spec = EnvironmentSpec.build(
            (-observation_high, observation_high),
            action_bounds,
            2,
            2,
        )
        self.obsproc = ObservationProcessor(self.mjmodel)

    def dtime(self) -> float:
        return self.mjmodel.opt.timestep * self.config.frame_skip

    def reset(self, *, options: dict | None = None) -> StepResult:
        options = {} if options is None else options
        mjdata = mujoco.MjData(self.mjmodel)

        initial_pos = options.get("initial_pos")
        if initial_pos is None:
            initial_pos = self._sample_initial_position()
        initial_pos = self._position(initial_pos, "initial_pos")

        initial_yaw = options.get("initial_yaw")
        if initial_yaw is None:
            initial_yaw = np.random.uniform(-np.pi, np.pi)
        initial_pole_angle = options.get("initial_pole_angle")
        if initial_pole_angle is None:
            initial_pole_angle = np.random.normal(
                0.0,
                self.config.initial_pole_angle_std,
            )
        initial_pole_velocity = options.get("initial_pole_velocity")
        if initial_pole_velocity is None:
            initial_pole_velocity = np.random.normal(
                0.0,
                self.config.initial_pole_velocity_std,
            )
        initial_yaw = float(initial_yaw)
        initial_pole_angle = float(initial_pole_angle)
        initial_pole_velocity = float(initial_pole_velocity)
        initial_values = np.array(
            [
                initial_yaw,
                initial_pole_angle,
                initial_pole_velocity,
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(initial_values)):
            raise ValueError("initial joint values must be finite")

        mjdata.qpos[self._qpos_address("root_x")] = initial_pos[0]
        mjdata.qpos[self._qpos_address("root_y")] = initial_pos[1]
        mjdata.qpos[self._qpos_address("root_z")] = initial_yaw
        mjdata.qpos[self._qpos_address("pole")] = initial_pole_angle
        mjdata.qvel[self._dof_address("pole")] = initial_pole_velocity
        mujoco.mj_forward(self.mjmodel, mjdata)

        state = State(mjdata=mjdata)
        observation, _ = self.obsproc.step(state.mjdata)
        return StepResult.initial(self.spec, state, observation)

    def step(self, state: State, action: Action) -> StepResult:
        if action.shape != (self.spec.action.ndim,):
            raise ValueError(f"action must have shape ({self.spec.action.ndim},)")
        state.mjdata.ctrl[:] = self._wheel_control(action)
        mujoco.mj_step(self.mjmodel, state.mjdata, nstep=self.config.frame_skip)
        state.timestep += 1

        observation, touch = self.obsproc.step(state.mjdata)
        return self._evaluate(state, observation, touch)

    def _wheel_control(self, action: Action) -> npt.NDArray[np.float64]:
        """Map common/differential actions to left/right motor controls."""
        differential_scale = self.config.differential_ratio
        common_scale = 1 - differential_scale
        common = np.clip(common_scale * action[0], -common_scale, common_scale)
        differential = np.clip(
            differential_scale * action[1], -differential_scale, differential_scale
        )
        control = np.array([common + differential, common - differential], dtype=np.float64)
        return np.clip(control, self.spec.action.lo, self.spec.action.hi)

    def _evaluate(
        self,
        state: State,
        observation: npt.NDArray[np.float32],
        touch: float,
    ) -> StepResult:
        """Compute navigation/balance rewards and their separate discounts."""
        config = self.config
        position = observation[:2]
        forward_velocity = float(observation[4])
        goal_distance = np.linalg.norm(position - self.goal_position)

        is_nonfinite = not np.all(np.isfinite(observation))
        is_out_position = np.linalg.norm(position, ord=np.inf) > config.position_max
        is_out_motion = self._is_out_motion(observation)
        is_fall = touch > 0.0
        navigation_failed = is_out_position or is_nonfinite
        balance_failed = is_fall or is_out_motion or is_nonfinite
        is_failure = navigation_failed or balance_failed
        is_goal = (
            goal_distance < config.goal_size_pos
            and abs(forward_velocity) < config.goal_size_vel
            and not is_failure
        )

        if navigation_failed:
            navigation_reward = config.out_of_range_punish
        elif is_goal:
            normalized_velocity = forward_velocity / config.soft_goal_width_vel
            navigation_reward = config.goalstep_reward * np.exp(-0.5 * normalized_velocity**2)
        else:
            navigation_reward = config.step_cost

        if is_fall:
            balance_reward = config.fall_punish
        elif balance_failed:
            balance_reward = config.out_of_range_punish
        else:
            balance_reward = 0.0

        navigation_reward += config.cart_shaping_reward * (goal_distance / config.cart_shaping_width)
        balance_reward += config.pole_shaping_reward_ang * observation[6] ** 2
        balance_reward += config.pole_shaping_reward_vel * observation[7] ** 2
        reward = np.array([navigation_reward, balance_reward], dtype=np.float32)
        discount = 1.0 - np.array([navigation_failed, balance_failed], dtype=np.float32)

        # Success requires consecutive goal steps. Both success and the time limit
        # truncate the episode without zeroing the bootstrap discounts.
        state.goalstep = state.goalstep + 1 if is_goal else 0
        if is_failure:
            status = StepStatus.TERMINATE_FAILURE
        elif state.goalstep >= config.truncate_goalstep:
            status = StepStatus.TRUNCATE_SUCCESS
        elif state.timestep >= config.max_timesteps:
            status = StepStatus.TRUNCATE_TIMELIMIT
        else:
            status = StepStatus.CONTINUE
        return StepResult(status, state, observation, reward, discount)

    def close(self) -> None:
        pass

    def _sample_initial_position(self) -> npt.NDArray[np.float64]:
        radius = np.random.uniform(self.config.initial_distance_min, self.config.initial_distance_max)
        angle = np.random.uniform(-np.pi, np.pi)
        offset = radius * np.array([np.cos(angle), np.sin(angle)], dtype=np.float64)
        return self.goal_position + offset

    def _is_out_motion(
        self,
        observation: npt.NDArray[np.float32],
    ) -> bool:
        values = np.abs(observation[4:])
        limits = self.spec.observation.hi[4:]
        return bool(np.any(values > limits))

    def _qpos_address(self, joint_name: str) -> int:
        return int(self.mjmodel.joint(joint_name).qposadr[0])

    def _dof_address(self, joint_name: str) -> int:
        return int(self.mjmodel.joint(joint_name).dofadr[0])

    @staticmethod
    def _position(
        value: npt.ArrayLike,
        name: str,
    ) -> npt.NDArray[np.float64]:
        position = np.asarray(value, dtype=np.float64)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError(f"{name} must contain two finite values")
        return position
