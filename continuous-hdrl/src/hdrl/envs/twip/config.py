"""Settings for the continual-goal TWIP task used by the experiments."""

from dataclasses import dataclass, fields

import numpy as np


# Accept saved configurations only when their old switches select this task.
_LEGACY_OPTIONS = {
    "use_differential_action": True,
    "use_continual_goal": True,
    "use_goal_velocity": True,
    "use_pole_shaping_reward": True,
    "use_soft_goal_vel": True,
    "use_cart_shaping_reward": True,
    "pole_shaping_reward": 0.0,
}


@dataclass(frozen=True)
class Config:
    max_timesteps: int = 1000
    frame_skip: int = 10
    position_max: float = 10.0
    forward_velocity_max: float = 10.0
    yaw_velocity_max: float = 20.0
    pole_angle_max: float = np.pi
    pole_angular_velocity_max: float = 20.0
    wheel_velocity_max: float = 100.0
    initial_distance_min: float = 2.0
    initial_distance_max: float = 4.0
    initial_pole_angle_std: float = 0.01
    initial_pole_velocity_std: float = 0.1
    goal_position_x: float = 0.0
    goal_position_y: float = 0.0
    goal_size_pos: float = 1.0
    goal_size_vel: float = 1.0
    fall_punish: float = -10.0
    out_of_range_punish: float = -10.0
    step_cost: float = -0.001
    differential_ratio: float = 0.15
    truncate_goalstep: int = 100
    goalstep_reward: float = 0.1
    pole_shaping_reward_ang: float = -0.005
    pole_shaping_reward_vel: float = 0.0
    soft_goal_width_vel: float = 0.5
    cart_shaping_reward: float = 0.0
    cart_shaping_width: float = 5.0

    @classmethod
    def from_dict(cls, config: dict | None = None) -> "Config":
        config = {} if config is None else config
        unknown = config.keys() - {field.name for field in fields(cls)} - _LEGACY_OPTIONS.keys()
        if unknown:
            raise ValueError(f"Unknown TWIP settings: {', '.join(sorted(unknown))}")
        for name, expected in _LEGACY_OPTIONS.items():
            if name in config and config[name] != expected:
                raise ValueError(f"{name}={config[name]!r} selects a retired TWIP task variant")
        settings = cls(
            max_timesteps=config.get("max_timesteps", cls.max_timesteps),
            frame_skip=config.get("frame_skip", cls.frame_skip),
            position_max=config.get("position_max", cls.position_max),
            forward_velocity_max=config.get("forward_velocity_max", cls.forward_velocity_max),
            yaw_velocity_max=config.get("yaw_velocity_max", cls.yaw_velocity_max),
            pole_angle_max=config.get("pole_angle_max", cls.pole_angle_max),
            pole_angular_velocity_max=config.get("pole_angular_velocity_max", cls.pole_angular_velocity_max),
            wheel_velocity_max=config.get("wheel_velocity_max", cls.wheel_velocity_max),
            initial_distance_min=config.get("initial_distance_min", cls.initial_distance_min),
            initial_distance_max=config.get("initial_distance_max", cls.initial_distance_max),
            initial_pole_angle_std=config.get("initial_pole_angle_std", cls.initial_pole_angle_std),
            initial_pole_velocity_std=config.get("initial_pole_velocity_std", cls.initial_pole_velocity_std),
            goal_position_x=config.get("goal_position_x", cls.goal_position_x),
            goal_position_y=config.get("goal_position_y", cls.goal_position_y),
            goal_size_pos=config.get("goal_size_pos", cls.goal_size_pos),
            goal_size_vel=config.get("goal_size_vel", cls.goal_size_vel),
            fall_punish=config.get("fall_punish", cls.fall_punish),
            out_of_range_punish=config.get("out_of_range_punish", cls.out_of_range_punish),
            step_cost=config.get("step_cost", cls.step_cost),
            differential_ratio=config.get("differential_ratio", cls.differential_ratio),
            truncate_goalstep=config.get("truncate_goalstep", cls.truncate_goalstep),
            goalstep_reward=config.get("goalstep_reward", cls.goalstep_reward),
            pole_shaping_reward_ang=config.get("pole_shaping_reward_ang", cls.pole_shaping_reward_ang),
            pole_shaping_reward_vel=config.get("pole_shaping_reward_vel", cls.pole_shaping_reward_vel),
            soft_goal_width_vel=config.get("soft_goal_width_vel", cls.soft_goal_width_vel),
            cart_shaping_reward=config.get("cart_shaping_reward", cls.cart_shaping_reward),
            cart_shaping_width=config.get("cart_shaping_width", cls.cart_shaping_width),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        for name in ("max_timesteps", "frame_skip", "truncate_goalstep"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "position_max", "forward_velocity_max", "yaw_velocity_max",
            "pole_angle_max", "pole_angular_velocity_max", "wheel_velocity_max",
            "goal_size_pos", "goal_size_vel", "soft_goal_width_vel", "cart_shaping_width",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("initial_pole_angle_std", "initial_pole_velocity_std"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in (
            "goal_position_x", "goal_position_y", "goalstep_reward", "fall_punish",
            "out_of_range_punish", "step_cost", "pole_shaping_reward_ang",
            "pole_shaping_reward_vel", "cart_shaping_reward",
        ):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not np.isfinite(self.differential_ratio) or not 0 <= self.differential_ratio <= 1:
            raise ValueError("differential_ratio must lie in [0, 1]")
        if (
            not np.isfinite(self.initial_distance_min)
            or not np.isfinite(self.initial_distance_max)
            or not self.goal_size_pos < self.initial_distance_min <= self.initial_distance_max
        ):
            raise ValueError(
                "initial distances must satisfy "
                "goal_size_pos < initial_distance_min <= initial_distance_max"
            )
        if max(abs(self.goal_position_x), abs(self.goal_position_y)) + self.initial_distance_max > self.position_max:
            raise ValueError("initial positions must fit inside the position bounds")
