"""Cart-pole equations of motion with explicit Euler integration."""

import numpy as np
import numpy.typing as npt
from numba import njit


@njit("void(f4[:], f4[:], f4[:])", cache=True)
def cartpole_dynamics(
    state: npt.NDArray[np.float32],
    action: npt.NDArray[np.float32],
    params: npt.NDArray[np.float32],
) -> None:
    """Advance (position, velocity, angle, angular velocity) in place."""
    position, velocity, angle, angular_velocity = state
    gravity, cart_mass, pole_mass, half_length, timestep, force_scale = params
    force = force_scale * action[0]
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)

    total_mass = cart_mass + pole_mass
    temp = (force + pole_mass * half_length * angular_velocity**2 * sin_angle) / total_mass
    angular_acceleration = (gravity * sin_angle - cos_angle * temp) / (
        half_length * (4.0 / 3.0 - pole_mass * cos_angle**2 / total_mass)
    )
    acceleration = temp - pole_mass * half_length * angular_acceleration * cos_angle / total_mass

    state[0] += timestep * velocity
    state[1] += timestep * acceleration
    state[2] += timestep * angular_velocity
    state[3] += timestep * angular_acceleration


class CartPoleSystem:
    """Physical parameters; ``l`` is half the pole length and ``fs`` scales force."""

    def __init__(self, config: dict | None = None):
        config = {} if config is None else config
        self.params = np.array(
            [
                config.get("g", 9.8),
                config.get("mc", 1.0),
                config.get("mp", 0.1),
                config.get("l", 0.5),
                config.get("dt", 0.02),
                config.get("fs", 10.0),
            ],
            dtype=np.float32,
        )

    def step(
        self,
        state: npt.NDArray[np.float32],
        action: npt.NDArray[np.float32],
    ) -> None:
        cartpole_dynamics(state, action, self.params)
