"""Convert MuJoCo sensors to the policy observation and head contact."""

import mujoco
import numpy as np
import numpy.typing as npt


# Observation:
# (x, y, cos(yaw), sin(yaw), forward_velocity, yaw_velocity,
#  pole_angle, pole_angular_velocity, left_wheel_velocity,
#  right_wheel_velocity)
class ObservationProcessor:
    def __init__(self, model: mujoco.MjModel):
        self.id_root_x = self._sensor_address(model, "root_x")
        self.id_root_y = self._sensor_address(model, "root_y")
        self.id_root_z = self._sensor_address(model, "root_z")
        self.id_vx = self._sensor_address(model, "root_vx")
        self.id_vy = self._sensor_address(model, "root_vy")
        self.id_vz = self._sensor_address(model, "root_vz")
        self.id_pt = self._sensor_address(model, "pole_theta")
        self.id_po = self._sensor_address(model, "pole_omega")
        self.id_wl = self._sensor_address(model, "wheel_left")
        self.id_wr = self._sensor_address(model, "wheel_right")
        self.id_head = self._sensor_address(model, "head_touch")

    def step(
        self,
        data: mujoco.MjData,
    ) -> tuple[npt.NDArray[np.float32], float]:
        sensordata = data.sensordata
        x = sensordata[self.id_root_x]
        y = sensordata[self.id_root_y]
        yaw = sensordata[self.id_root_z]
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        vx = sensordata[self.id_vx]
        vy = sensordata[self.id_vy]
        yaw_velocity = sensordata[self.id_vz]
        forward_velocity = vx * cos_yaw + vy * sin_yaw
        pole_angle = sensordata[self.id_pt]
        pole_angular_velocity = sensordata[self.id_po]
        left_wheel_velocity = sensordata[self.id_wl]
        right_wheel_velocity = sensordata[self.id_wr]
        touch = float(sensordata[self.id_head])
        observation = np.array(
            [
                x,
                y,
                cos_yaw,
                sin_yaw,
                forward_velocity,
                yaw_velocity,
                pole_angle,
                pole_angular_velocity,
                left_wheel_velocity,
                right_wheel_velocity,
            ],
            dtype=np.float32,
        )
        return observation, touch

    @staticmethod
    def _sensor_address(model: mujoco.MjModel, name: str) -> int:
        return int(model.sensor(name).adr[0])
