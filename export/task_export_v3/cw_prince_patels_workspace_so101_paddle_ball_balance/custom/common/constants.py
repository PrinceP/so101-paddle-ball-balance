"""Numbers shared by the task code. They match the locally trained policy
(github.com/PrinceP/so101-paddle-ball-balance, so101_balance/env.py)."""

ROBOT = "robot"
BALL = "ball"

ARM_JOINTS = (r".*___[1-5]$",)      # joints _1.._5 (policy-controlled)
BLADE_GEOM = r".*paddle_blade$"
BALL_GEOM = r".*ball_geom$"

BLADE_RADIUS = 0.08
BLADE_HALF_THICKNESS = 0.008
BALL_RADIUS = 0.02

CONTROL_HZ = 50
SIM_TIMESTEP = 0.002
DECIMATION = 10
EPISODE_SECONDS = 10.0
ACTION_SCALE = 0.025                 # rad per control step at |a| = 1

# Servo model of the public SO-101 MJCF (TheRobotStudio/SO-ARM100, class sts3215).
SERVO_KP = 998.22
SERVO_KV = 2.731
SERVO_ARMATURE = 0.028
SERVO_FORCE = 3.35
