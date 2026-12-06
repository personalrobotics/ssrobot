"""The UR5-like example robot, from the installed wheel, makes the motion a grasp needs.

Usage: python -P scripts/check_ur5_like.py

ssik builds its closed-form solver for the arm, and from home the hand moves 8 cm
straight down holding its orientation, keeping 5 mm from everything: the straight approach
ssgrasping's grasp makes. Fails unless that executes.
"""

import ssrobot
import ssrobot.demo
from ssrobot import OffsetGoal
from ssrobot.mujoco import MujocoRuntime
from ssrobot.planning import CBiRRT

package_dir, scene = ssrobot.demo.example_files("ur5_like")
package = ssrobot.load_package(package_dir)
planner = CBiRRT.from_package(package, "arm")
kinematics = planner.kinematics
assert kinematics is not None and kinematics.name == "ssik:ikgeo.three_parallel", kinematics
with ssrobot.RobotContext(package.description, MujocoRuntime(package, scene=scene)) as ctx:
    arm = ctx.manipulator("arm")
    # Down 8 cm in a straight line, holding the hand's orientation, from home and
    # keeping 5 mm from everything: the motion a grasp's approach makes.
    goal = OffsetGoal(
        direction=(0.0, 0.0, -1.0), distance=0.08, position_tolerance=1e-3, rotation_tolerance=1e-2
    )
    plan = arm.plan(goal, planner=planner, clearance_m=0.005)
    status = ctx.run_until(ctx.execute(plan, planner=planner), max_ticks=5_000)
    print(
        status.state.value,
        kinematics.name,
        plan.trajectory and round(plan.trajectory.duration, 2),
        "s",
    )
    assert status.state.value == "succeeded"
