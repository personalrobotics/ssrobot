"""What ssrobot's planning-to-execution pipeline does with the motions sscbirrt reported
valid that are not (sscbirrt#295, sscbirrt#296).

The planning corpus caught them: sscbirrt's results, recorded under the corpus's reports,
whose own validation says valid but whose motion comes inside the request's clearance
between the states sscbirrt checks (#295) or leaves the request's path constraint by up
to sscbirrt's ``membership_tolerance`` (#296).

``RobotContext.execute`` submits only what ``RobotContext.prepare`` returns, and that is
``preparation.prepare`` with the plan's own planning scene, the planner's validator for
its request, and the runtime's trajectory contract. Each case is passed through exactly
that call, with the contract the MuJoCo runtime declares for the case's world. The
stored results are replayed rather than replanned, so the plans are sscbirrt's own and do
not depend on its search.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from ssrobot import PlanResult, SsrobotError, loads
from ssrobot.mujoco import MujocoRuntime
from ssrobot.package import load_package
from ssrobot.planning import CBiRRT
from ssrobot.planning._frames import matrix, region
from ssrobot.preparation import prepare
from ssrobot.scene import SceneSnapshot

DATA = Path(__file__).resolve().parents[1] / "corpus" / "ssrobot_planning_corpus" / "data"
RECORDS = (
    Path(__file__).resolve().parents[1] / "corpus" / "reports" / "0.4.0" / "sscbirrt" / "records"
)


def _case(problem_id: str, seed: int):  # type: ignore[no-untyped-def]
    problem = json.loads((DATA / "problems" / problem_id / "problem.json").read_text())
    package = load_package(DATA / problem["world"]["package"])
    snapshot = loads((DATA / "problems" / problem_id / "snapshot.json").read_bytes(), SceneSnapshot)
    result = loads((RECORDS / problem_id / str(seed) / "result.json").read_bytes(), PlanResult)
    assert result.request.snapshot == snapshot.fingerprint()
    runtime = MujocoRuntime(package, scene=DATA / problem["world"]["scene"])
    contract = runtime.open(package.description).trajectory
    assert contract is not None
    request = result.request
    scene = runtime.planning_scene(snapshot, request.group, clearance_m=request.clearance_m)
    planner = CBiRRT.from_package(package, problem["manipulator"])
    return runtime, package, scene, planner, contract, result


@pytest.mark.parametrize(
    ("problem_id", "seed"),
    [
        ("dev-clutter", 3),
        ("dev-free-space", 2),
        ("dev-held-object", 2),
        ("eval-geodude-held-object", 0),
        ("eval-geodude-held-object", 4),
    ],
)
def test_a_motion_inside_clearance_between_sscbirrts_checks_never_reaches_execution(
    problem_id: str, seed: int
) -> None:
    """sscbirrt#295: sscbirrt checks states 0.05 apart, and its path or smoothed trajectory
    comes inside the clearance between them. Preparation checks the command as executed,
    one waypoint per control period, so the validator samples it far more densely, and
    the command is refused before anything reaches the runtime."""
    runtime, package, scene, planner, contract, result = _case(problem_id, seed)
    try:
        assert all(v.valid for v in result.validation)
        with pytest.raises(SsrobotError) as refused:
            prepare(
                result,
                scene,
                validator=planner.validator(result.request, scene),
                description=package.description,
                contract=contract,
            )
        assert refused.value.code == "execution_unready"
        assert "compiled_motion: the command as executed: collision" in refused.value.message
    finally:
        runtime.close()


def test_a_command_outside_its_path_constraint_is_refused_on_one_seed() -> None:
    """sscbirrt#296, seed 4: the smoothed trajectory leaves the region by 1.02 mrad,
    more than sscbirrt's membership tolerance, and preparation refuses the command."""
    runtime, package, scene, planner, contract, result = _case("eval-ada-constrained-cartesian", 4)
    try:
        with pytest.raises(SsrobotError) as refused:
            prepare(
                result,
                scene,
                validator=planner.validator(result.request, scene),
                description=package.description,
                contract=contract,
            )
        assert refused.value.code == "execution_unready"
        assert "compiled_motion: the command as executed: path_constraint" in refused.value.message
    finally:
        runtime.close()


@pytest.mark.xfail(
    strict=True,
    reason="sscbirrt's validator accepts states within membership_tolerance (1e-3) outside "
    "a path constraint, and preparation validates the command with it (#338)",
)
def test_every_executed_state_keeps_to_the_path_constraint() -> None:
    """sscbirrt#296, seed 2: the command preparation accepts must keep the request's path
    constraint at every waypoint, by sstsr's own distance, which is exact up to round-off
    and is what the contract means by inside (docs/planning.md). It does not: 445 of its
    waypoints are up to 0.85 mrad outside, within sscbirrt's membership tolerance, so
    every readiness check passes and ``execute`` would submit it."""
    runtime, package, scene, planner, contract, result = _case("eval-ada-constrained-cartesian", 2)
    try:
        request = result.request
        try:
            prepared = prepare(
                result,
                scene,
                validator=planner.validator(request, scene),
                description=package.description,
                contract=contract,
            )
        except SsrobotError as e:
            assert e.code == "execution_unready"  # refusing it is the other correct outcome
            return
        regions = [region(t) for t in request.path_constraint]
        assert request.frame is not None
        outside = max(
            float(r.distance(matrix(scene.forward_kinematics(tuple(q), request.frame)))[0])
            for q in prepared.command.positions
            for r in regions
        )
        assert outside <= 1e-9, f"the executed command leaves the region by {outside:.3g}"
    finally:
        runtime.close()
