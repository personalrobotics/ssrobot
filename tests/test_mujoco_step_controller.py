"""A controller running inside every physics step of MujocoRuntime (the ``controller`` hook)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from ssrobot import (
    JointCommand,
    JointMode,
    ObservationRequest,
    RobotContext,
    SsrobotError,
    load_package,
)
from ssrobot.mujoco import MujocoRuntime, render_handle
from tests.conftest import ROOT

FIXTURE = ROOT / "examples" / "packages" / "mujoco_arm"
ARM = ("shoulder", "elbow", "wrist")
SUBSTEPS = 5
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


class Recorder:
    """Records its calls. Stops the robot at physics step ``stop`` of step ``tick``."""

    def __init__(self, tick: int | None = None, stop: int | None = None) -> None:
        self.calls: list[tuple[int, str]] = []
        self.ticks = 0
        self.tick, self.stop = tick, stop
        self.steps = 0

    def begin_tick(self, model: Any, data: Any) -> None:
        self.ticks += 1
        self.steps = 0
        self.calls.append((self.ticks, "begin_tick"))

    def after_step1(self, model: Any, data: Any) -> None:
        self.calls.append((self.ticks, "after_step1"))

    def after_step2(self, model: Any, data: Any) -> bool:
        self.steps += 1
        self.calls.append((self.ticks, "after_step2"))
        return self.ticks == self.tick and self.steps == self.stop


def _run(controller: Recorder | None, ticks: int) -> dict[str, Any]:
    """Hold a moving arm command for ``ticks`` steps; the states and what the runtime did."""
    package = load_package(FIXTURE)
    runtime = MujocoRuntime(package, keyframe="home", substeps=SUBSTEPS, controller=controller)
    states, submitted, health = [], [], []
    with RobotContext(package.description, runtime) as ctx:
        handle = render_handle(ctx)
        start = ctx.observe(ObservationRequest(channels=("arm_q",))).readings[0].value
        assert isinstance(start, tuple)
        for k in range(ticks):
            command = JointCommand(
                group="arm",
                joints=ARM,
                mode=JointMode.POSITION,
                values=tuple(q + 0.02 * (k + 1) for q in start),
            )
            try:
                ctx.submit(command)
                submitted.append("accepted")
            except SsrobotError as e:
                submitted.append(e.code)
            ctx.step()
            handle.capture()
            state = np.zeros(mujoco.mj_stateSize(handle.model, STATE))
            mujoco.mj_getState(handle.model, handle.data, state, STATE)
            states.append(state)
            health.append(ctx.state.value)
        diagnostic = None if runtime._fault is None else runtime._fault.diagnostic
    return {
        "states": states,
        "submitted": submitted,
        "health": health,
        "fault": None if diagnostic is None else [diagnostic.code, diagnostic.message],
    }


def test_a_passive_controller_changes_nothing(artifacts: Path) -> None:
    """Split stepping through a controller that writes nothing equals plain mj_step bit for
    bit, and the controller is called once per step and around every physics step."""
    plain = _run(None, 6)
    recorder = Recorder()
    hooked = _run(recorder, 6)
    pairs = zip(plain["states"], hooked["states"], strict=True)
    equal = [a.tobytes() == b.tobytes() for a, b in pairs]
    per_tick = ["begin_tick", *["after_step1", "after_step2"] * SUBSTEPS]
    report = {"bitwise_equal_per_step": equal, "calls_per_step": per_tick, "ticks": recorder.ticks}
    (artifacts / "passive.json").write_text(json.dumps(report, indent=2) + "\n")
    assert all(equal)
    assert recorder.calls == [(t, c) for t in range(1, 7) for c in per_tick]


def test_a_controller_stop_faults_the_runtime(artifacts: Path) -> None:
    """A controller that stops the robot at physics step 3 of step 2 faults the runtime with
    controller_stop: later commands are refused, physics goes on without the controller, and
    the clock keeps whole steps."""
    recorder = Recorder(tick=2, stop=3)
    run = _run(recorder, 4)
    plain = _run(None, 4)
    report = {
        "submitted": run["submitted"],
        "health": run["health"],
        "fault": run["fault"],
        "controller_ticks": recorder.ticks,
        "calls_in_stopped_step": [c for t, c in recorder.calls if t == 2],
        "first_step_equals_plain": run["states"][0].tobytes() == plain["states"][0].tobytes(),
        "time_after_last_step": float(run["states"][-1][0]),
    }
    (artifacts / "stop.json").write_text(json.dumps(report, indent=2) + "\n")
    assert run["submitted"] == ["accepted", "accepted", "faulted", "faulted"]
    assert run["fault"] is not None and run["fault"][0] == "controller_stop"
    assert "physics step 3 of 5" in run["fault"][1]
    assert recorder.ticks == 2  # not called once faulted
    assert report["calls_in_stopped_step"] == ["begin_tick", *["after_step1", "after_step2"] * 3]
    assert report["first_step_equals_plain"]
    assert report["time_after_last_step"] == pytest.approx(4 * SUBSTEPS * 0.002, abs=1e-12)


def test_a_controller_must_have_the_three_calls() -> None:
    package = load_package(FIXTURE)
    with pytest.raises(SsrobotError) as e:
        MujocoRuntime(package, controller=object())  # type: ignore[arg-type]
    assert e.value.code == "invalid_argument"
