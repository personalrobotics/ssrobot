"""The simulated world: which package model and profile a MuJoCo world is built from,
and how that model is composed with a scene and compiled. ``MujocoRuntime``, its
planning scenes, and ``materialize_world`` all build a world here, so they build the
same one."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mujoco

from ssrobot.errors import CapabilityError, ValidationError
from ssrobot.mujoco._model import (
    MUJOCO_VERSION,
    MujocoProfile,
    load_profile,
    select_model,
    select_profile,
    versions,
)
from ssrobot.mujoco._scene import SceneSource
from ssrobot.package import ModelEntry, ProfileEntry, RobotPackage

_FREE = mujoco.mjtJoint.mjJNT_FREE
_BALL = int(mujoco.mjtJoint.mjJNT_BALL)
_SIZES = {int(_FREE): (7, 6)}  # qpos and qvel sizes; slide and hinge: 1, 1

# MuJoCo 4 warns when a spec is attached with an empty prefix, since the result may not
# save correctly. A scene's names are kept unprefixed on purpose, and a composed spec is
# compiled, never saved. MuJoCo's default handler prints the warning and appends it to
# MUJOCO_LOG.TXT in the working directory, so compile_world handles exactly it.
_EMPTY_PREFIX = "Attaching a spec with an empty prefix"
_HANDLER = threading.Lock()  # MuJoCo's warning handler is process-wide.


@contextmanager
def _unprefixed_attach() -> Iterator[None]:
    """Ignore MuJoCo's empty-prefix attach warning, and only it, while composing.
    Any other MuJoCo warning goes to the handler installed before, or, if there was
    none, becomes a Python ``RuntimeWarning``."""
    with _HANDLER, warnings.catch_warnings():
        warnings.filterwarnings("ignore", _EMPTY_PREFIX, UserWarning)
        previous = mujoco.get_mju_user_warning()

        def handle(message: str) -> None:
            if message.startswith(_EMPTY_PREFIX):
                return
            if previous is None:
                warnings.warn(f"MuJoCo: {message}", RuntimeWarning, stacklevel=2)
            else:
                previous(message)

        mujoco.set_mju_user_warning(handle)
        try:
            yield
        finally:
            mujoco.set_mju_user_warning(previous)


def _subtree_joints(body: Any) -> list[Any]:
    """The joints of a spec body's descendants, below it."""
    found = []
    for child in body.bodies:
        found += [*child.joints, *_subtree_joints(child)]
    return found


def _kind(body: Any) -> str:
    """A top-level scene body's kind: ``object``, one free joint on it and no other joint
    below; ``fixture``, no joints at all; ``articulated``, only slide and hinge joints on
    it or below, at least one. Anything else is an invalid scene: a ball joint's
    quaternion state is not yet validated or tested, so it is refused."""
    own = [j.type for j in body.joints]
    below = [j.type for j in _subtree_joints(body)]
    if _BALL in [int(t) for t in own + below]:
        raise ValidationError(
            "invalid_scene",
            f"{body.name!r} has a ball joint; an articulated object may have only slide "
            "and hinge joints",
            path=f"scene: {body.name}",
        )
    if own == [_FREE] and not below:
        return "object"
    if not own and not below:
        return "fixture"
    if _FREE not in own and _FREE not in below:
        return "articulated"
    raise ValidationError(
        "invalid_scene",
        f"{body.name!r} must have one free joint and no other (an object), no joints (a "
        "fixture), or only slide and hinge joints (an articulated object)",
        path=f"scene: {body.name}",
    )


def subtree_addresses(model: Any, body: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The ``qpos`` and ``qvel`` addresses of every joint of top-level body ``body`` and
    its descendants, in MuJoCo's joint order: one per slide or hinge."""
    qpos: list[int] = []
    qvel: list[int] = []
    for j in range(model.njnt):
        if int(model.body_rootid[int(model.jnt_bodyid[j])]) != body:
            continue
        nq, nv = _SIZES.get(int(model.jnt_type[j]), (1, 1))
        at, dof = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
        qpos += range(at, at + nq)
        qvel += range(dof, dof + nv)
    return tuple(qpos), tuple(qvel)


def require_version() -> None:
    """Fail unless the installed, loaded, and compiled MuJoCo are the supported version."""
    found = versions()
    if set(found) != {MUJOCO_VERSION}:
        installed, loaded, compiled = found
        raise CapabilityError(
            "unsupported_backend_version",
            f"MuJoCo {MUJOCO_VERSION} is required; installed {installed}, "
            f"loaded {loaded}, compiled {compiled}",
        )


def select(
    package: RobotPackage, profile: str | None
) -> tuple[ProfileEntry | None, MujocoProfile, ModelEntry]:
    """The MuJoCo profile entry (``profile``, or the package's only one), the profile it
    loads, and the model it compiles."""
    entry = select_profile(package, profile)
    loaded = MujocoProfile() if entry is None else load_profile(package, entry)
    return entry, loaded, select_model(package, loaded, entry)


def compile_world(
    model_path: Path,
    scene: SceneSource | None,
    *,
    excludes: Sequence[tuple[str, str]] = (),
    path: str = "model",
    collidable_only: bool = False,
) -> tuple[Any, dict[str, str]]:
    """Compile the robot model at ``model_path`` with ``scene``'s bodies, from the
    scene's bytes read once, and with a contact exclude for each body pair in
    ``excludes``. Return the model and each top-level scene body's kind (``object``,
    ``fixture``, or ``articulated``; see ``_kind``). ``path`` names the model in errors.
    ``collidable_only`` compiles with MuJoCo's ``discardvisual``: geoms no contact can
    involve and the meshes only they use are left out, after their mass is counted, and
    so is every material and texture. A model for kinematics and contacts, not for
    rendering."""
    try:
        spec = mujoco.MjSpec.from_file(str(model_path))
    except ValueError as e:
        raise ValidationError("model_compile_failed", str(e), path=path) from None
    kinds: dict[str, str] = {}
    if scene is not None:
        try:
            child = scene.spec()
        except (ValueError, UnicodeDecodeError) as e:
            raise ValidationError("invalid_scene", str(e), path="scene") from None
        for body in child.worldbody.bodies:
            if not body.name:
                raise ValidationError(
                    "invalid_scene", "every top-level scene body needs a name", path="scene"
                )
            kinds[body.name] = _kind(body)
        with _unprefixed_attach():
            spec.attach(child, frame=spec.worldbody.add_frame(), prefix="")
    for first, second in excludes:
        exclude = spec.add_exclude()
        exclude.bodyname1, exclude.bodyname2 = first, second
    if collidable_only:
        spec.compiler.discardvisual = True
    try:
        with _unprefixed_attach():
            model = spec.compile()
    except ValueError as e:
        message = str(e).strip()
        if scene is None:
            raise ValidationError("model_compile_failed", message, path=path) from None
        code = "scene_conflict" if "repeated name" in message else "invalid_scene"
        raise ValidationError(code, message, path="scene") from None
    return model, kinds
