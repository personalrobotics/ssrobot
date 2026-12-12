"""Capture Geodude's world for the planning corpus, and check it against the original.

The corpus carries Geodude as collision geometry only: the robot's MJCF and the recycling
scene with every geom no contact can involve removed, the meshes only those geoms used
left out, and nothing else changed. This script makes that world from the pinned sources
and checks it. It is not part of the corpus distribution, and it needs what the corpus
does not: Geodude, the application, at ``GEODUDE``, which installs the asset packages at
their pins. Run it from the repository root, in an environment where
``geodude @ git+https://github.com/personalrobotics/geodude@<GEODUDE>`` is installed::

    python corpus/capture/geodude_world.py write --out DIR      # into the new DIR
    python corpus/capture/geodude_world.py check                # again, against the corpus
    python corpus/capture/geodude_world.py equivalence --out FILE   # against the original

``write`` produces, under ``DIR``, the corpus paths it owns:

- ``worlds/geodude/``: the package, its ``ssrobot.toml`` and ``mujoco.toml`` verbatim,
  ``models/geodude/geodude.xml`` collision-only, the meshes its collision geoms use,
  verbatim, and ``provenance.json``;
- ``scenes/geodude-recycling/scene.xml``: the recycling demo's scene at seed 0, one can
  and both bins, as Geodude stages it, collision-only;
- ``licenses/``: the license of every source the world is derived from, and ``NOTICE.md``.

Why not MuJoCo's own writer: ``MjSpec.to_xml`` and ``mj_saveLastXML`` in MuJoCo 4.0.1
print six significant digits and normalize quaternions, so a re-saved model is not the
original's geometry. The MJCF is edited as XML instead, and every number kept is the
original's text. A geom is visual-only when MuJoCo compiles it with ``contype`` and
``conaffinity`` zero and no ``<pair>`` names it, which is what MuJoCo's ``discardvisual``
drops and what ssrobot's planning model leaves out. A body that loses a geom and has no
``<inertial>`` gets one, the original compiled model's, so the frozen model's masses and
inertias are the original's.

``equivalence`` builds both worlds through ssrobot, as the oracle does, and requires that
names, the description, ``contype``/``conaffinity``, excludes and allowances are the
same, and that at sampled states, near-contact ones included, MuJoCo's contacts and
every admitted pair's signed distance are the same within ``TOLERANCE_M``.

The committed world was captured on Linux x86-64: the inertials are MuJoCo's arithmetic
on mesh geometry, whose last bits may differ on another platform.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import importlib.metadata
import io
import itertools
import json
import math
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ssrobot import RobotPackage, load_installed_package, load_package
from ssrobot.mujoco import MujocoRuntime, materialize_world_from

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "corpus" / "ssrobot_planning_corpus" / "data"
WORLD = "worlds/geodude"
SCENE = "scenes/geodude-recycling"
LICENSES = "licenses"
OWNED = (WORLD, SCENE, LICENSES)
"""The corpus paths this script writes; ``corpus/tools/freeze.py`` copies them."""
MODEL = "models/geodude/geodude.xml"

GEODUDE_ASSETS = ("personalrobotics/geodude_assets", "9b53f79af2dd68a6eb14a41afde77c989a99c5dc")
"""ssrobot's reference pin for Geodude (``references/robots.toml``), which Geodude pins."""
PRL_ASSETS = ("personalrobotics/prl_assets", "5838b06bcb287633d86326920bf3647e90ba4b38")
"""The objects' and fixtures' assets, at Geodude's pin."""
GEODUDE = ("personalrobotics/geodude", "88fe6b330fc683d1548dfd133dec7214e361a3c7")
"""The application that stages the recycling scene, and whose planner comparison
(``scripts/planner_comparison.py``) the clutter problem is taken from."""
OBJECTS = {"can": 1}
SEED = 0
"""``scripts/planner_comparison.py``'s scene: the recycling demo's at seed 0, one can."""

LICENSE_FILES = (
    ("geodude_assets-LICENSE.txt", GEODUDE_ASSETS, "LICENSE"),
    (
        "robotiq_2f140-LICENSE.txt",
        GEODUDE_ASSETS,
        "src/geodude_assets/models/robotiq_2f140/LICENSE",
    ),
    (
        "universal_robots_ur5e-LICENSE.txt",
        GEODUDE_ASSETS,
        "src/geodude_assets/models/universal_robots_ur5e/LICENSE",
    ),
    ("prl_assets-LICENSE.txt", PRL_ASSETS, "LICENSE"),
)
"""Each license the corpus ships, the repository it comes from, and its path there."""

NOTICE = """\
# Third-party content in the planning corpus

The corpus is released under the MIT license, as ssrobot is. Its Geodude world is
derived from the sources below and was frozen by `corpus/capture/geodude_world.py` in
the ssrobot repository, which records each source's commit and each copied file's sha256
in `worlds/geodude/provenance.json`. Only collision geometry was kept.

- `worlds/geodude/`: Geodude's package, its MJCF and the meshes its collision geoms
  use, from [{ga}@{ga_c}](https://github.com/{ga}/tree/{ga_c}). MIT,
  `geodude_assets-LICENSE.txt`.
- The 2F-140 grippers in `worlds/geodude/models/geodude/geodude.xml`, and every `.stl`
  mesh there: the Robotiq 2F-140 MJCF of that repository (`models/robotiq_2f140`),
  derived from ROS-Industrial's description. BSD-2-Clause, `robotiq_2f140-LICENSE.txt`.
- The UR5e arms in `worlds/geodude/models/geodude/geodude.xml`: the UR5e MJCF of that
  repository (`models/universal_robots_ur5e`), derived from ROS-Industrial's
  description. No UR5e mesh is included. BSD-3-Clause,
  `universal_robots_ur5e-LICENSE.txt`.
- `scenes/geodude-recycling/scene.xml`: the can and the recycling bins of
  [{pa}@{pa_c}](https://github.com/{pa}/tree/{pa_c}), as
  [{gd}@{gd_c}](https://github.com/{gd}/tree/{gd_c}) stages them. MIT,
  `prl_assets-LICENSE.txt`.

The `ur5_like` packages are ssrobot's own example package, under ssrobot's MIT license.
"""

TOLERANCE_M = 1e-9
"""How far a frozen pair's signed distance may be from the original's."""
SAMPLES = 400
"""States sampled uniformly over the joint ranges and the can's workspace."""
NEAR_CONTACT = 100
"""Bisections from the start toward a colliding sample, each giving the two states that
bracket first contact within ``CONTACT_BAND_M``."""
CONTACT_BAND_M = 1e-3
BISECTIONS = 60
HORIZON_M = 1.0
"""Separations beyond this are reported as this by ``mj_geomDistance``."""
CAN_BOX = ((-0.9, 0.9), (-1.0, 0.2), (0.6, 1.6))
"""Where sampled states put the can: the space around the worktop the arms reach."""

_GEOM, _BODY, _SITE, _JOINT = (
    mujoco.mjtObj.mjOBJ_GEOM,
    mujoco.mjtObj.mjOBJ_BODY,
    mujoco.mjtObj.mjOBJ_SITE,
    mujoco.mjtObj.mjOBJ_JOINT,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _numbers(values: Any) -> str:
    return " ".join(repr(float(v)) for v in values)


# -- the pins ----------------------------------------------------------------------------


def _installed_commit(distribution: str) -> str:
    direct = importlib.metadata.distribution(distribution).read_text("direct_url.json")
    commit = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
    if not isinstance(commit, str):
        raise SystemExit(f"{distribution} is not installed from a git commit")
    return commit


def check_pins() -> None:
    """The installed application and assets are the pinned commits, and Geodude's pin is
    ssrobot's reference pin."""
    reference = tomllib.loads((REPO / "references" / "robots.toml").read_text(encoding="utf-8"))
    (geodude,) = [r for r in reference["robots"] if r["name"] == "geodude"]
    if (geodude["repository"], geodude["commit"]) != GEODUDE_ASSETS:
        raise SystemExit("GEODUDE_ASSETS is not references/robots.toml's Geodude pin")
    for distribution, (_, commit) in (
        ("geodude", GEODUDE),
        ("geodude-assets", GEODUDE_ASSETS),
        ("prl-assets", PRL_ASSETS),
    ):
        installed = _installed_commit(distribution)
        if installed != commit:
            raise SystemExit(f"{distribution} is installed at {installed}, not {commit}")


def fetch(repository: str, commit: str, into: Path) -> Path:
    """The repository at ``commit``, from GitHub's archive, extracted under ``into``."""
    url = f"https://codeload.github.com/{repository}/tar.gz/{commit}"
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        archive.extractall(into, filter="data")
    (top,) = list(into.iterdir())
    return top


# -- collision only ----------------------------------------------------------------------


def collision_only(path: Path, header: str) -> tuple[bytes, list[str], dict[str, Any]]:
    """The MJCF at ``path`` with its visual-only geoms removed, as bytes; the mesh files
    its remaining geoms use; and what was removed. Every kept element and number is the
    original's text, but for an ``<inertial>`` added to each body that lost a geom and
    declared none, which is the original compiled model's."""
    model = mujoco.MjModel.from_xml_path(str(path))
    paired = {int(g) for g in (*model.pair_geom1, *model.pair_geom2)}
    visual = set()
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, _GEOM, g)
        if not name:
            raise SystemExit(f"{path}: geom {g} has no name, so it cannot be matched")
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0 and g not in paired:
            visual.add(name)
    if len({mujoco.mj_id2name(model, _GEOM, g) for g in range(model.ngeom)}) != model.ngeom:
        raise SystemExit(f"{path}: geom names repeat")
    root = ET.fromstring(
        path.read_bytes(), parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    )
    for compiler in root.iter("compiler"):
        if compiler.get("inertiafromgeom") == "true":
            raise SystemExit(f"{path}: inertiafromgeom='true' would ignore an added <inertial>")
    lost: dict[str, ET.Element] = {}

    def walk(parent: ET.Element, body: str) -> None:
        for child in list(parent):
            if child.tag == "geom" and child.get("name") in visual:
                parent.remove(child)
                lost.setdefault(body, parent)
            elif child.tag == "body":
                walk(child, child.get("name", ""))
            elif child.tag == "frame":
                walk(child, body)

    worldbody = root.find("worldbody")
    assert worldbody is not None
    walk(worldbody, "world")
    removed = sorted(visual)
    if sum(1 for _ in root.iter("geom") if _.get("name") in visual):
        raise SystemExit(f"{path}: a visual geom is outside the worldbody")
    inertials = []
    for body, element in lost.items():
        if body == "world" or element.find("inertial") is not None:
            continue
        b = mujoco.mj_name2id(model, _BODY, body)
        element.insert(
            0,
            ET.Element(
                "inertial",
                {
                    "pos": _numbers(model.body_ipos[b]),
                    "quat": _numbers(model.body_iquat[b]),
                    "mass": repr(float(model.body_mass[b])),
                    "diaginertia": _numbers(model.body_inertia[b]),
                },
            ),
        )
        inertials.append(body)
    used = {g.get("mesh") for g in root.iter("geom")}
    kept: list[str] = []
    dropped: list[str] = []
    for asset in root.iter("asset"):
        for mesh in list(asset.findall("mesh")):
            file = mesh.get("file")
            if mesh.get("name") in used:
                if file is not None:
                    kept.append(file)
            else:
                asset.remove(mesh)
                if file is not None:
                    dropped.append(file)
        if asset.find("texture[@file]") is not None or asset.find("hfield") is not None:
            raise SystemExit(f"{path}: a texture or height field file would need a decision")
    kept_files = sorted(set(kept))
    ET.indent(root, space="  ")
    text = f"<!-- {header} -->\n" + ET.tostring(root, encoding="unicode") + "\n"
    return (
        text.encode(),
        kept_files,
        {
            "geoms_removed": removed,
            "inertials_added": sorted(inertials),
            "mesh_files_dropped": sorted(set(dropped) - set(kept_files)),
        },
    )


def stage_original(out: Path, package: RobotPackage) -> Path:
    """The recycling scene at ``SEED``, staged by Geodude into the new directory ``out``,
    as ``scripts/planner_comparison.py`` stages it."""
    from geodude import recycling
    from geodude.scene import stage_scene

    scene: Path = stage_scene(out, package, objects=OBJECTS, fixtures=recycling.BINS, seed=SEED)
    return scene


def write(out: Path) -> None:
    """Write the captured world, scene and licenses into the new directory ``out``."""
    check_pins()
    original = load_installed_package("geodude_assets")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        sources = {
            repository: fetch(repository, commit, Path(tmp) / repository.split("/")[1])
            for repository, commit in (GEODUDE_ASSETS, PRL_ASSETS)
        }
        root = sources[GEODUDE_ASSETS[0]] / "src" / "geodude_assets"
        # The installed package is the pinned commit's, file for file.
        for f in original.files:
            if (original.root / f.path).read_bytes() != (root / f.path).read_bytes():
                raise SystemExit(f"the installed {f.path} is not {GEODUDE_ASSETS[1]}'s")

        world = out / WORLD
        (world / MODEL).parent.mkdir(parents=True)
        xml, meshes, removed = collision_only(
            original.root / MODEL,
            f"Collision geometry only, frozen for the ssrobot planning corpus by "
            f"corpus/capture/geodude_world.py from {GEODUDE_ASSETS[0]}@{GEODUDE_ASSETS[1]} "
            f"src/geodude_assets/{MODEL}. Visual-only geoms and the meshes only they used are "
            "removed; see provenance.json.",
        )
        (world / MODEL).write_bytes(xml)
        copied = {}
        manifest = original.manifest
        verbatim = ["ssrobot.toml", *(p.path for p in manifest.profiles)]
        verbatim += [f"{Path(MODEL).parent.as_posix()}/{m}" for m in meshes]
        for relative in verbatim:
            data = (original.root / relative).read_bytes()
            (world / relative).parent.mkdir(parents=True, exist_ok=True)
            (world / relative).write_bytes(data)
            copied[relative] = _sha256(data)

        frozen = load_package(world)
        reference = original.description.fingerprint()
        if frozen.description.fingerprint() != reference:
            raise SystemExit("the frozen package's description is not the original's")
        stray = {p.relative_to(world).as_posix() for p in world.rglob("*") if p.is_file()}
        stray -= {f.path for f in frozen.files}
        if stray:
            raise SystemExit(f"files outside the frozen package: {sorted(stray)}")

        staged = stage_original(Path(tmp) / "scene", original)
        scene_xml, scene_meshes, scene_removed = collision_only(
            staged,
            f"Collision geometry only, frozen for the ssrobot planning corpus by "
            f"corpus/capture/geodude_world.py: the recycling scene at seed {SEED} with {OBJECTS}, "
            f"as {GEODUDE[0]}@{GEODUDE[1]} stages it from {PRL_ASSETS[0]}@{PRL_ASSETS[1]}.",
        )
        if scene_meshes:
            raise SystemExit(f"the scene's collision geoms use meshes: {scene_meshes}")
        (out / SCENE).mkdir(parents=True)
        (out / SCENE / "scene.xml").write_bytes(scene_xml)
        staged_manifest = json.loads((staged.parent / "manifest.json").read_text())

        (out / LICENSES).mkdir(parents=True)
        licenses = {}
        for name, (repository, commit), relative in LICENSE_FILES:
            data = (sources[repository] / relative).read_bytes()
            (out / LICENSES / name).write_bytes(data)
            licenses[name] = {
                "repository": repository,
                "commit": commit,
                "path": relative,
                "sha256": _sha256(data),
            }
        (out / LICENSES / "NOTICE.md").write_text(
            NOTICE.format(
                ga=GEODUDE_ASSETS[0],
                ga_c=GEODUDE_ASSETS[1],
                pa=PRL_ASSETS[0],
                pa_c=PRL_ASSETS[1],
                gd=GEODUDE[0],
                gd_c=GEODUDE[1],
            ),
            encoding="utf-8",
        )

    provenance = {
        "schema": "ssrobot_planning_corpus.WorldProvenance",
        "schema_version": 1,
        "world": "geodude",
        "captured_by": {
            "script": "corpus/capture/geodude_world.py",
            "sha256": _sha256(Path(__file__).read_bytes()),
            "mujoco": mujoco.__version__,
        },
        "robot": {
            "repository": GEODUDE_ASSETS[0],
            "commit": GEODUDE_ASSETS[1],
            "package_root": "src/geodude_assets",
            "model": MODEL,
            "model_sha256": _sha256((original.root / MODEL).read_bytes()),
            "description_fingerprint": reference,
            "copied_verbatim": copied,
            **removed,
        },
        "scene": {
            "staged_by": {
                "repository": GEODUDE[0],
                "commit": GEODUDE[1],
                "call": "geodude.scene.stage_scene(out, package, objects={'can': 1}, "
                "fixtures=geodude.recycling.BINS, seed=0)",
            },
            "assets": {"repository": PRL_ASSETS[0], "commit": PRL_ASSETS[1]},
            "staged_manifest": staged_manifest,
            **scene_removed,
        },
        "licenses": licenses,
    }
    (out / WORLD / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _files(root: Path) -> list[str]:
    return sorted(
        p.relative_to(root).as_posix()
        for owned in OWNED
        for p in (root / owned).rglob("*")
        if p.is_file()
    )


def check(corpus: Path) -> int:
    """Capture again and compare with ``corpus``'s copy, byte for byte."""
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / "captured"
        write(fresh)
        mine, theirs = _files(fresh), _files(corpus)
        _, mismatch, errors = filecmp.cmpfiles(fresh, corpus, mine, shallow=False)
        if mine != theirs or mismatch or errors:
            print(f"the captured world differs: {sorted(set(mine) ^ set(theirs)) + mismatch}")
            return 1
    print("the committed Geodude world is what the pinned sources capture to")
    return 0


# -- equivalence -------------------------------------------------------------------------


def _compiled(package: RobotPackage, scene: Path) -> Any:
    """The world of ``package`` and ``scene`` as the oracle compiles it."""
    runtime = MujocoRuntime(package, scene=scene)
    runtime.open(package.description)
    world = runtime.world()
    runtime.close()
    return materialize_world_from(package, world=world, scene=scene).model


def _names(model: Any, kind: Any, count: int) -> list[str]:
    return [str(mujoco.mj_id2name(model, kind, i)) for i in range(count)]


def _collidable(model: Any) -> list[int]:
    return [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]


def _geometry(model: Any, g: int) -> tuple[Any, ...]:
    """What a collision geom is: its name, body, type, size, filter, placement and mesh."""
    mesh = int(model.geom_dataid[g])
    vertices: str | None = None
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        vertices = _sha256(model.mesh_vert[start : start + count].tobytes())
    return (
        mujoco.mj_id2name(model, _GEOM, g),
        mujoco.mj_id2name(model, _BODY, int(model.geom_bodyid[g])),
        int(model.geom_type[g]),
        tuple(float(v) for v in model.geom_size[g]),
        int(model.geom_contype[g]),
        int(model.geom_conaffinity[g]),
        float(model.geom_margin[g]),
        float(model.geom_gap[g]),
        tuple(float(v) for v in model.geom_pos[g]),
        tuple(float(v) for v in model.geom_quat[g]),
        vertices,
    )


def _excludes(model: Any) -> list[tuple[str, ...]]:
    return sorted(
        tuple(sorted(str(mujoco.mj_id2name(model, _BODY, b)) for b in (s >> 16, s & 0xFFFF)))
        for s in (int(v) for v in model.exclude_signature)
    )


def _admitted(model: Any) -> list[tuple[int, int]]:
    """Every pair of geoms MuJoCo's contact filter admits: ``contype``/``conaffinity``,
    ``<exclude>``, and bodies welded together or to their parent."""
    excluded = {frozenset((int(s) >> 16, int(s) & 0xFFFF)) for s in model.exclude_signature}
    parent_filter = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    weld = [int(w) for w in model.body_weldid]
    pairs = []
    for g1, g2 in itertools.combinations(_collidable(model), 2):
        if not (
            model.geom_contype[g1] & model.geom_conaffinity[g2]
            or model.geom_contype[g2] & model.geom_conaffinity[g1]
        ):
            continue
        b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
        w1, w2 = weld[b1], weld[b2]
        if w1 == w2:
            continue
        p1, p2 = weld[int(model.body_parentid[w1])], weld[int(model.body_parentid[w2])]
        if parent_filter and w1 and w2 and (w1 == p2 or w2 == p1):
            continue
        if frozenset((b1, b2)) in excluded:
            continue
        pairs.append((g1, g2))
    return pairs


class _World:
    """One compiled world, posed by joint and object name."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.pairs = _admitted(model)
        self.pair_names = [
            (str(mujoco.mj_id2name(model, _GEOM, a)), str(mujoco.mj_id2name(model, _GEOM, b)))
            for a, b in self.pairs
        ]

    def pose(self, qpos: dict[str, list[float]]) -> None:
        m, d = self.model, self.data
        d.qpos[:] = m.qpos0
        for joint, values in qpos.items():
            at = int(m.jnt_qposadr[mujoco.mj_name2id(m, _JOINT, joint)])
            d.qpos[at : at + len(values)] = values
        mujoco.mj_kinematics(m, d)

    def distances(self) -> np.ndarray:
        return np.array(
            [
                mujoco.mj_geomDistance(self.model, self.data, a, b, HORIZON_M, None)
                for a, b in self.pairs
            ]
        )

    def contacts(self) -> list[tuple[str, ...]]:
        m, d = self.model, self.data
        mujoco.mj_collision(m, d)
        return sorted(
            tuple(sorted(str(mujoco.mj_id2name(m, _GEOM, int(g))) for g in d.contact.geom[i]))
            for i in range(d.ncon)
        )

    def frames(self) -> np.ndarray:
        return np.concatenate(
            [self.data.xpos.ravel(), self.data.xquat.ravel(), self.data.site_xpos.ravel()]
        )


def _sample(model: Any, joints: list[str], rng: np.random.Generator) -> dict[str, list[float]]:
    qpos: dict[str, list[float]] = {}
    for joint in joints:
        j = mujoco.mj_name2id(model, _JOINT, joint)
        low, high = (float(v) for v in model.jnt_range[j])
        if not model.jnt_limited[j]:
            low, high = -math.pi, math.pi
        qpos[joint] = [float(rng.uniform(low, high))]
    position = [float(rng.uniform(lo, hi)) for lo, hi in CAN_BOX]
    quat = rng.normal(size=4)
    qpos["can_0/can_joint"] = [*position, *(float(v) for v in quat / np.linalg.norm(quat))]
    return qpos


def _between(
    a: dict[str, list[float]], b: dict[str, list[float]], t: float
) -> dict[str, list[float]]:
    out = {}
    for joint in a:
        values = [x + (y - x) * t for x, y in zip(a[joint], b[joint], strict=True)]
        if joint == "can_0/can_joint":
            quat = np.array(values[3:])
            values[3:] = [float(v) for v in quat / np.linalg.norm(quat)]
        out[joint] = values
    return out


def equivalence(corpus: Path) -> dict[str, Any]:
    """The frozen world in ``corpus`` against the original, built from the pins."""
    check_pins()
    original = load_installed_package("geodude_assets")
    frozen = load_package(corpus / WORLD)
    provenance = json.loads((corpus / WORLD / "provenance.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        staged = stage_original(Path(tmp) / "scene", original)
        if (
            json.loads((staged.parent / "manifest.json").read_text())
            != (provenance["scene"]["staged_manifest"])
        ):
            raise SystemExit("Geodude stages another scene than the one captured")
        before = _World(_compiled(original, staged))
    after = _World(_compiled(frozen, corpus / SCENE / "scene.xml"))
    m0, m1 = before.model, after.model
    reference = tomllib.loads((REPO / "references" / "robots.toml").read_text(encoding="utf-8"))
    (pin,) = [r for r in reference["robots"] if r["name"] == "geodude"]
    described = [(f.name, f.parent) for f in frozen.description.frames] == [
        (f.name, f.parent) for f in original.description.frames
    ]
    structure = {
        "description_fingerprint": frozen.description.fingerprint()
        == original.description.fingerprint()
        == pin["expect"]["fingerprint"],
        "frames": described,
        "collision_allowances": frozen.description.collision_allowances
        == original.description.collision_allowances,
        "bodies": _names(m0, _BODY, m0.nbody) == _names(m1, _BODY, m1.nbody),
        "joints": _names(m0, _JOINT, m0.njnt) == _names(m1, _JOINT, m1.njnt),
        "sites": _names(m0, _SITE, m0.nsite) == _names(m1, _SITE, m1.nsite),
        "actuators": _names(m0, mujoco.mjtObj.mjOBJ_ACTUATOR, m0.nu)
        == _names(m1, mujoco.mjtObj.mjOBJ_ACTUATOR, m1.nu),
        "body_placement": bool(
            np.array_equal(m0.body_pos, m1.body_pos) and np.array_equal(m0.body_quat, m1.body_quat)
        ),
        "joint_ranges": bool(np.array_equal(m0.jnt_range, m1.jnt_range)),
        "collision_geoms": [_geometry(m0, g) for g in _collidable(m0)]
        == [_geometry(m1, g) for g in _collidable(m1)],
        "no_visual_geoms": len(_collidable(m1)) == m1.ngeom,
        "excludes": _excludes(m0) == _excludes(m1),
        "admitted_pairs": before.pair_names == after.pair_names,
    }
    inertia = max(
        float(np.max(np.abs(getattr(m0, k) - getattr(m1, k))))
        for k in ("body_mass", "body_inertia", "body_ipos", "body_iquat")
    )
    if not all(structure.values()):
        failed = sorted(k for k, ok in structure.items() if not ok)
        return {"passed": False, "structure": structure, "failed": failed}

    joints = [j.name for j in frozen.description.joints]
    start = {
        j: [float(m1.key_qpos[0][m1.jnt_qposadr[mujoco.mj_name2id(m1, _JOINT, j)]])] for j in joints
    }
    can = int(m1.jnt_qposadr[mujoco.mj_name2id(m1, _JOINT, "can_0/can_joint")])
    start["can_0/can_joint"] = [float(v) for v in m1.qpos0[can : can + 7]]
    rng = np.random.default_rng(SEED)
    states = [_sample(m1, joints, rng) for _ in range(SAMPLES)]

    def least(state: dict[str, list[float]]) -> float:
        after.pose(state)
        return float(after.distances().min())

    if least(start) < 0:
        raise SystemExit("the start is in contact")
    bracketed = 0
    while bracketed < NEAR_CONTACT:
        far = _sample(m1, joints, rng)
        if least(far) >= 0:
            continue
        lo, hi = 0.0, 1.0
        for _ in range(BISECTIONS):
            mid = (lo + hi) / 2
            gap = least(_between(start, far, mid))
            if gap < 0:
                hi = mid
                continue
            lo = mid
            if gap <= CONTACT_BAND_M and least(_between(start, far, hi)) >= -CONTACT_BAND_M:
                states += [_between(start, far, lo), _between(start, far, hi)]
                bracketed += 1
                break

    worst = 0.0
    verdicts = contacts = frames = near = 0
    colliding = 0
    for state in states:
        before.pose(state)
        after.pose(state)
        d0, d1 = before.distances(), after.distances()
        worst = max(worst, float(np.max(np.abs(d0 - d1))))
        verdicts += int(np.sum((d0 < 0) != (d1 < 0)))
        contacts += int(before.contacts() != after.contacts())
        frames += int(not np.array_equal(before.frames(), after.frames()))
        near += int(abs(float(d1.min())) <= CONTACT_BAND_M)
        colliding += int(float(d1.min()) < 0)
    passed = worst <= TOLERANCE_M and verdicts == 0 and contacts == 0 and frames == 0
    return {
        "schema": "ssrobot_planning_corpus.WorldEquivalence",
        "schema_version": 1,
        "world": "geodude",
        "original": {
            "geodude_assets": GEODUDE_ASSETS[1],
            "prl_assets": PRL_ASSETS[1],
            "geodude": GEODUDE[1],
        },
        "frozen_model_sha256": _sha256((corpus / WORLD / MODEL).read_bytes()),
        "frozen_scene_sha256": _sha256((corpus / SCENE / "scene.xml").read_bytes()),
        "structure": structure,
        "inertia_matches": inertia == 0.0,
        "geoms": {"original": int(m0.ngeom), "frozen": int(m1.ngeom)},
        "admitted_pairs": len(after.pairs),
        "seed": SEED,
        "states": {
            "uniform": SAMPLES,
            "near_contact": 2 * NEAR_CONTACT,
            "total": len(states),
            "within_contact_band": near,
            "colliding": colliding,
        },
        "contact_band_m": CONTACT_BAND_M,
        "tolerance_m": TOLERANCE_M,
        "worst_distance_difference_m": worst,
        "distances_within_tolerance": worst <= TOLERANCE_M,
        "distances_identical": worst == 0.0,
        "verdict_mismatches": verdicts,
        "contact_set_mismatches": contacts,
        "frame_mismatches": frames,
        "passed": passed,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("write").add_argument("--out", type=Path, required=True)
    commands.add_parser("check").add_argument("--corpus", type=Path, default=CORPUS)
    eq = commands.add_parser("equivalence")
    eq.add_argument("--corpus", type=Path, default=CORPUS)
    eq.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "write":
        write(args.out)
        print(f"wrote {args.out}")
        return 0
    if args.command == "check":
        return check(args.corpus)
    result = equivalence(args.corpus)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
