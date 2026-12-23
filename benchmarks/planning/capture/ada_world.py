"""Capture ADA's world for the planning corpus, and check it against the original.

The corpus carries ADA as collision geometry only: the robot's MJCF and ssrobot's
reference ADA scene, ``references/scenes/ada-cylinder.xml``, with every geom no contact
can involve removed, the meshes only those geoms used left out, and nothing else
changed, as ``geodude_world.py`` does for Geodude. It needs what the corpus does not:
ADA's assets at ``ADA_ASSETS``, ssrobot's reference pin for ADA. Run it from the
repository root, in an environment where
``ada-assets @ git+https://github.com/personalrobotics/ada_assets@<ADA_ASSETS>`` is
installed::

    python benchmarks/planning/capture/ada_world.py write --out DIR      # into the new DIR
    python benchmarks/planning/capture/ada_world.py check                # again, against the corpus
    python benchmarks/planning/capture/ada_world.py equivalence --out FILE   # against the original

``write`` produces, under ``DIR``, the corpus paths it owns:

- ``worlds/ada/``: the package, its ``ssrobot.toml`` and ``mujoco.toml`` verbatim,
  ``models/ada.xml`` collision-only, the meshes its collision geoms use, verbatim, and
  ``provenance.json``, which also holds each kept mesh's row of ada_assets'
  ``PROVENANCE.md``: its source, changes, origin, and license or clearance;
- ``scenes/ada-cylinder/scene.xml``: the reference scene, collision-only;
- ``licenses/``: the license texts those rows and the package name (``LICENSE_FILES``).

ADA's MJCF names few of its geoms, so a geom is matched to MuJoCo's compiled model by a
temporary name, given to every unnamed geom for one compile and removed before the
model is written. Everything else is ``geodude_world.py``'s rule: a geom is visual-only
when MuJoCo compiles it with ``contype`` and ``conaffinity`` zero and no ``<pair>`` names
it; a body that loses a geom and has no ``<inertial>`` gets the original compiled
model's; every number kept is the original's text.

``equivalence`` builds both worlds through ssrobot, as the oracle does, and requires the
same structure, and at sampled states, near-contact ones included, the same contacts,
poses and signed distance of every admitted pair, within ``TOLERANCE_M``.

The committed world was captured on Linux x86-64: the added inertials are MuJoCo's
arithmetic on mesh geometry, whose last bits may differ on another platform.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import math
import re
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ssrobot import RobotPackage, load_installed_package, load_package

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geodude_world import (  # a sibling script, not a package
    _collidable,
    _compiled,
    _excludes,
    _geometry,
    _installed_commit,
    _names,
    _numbers,
    _sha256,
    _World,
    fetch,
)

REPO = Path(__file__).resolve().parents[3]
CORPUS = REPO / "benchmarks" / "planning" / "ssrobot_planning_corpus" / "data"
WORLD = "worlds/ada"
SCENE = "scenes/ada-cylinder"
LICENSES = "licenses"
MODEL = "models/ada.xml"
PACKAGE_ROOT = "src/ada_assets"
PROVENANCE = "models/assets/PROVENANCE.md"
"""ada_assets' record of every mesh: its source, changes, origin and license."""
SOURCE_SCENE = "references/scenes/ada-cylinder.xml"
"""ssrobot's reference ADA scene, which the two-robot planning proof plans in."""

ADA_ASSETS = ("personalrobotics/ada_assets", "fe6e46b26d2cac7943b08be549454e598b06f91e")
"""ssrobot's reference pin for ADA (``references/robots.toml``)."""
OBJECT = "cylinder"
"""The scene's one object, a free body whose joint has no name."""

TOLERANCE_M = 1e-9
"""How far a frozen pair's signed distance may be from the original's."""
SEED = 0
SAMPLES = 400
"""States sampled uniformly over the joint ranges and the cylinder's workspace."""
NEAR_CONTACT = 100
"""Bisections from the start toward a colliding sample, each giving the two states that
bracket first contact within ``CONTACT_BAND_M``."""
CONTACT_BAND_M = 1e-3
BISECTIONS = 60
HORIZON_M = 1.0
"""Separations beyond this are reported as this by ``mj_geomDistance``."""
START = "resting"
"""The keyframe the bisections start from: the one ADA's MuJoCo profile starts it at."""
OBJECT_BOX = ((-0.6, 0.9), (-1.1, 0.5), (0.3, 1.5))
"""Where sampled states put the cylinder: around the table, the arm and the user."""

_GEOM, _BODY, _SITE, _JOINT = (
    mujoco.mjtObj.mjOBJ_GEOM,
    mujoco.mjtObj.mjOBJ_BODY,
    mujoco.mjtObj.mjOBJ_SITE,
    mujoco.mjtObj.mjOBJ_JOINT,
)
_UNNAMED = "corpus-capture-unnamed-"


# -- the pins ----------------------------------------------------------------------------


def check_pins() -> None:
    """The installed assets are the pinned commit, and it is ssrobot's reference pin."""
    reference = tomllib.loads((REPO / "references" / "robots.toml").read_text(encoding="utf-8"))
    (ada,) = [r for r in reference["robots"] if r["name"] == "ada"]
    if (ada["repository"], ada["commit"]) != ADA_ASSETS:
        raise SystemExit("ADA_ASSETS is not references/robots.toml's ADA pin")
    installed = _installed_commit("ada-assets")
    if installed != ADA_ASSETS[1]:
        raise SystemExit(f"ada-assets is installed at {installed}, not {ADA_ASSETS[1]}")


# -- collision only ----------------------------------------------------------------------


def _label(element: ET.Element, body: str) -> str:
    """A removed geom: its name, or its body and mesh, as ADA names few geoms."""
    name = element.get("name")
    if name is not None and not name.startswith(_UNNAMED):
        return name
    return f"{body}: {element.get('mesh') or element.get('type') or 'geom'}"


def collision_only(path: Path, header: str) -> tuple[bytes, list[str], dict[str, Any]]:
    """The MJCF at ``path`` with its visual-only geoms removed, as bytes; the mesh files
    its remaining geoms use, relative to the model's directory; and what was removed.
    Every kept element and number is the original's text, but for an ``<inertial>``
    added to each body that lost a geom and declared none, which is the original
    compiled model's."""
    model = mujoco.MjModel.from_xml_path(str(path))
    root = ET.fromstring(
        path.read_bytes(), parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    )
    for compiler in root.iter("compiler"):
        if compiler.get("inertiafromgeom") == "true":
            raise SystemExit(f"{path}: inertiafromgeom='true' would ignore an added <inertial>")
    worldbody = root.find("worldbody")
    assert worldbody is not None
    geoms = list(worldbody.iter("geom"))
    if len(geoms) != model.ngeom:
        raise SystemExit(f"{path}: {len(geoms)} <geom> elements, {model.ngeom} compiled geoms")
    unnamed = []
    for i, element in enumerate(geoms):
        if element.get("name") is None:
            element.set("name", f"{_UNNAMED}{i}")
            unnamed.append(element)
    # The same model with every geom named, compiled from the text with the original's
    # mesh directory, to read what MuJoCo makes of each geom by name.
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.meshdir = str(path.parent / spec.meshdir)
    named = spec.compile()
    if not (
        named.ngeom == model.ngeom
        and np.array_equal(named.geom_contype, model.geom_contype)
        and np.array_equal(named.geom_conaffinity, model.geom_conaffinity)
        and np.array_equal(named.geom_bodyid, model.geom_bodyid)
    ):
        raise SystemExit(f"{path}: naming its geoms changed the compiled model")
    paired = {int(g) for g in (*named.pair_geom1, *named.pair_geom2)}
    visual = {
        str(mujoco.mj_id2name(named, _GEOM, g))
        for g in range(named.ngeom)
        if named.geom_contype[g] == 0 and named.geom_conaffinity[g] == 0 and g not in paired
    }
    lost: dict[str, ET.Element] = {}
    removed: list[str] = []

    def walk(parent: ET.Element, body: str) -> None:
        for child in list(parent):
            if child.tag == "geom" and child.get("name") in visual:
                parent.remove(child)
                removed.append(_label(child, body))
                lost.setdefault(body, parent)
            elif child.tag == "body":
                walk(child, child.get("name", ""))
            elif child.tag == "frame":
                walk(child, body)

    walk(worldbody, "world")
    for element in unnamed:
        del element.attrib["name"]
    inertials = []
    for body, element in lost.items():
        if body == "world" or element.find("inertial") is not None:
            continue
        b = mujoco.mj_name2id(model, _BODY, body)
        if b < 0:
            raise SystemExit(f"{path}: a body that lost a geom has no name")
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
    meshdir = ""
    for compiler in root.iter("compiler"):
        meshdir = compiler.get("meshdir", meshdir)
    used = {g.get("mesh") for g in root.iter("geom")}
    kept: list[str] = []
    dropped: list[str] = []
    for asset in root.iter("asset"):
        for mesh in list(asset.findall("mesh")):
            file = mesh.get("file")
            relative = None if file is None else (Path(meshdir) / file).as_posix()
            if mesh.get("name") in used:
                if relative is not None:
                    kept.append(relative)
            else:
                asset.remove(mesh)
                if relative is not None:
                    dropped.append(relative)
        if asset.find("texture[@file]") is not None or asset.find("hfield") is not None:
            raise SystemExit(f"{path}: a texture or height field file would need a decision")
    kept_files = sorted(set(kept))
    ET.indent(root, space="  ")
    text = f"<!-- {header} -->\n" + ET.tostring(root, encoding="unicode") + "\n"
    return (
        text.encode(),
        kept_files,
        {
            "geoms_removed": sorted(removed),
            "inertials_added": sorted(inertials),
            "mesh_files_dropped": sorted(set(dropped) - set(kept_files)),
        },
    )


def mesh_provenance(text: str) -> dict[str, dict[str, str]]:
    """``PROVENANCE.md``'s table, by mesh file."""
    rows = {}
    for line in text.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if len(cells) != 5:
            raise SystemExit(f"{PROVENANCE}: a row without five cells: {line}")
        rows[cells[0].strip("`")] = dict(
            zip(
                ("immediate_source", "changes", "original_origin", "license"),
                cells[1:],
                strict=True,
            )
        )
    return rows


def write(out: Path) -> None:
    """Write the captured world, scene and licenses into the new directory ``out``."""
    check_pins()
    original = load_installed_package("ada_assets")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = fetch(*ADA_ASSETS, Path(tmp) / "ada_assets")
        root = source / PACKAGE_ROOT
        # The installed package is the pinned commit's, file for file.
        for f in original.files:
            if (original.root / f.path).read_bytes() != (root / f.path).read_bytes():
                raise SystemExit(f"the installed {f.path} is not {ADA_ASSETS[1]}'s")

        world = out / WORLD
        (world / MODEL).parent.mkdir(parents=True)
        xml, meshes, removed = collision_only(
            original.root / MODEL,
            f"Collision geometry only, frozen for the ssrobot planning corpus by "
            f"benchmarks/planning/capture/ada_world.py from {ADA_ASSETS[0]}@{ADA_ASSETS[1]} "
            f"{PACKAGE_ROOT}/{MODEL}. Visual-only geoms and the meshes only they used are "
            "removed; see provenance.json.",
        )
        (world / MODEL).write_bytes(xml)
        rows = mesh_provenance((root / PROVENANCE).read_text(encoding="utf-8"))
        copied = {}
        manifest = original.manifest
        mesh_paths = [f"{Path(MODEL).parent.as_posix()}/{m}" for m in meshes]
        for relative in ["ssrobot.toml", *(p.path for p in manifest.profiles), *mesh_paths]:
            data = (original.root / relative).read_bytes()
            (world / relative).parent.mkdir(parents=True, exist_ok=True)
            (world / relative).write_bytes(data)
            copied[relative] = _sha256(data)
        kept_rows = {}
        for relative in mesh_paths:
            name = Path(relative).name
            if name not in rows:
                raise SystemExit(f"{PROVENANCE} has no row for {name}")
            kept_rows[relative] = rows[name]

        frozen = load_package(world)
        reference = original.description.fingerprint()
        if frozen.description.fingerprint() != reference:
            raise SystemExit("the frozen package's description is not the original's")
        stray = {p.relative_to(world).as_posix() for p in world.rglob("*") if p.is_file()}
        stray -= {f.path for f in frozen.files}
        if stray:
            raise SystemExit(f"files outside the frozen package: {sorted(stray)}")

        scene_source = REPO / SOURCE_SCENE
        scene_xml, scene_meshes, scene_removed = collision_only(
            scene_source,
            "Collision geometry only, frozen for the ssrobot planning corpus by "
            "benchmarks/planning/capture/ada_world.py from ssrobot's "
            f"{SOURCE_SCENE}: the hospital table, "
            "a 4 cm cylinder on it, a floor, and the seated user's head. See "
            "worlds/ada/provenance.json.",
        )
        if scene_meshes:
            raise SystemExit(f"the scene's collision geoms use meshes: {scene_meshes}")
        (out / SCENE).mkdir(parents=True)
        (out / SCENE / "scene.xml").write_bytes(scene_xml)

        license_files = [("ada_assets-LICENSE.txt", "LICENSE")]
        for row in kept_rows.values():
            for name in re.findall(r"`licenses/([^`]+)`", row["license"]):
                entry = (name, f"{PACKAGE_ROOT}/models/assets/licenses/{name}")
                if entry not in license_files:
                    license_files.append(entry)
        (out / LICENSES).mkdir(parents=True)
        licenses = {}
        for name, relative in sorted(license_files):
            data = (source / relative).read_bytes()
            (out / LICENSES / name).write_bytes(data)
            licenses[name] = {
                "repository": ADA_ASSETS[0],
                "commit": ADA_ASSETS[1],
                "path": relative,
                "sha256": _sha256(data),
            }

    provenance = {
        "schema": "ssrobot_planning_corpus.WorldProvenance",
        "schema_version": 1,
        "world": "ada",
        "captured_by": {
            "script": "benchmarks/planning/capture/ada_world.py",
            "sha256": _sha256(Path(__file__).read_bytes()),
            "mujoco": mujoco.__version__,
        },
        "robot": {
            "repository": ADA_ASSETS[0],
            "commit": ADA_ASSETS[1],
            "package_root": PACKAGE_ROOT,
            "model": MODEL,
            "model_sha256": _sha256((original.root / MODEL).read_bytes()),
            "description_fingerprint": reference,
            "copied_verbatim": copied,
            "mesh_provenance": kept_rows,
            **removed,
        },
        "scene": {
            "source": {
                "repository": "personalrobotics/ssrobot",
                "path": SOURCE_SCENE,
                "sha256": _sha256(scene_source.read_bytes()),
            },
            **scene_removed,
        },
        "licenses": licenses,
    }
    (out / WORLD / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _files(root: Path) -> list[str]:
    """The corpus files this script owns under ``root``: its world, its scene, and the
    license files its provenance names."""
    owned = [
        p.relative_to(root).as_posix()
        for directory in (WORLD, SCENE)
        for p in (root / directory).rglob("*")
        if p.is_file()
    ]
    provenance = root / WORLD / "provenance.json"
    if provenance.is_file():
        names = json.loads(provenance.read_text(encoding="utf-8"))["licenses"]
        owned += [f"{LICENSES}/{name}" for name in names]
    return sorted(owned)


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
    print("the committed ADA world is what the pinned sources capture to")
    return 0


# -- equivalence -------------------------------------------------------------------------


class _AdaWorld(_World):
    """One compiled world, posed by joint name and, for the object, by body name."""

    def pose(self, qpos: dict[str, list[float]]) -> None:
        m, d = self.model, self.data
        d.qpos[:] = m.qpos0
        for name, values in qpos.items():
            if name == OBJECT:
                at = int(m.jnt_qposadr[m.body_jntadr[mujoco.mj_name2id(m, _BODY, OBJECT)]])
            else:
                at = int(m.jnt_qposadr[mujoco.mj_name2id(m, _JOINT, name)])
            d.qpos[at : at + len(values)] = values
        mujoco.mj_kinematics(m, d)


def _sample(model: Any, joints: list[str], rng: np.random.Generator) -> dict[str, list[float]]:
    qpos: dict[str, list[float]] = {}
    for joint in joints:
        j = mujoco.mj_name2id(model, _JOINT, joint)
        low, high = (float(v) for v in model.jnt_range[j])
        if not model.jnt_limited[j]:
            low, high = -math.pi, math.pi
        qpos[joint] = [float(rng.uniform(low, high))]
    position = [float(rng.uniform(lo, hi)) for lo, hi in OBJECT_BOX]
    quat = rng.normal(size=4)
    qpos[OBJECT] = [*position, *(float(v) for v in quat / np.linalg.norm(quat))]
    return qpos


def _between(
    a: dict[str, list[float]], b: dict[str, list[float]], t: float
) -> dict[str, list[float]]:
    out = {}
    for joint in a:
        values = [x + (y - x) * t for x, y in zip(a[joint], b[joint], strict=True)]
        if joint == OBJECT:
            quat = np.array(values[3:])
            values[3:] = [float(v) for v in quat / np.linalg.norm(quat)]
        out[joint] = values
    return out


def equivalence(corpus: Path) -> dict[str, Any]:
    """The frozen world in ``corpus`` against the original, built from the pin."""
    check_pins()
    original: RobotPackage = load_installed_package("ada_assets")
    frozen = load_package(corpus / WORLD)
    provenance = json.loads((corpus / WORLD / "provenance.json").read_text(encoding="utf-8"))
    scene_source = REPO / SOURCE_SCENE
    if _sha256(scene_source.read_bytes()) != provenance["scene"]["source"]["sha256"]:
        raise SystemExit(f"{SOURCE_SCENE} is not the scene that was captured")
    before = _AdaWorld(_compiled(original, scene_source))
    after = _AdaWorld(_compiled(frozen, corpus / SCENE / "scene.xml"))
    m0, m1 = before.model, after.model
    reference = tomllib.loads((REPO / "references" / "robots.toml").read_text(encoding="utf-8"))
    (pin,) = [r for r in reference["robots"] if r["name"] == "ada"]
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

    # Pairs that can change: at least one geom on a body that is not welded to the world.
    # The floor, the table, the wheelchair and the head touch one another at every state.
    weld = m1.body_weldid
    moving = np.array(
        [bool(weld[m1.geom_bodyid[a]] or weld[m1.geom_bodyid[b]]) for a, b in after.pairs]
    )
    joints = [j.name for j in frozen.description.joints]
    key = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_KEY, START)
    start = {
        j: [float(m1.key_qpos[key][m1.jnt_qposadr[mujoco.mj_name2id(m1, _JOINT, j)]])]
        for j in joints
    }
    at = int(m1.jnt_qposadr[m1.body_jntadr[mujoco.mj_name2id(m1, _BODY, OBJECT)]])
    start[OBJECT] = [float(v) for v in m1.qpos0[at : at + 7]]
    rng = np.random.default_rng(SEED)
    states = [_sample(m1, joints, rng) for _ in range(SAMPLES)]

    def least(state: dict[str, list[float]]) -> float:
        after.pose(state)
        return float(after.distances()[moving].min())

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
        near += int(abs(float(d1[moving].min())) <= CONTACT_BAND_M)
        colliding += int(float(d1[moving].min()) < 0)
    passed = worst <= TOLERANCE_M and verdicts == 0 and contacts == 0 and frames == 0
    return {
        "schema": "ssrobot_planning_corpus.WorldEquivalence",
        "schema_version": 1,
        "world": "ada",
        "original": {
            "ada_assets": ADA_ASSETS[1],
            "scene": SOURCE_SCENE,
            "scene_sha256": provenance["scene"]["source"]["sha256"],
        },
        "frozen_model_sha256": _sha256((corpus / WORLD / MODEL).read_bytes()),
        "frozen_scene_sha256": _sha256((corpus / SCENE / "scene.xml").read_bytes()),
        "structure": structure,
        "inertia_matches": inertia == 0.0,
        "geoms": {"original": int(m0.ngeom), "frozen": int(m1.ngeom)},
        "admitted_pairs": len(after.pairs),
        "pairs_that_can_change": int(moving.sum()),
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
