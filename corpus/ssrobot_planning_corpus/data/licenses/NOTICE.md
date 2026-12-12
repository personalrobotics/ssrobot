# Third-party content in the planning corpus

The corpus is released under the MIT license, as ssrobot is. Its Geodude world is
derived from the sources below and was frozen by `corpus/capture/geodude_world.py` in
the ssrobot repository, which records each source's commit and each copied file's sha256
in `worlds/geodude/provenance.json`. Only collision geometry was kept.

- `worlds/geodude/`: Geodude's package, its MJCF and the meshes its collision geoms
  use, from [personalrobotics/geodude_assets@9b53f79af2dd68a6eb14a41afde77c989a99c5dc](https://github.com/personalrobotics/geodude_assets/tree/9b53f79af2dd68a6eb14a41afde77c989a99c5dc). MIT,
  `geodude_assets-LICENSE.txt`.
- The 2F-140 grippers in `worlds/geodude/models/geodude/geodude.xml`, and every `.stl`
  mesh there: the Robotiq 2F-140 MJCF of that repository (`models/robotiq_2f140`),
  derived from ROS-Industrial's description. BSD-2-Clause, `robotiq_2f140-LICENSE.txt`.
- The UR5e arms in `worlds/geodude/models/geodude/geodude.xml`: the UR5e MJCF of that
  repository (`models/universal_robots_ur5e`), derived from ROS-Industrial's
  description. No UR5e mesh is included. BSD-3-Clause,
  `universal_robots_ur5e-LICENSE.txt`.
- `scenes/geodude-recycling/scene.xml`: the can and the recycling bins of
  [personalrobotics/prl_assets@5838b06bcb287633d86326920bf3647e90ba4b38](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38), as
  [personalrobotics/geodude@88fe6b330fc683d1548dfd133dec7214e361a3c7](https://github.com/personalrobotics/geodude/tree/88fe6b330fc683d1548dfd133dec7214e361a3c7) stages them. MIT,
  `prl_assets-LICENSE.txt`.

The `ur5_like` packages are ssrobot's own example package, under ssrobot's MIT license.
