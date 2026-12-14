# Link5 simulation collision pieces

These 13 convex meshes replace only `fr3v2_1_link5` collisions in SAPIEN through `robot_config.json.simulation_collision_meshes`. Paths are robot-package-relative. Vertices are in the original link5 frame, in metres. Source visuals, inertia, kinematics, limits, gripper meshes, SRDF and published planning spheres remain unchanged.

A single convex hull fills the source mesh's wrist recess and falsely blocks the hand at a demonstrated observation pose. The pieces preserve that recess without disabling self-collision pairs. Their summed volume is approximately 1,797.3 ml versus 1,786.6 ml for the source mesh; this sum includes overlaps and is not exact union volume.

Source: `assets/franka_description/meshes/robots/fr3v2_1/collision/link5.stl`, relative to the robot package root. This mesh and its license remain in the package. `provenance.json` records source/piece hashes and generation settings. CoACD is required only for explicit regeneration, not startup.

From the repository root, regenerate in the supported main environment:

```bash
python runtime/resources/robots/fr3_real/tools/build_simulation_collision.py
```

Run native physics validation in a separate process from CoACD. The maintained regression is `tests/test_simulation_collision_meshes.py`. It exercises the configured loader, former blocked pose, preserved mass/inertia and collision groups, and enabled link5 self-contact at a deliberately overlapping pose. This is simulator validation, not a real-hardware collision certification.
