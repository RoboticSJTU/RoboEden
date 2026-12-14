# Immutable source provenance

`original_robot.urdf` preserves the portable manufacturer-derived source bytes from the supplied calibration archive. The relative `assets` link resolves its original mesh references without duplication. `franka_description_package.xml` and the asset license retain upstream attribution. The maintained `robot.urdf` adds only the documented fixed grasp frame and collision names; see `../frame_adapter.json`.

`export_manifest.json` records SHA-256 for every original robot-export file. The complete unmodified archive/export remains in the task-local onboarding evidence and in the user-supplied `RoboEden_FR3_Calibration_2026-11-11.zip`, bound by the archive digest in `../provenance.json`. Original controller URDF and calibration bundle contain historical machine paths; they are preserved there, not rewritten or made runtime deployment configuration. Archive installers and upstream instruction files are not authoritative repository instructions.

Selected portable calibration/validation evidence is retained under `../calibration/`; its original engineering accuracy limitations still apply. `../tools/rgbd_adapter.py` is the inspected, unchanged read-only rectification adapter, not a hardware acquisition or execution driver.
