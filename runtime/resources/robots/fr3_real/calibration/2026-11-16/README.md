# Optical extrinsics update — 2026-11-16

The five supplied archive files are preserved byte-for-byte. They are calibration
source evidence, not executable instructions. `integration_validation.json`
records the offline frame-conversion check; it is not physical accuracy acceptance.

- `extrinsics.json`: frozen 40-pose result; translations in metres and RGB optical axes.
- `../../cameras.json`: maintained planner camera mounts. Wrist TCP-to-camera is
  composed with the URDF hand-to-TCP transform to retain the hand parent.
- `../../transforms.json`: updated wrist, external and board transforms. Historical
  table/fixture transforms are unchanged and not revalidated by this calibration.
- `../../calibration_status.json`: absolute accuracy remains unverified. Internal
  consistency is not automatically promoted to a global acceptance boolean;
  supplier split and refined-board holdout evidence is retained in this directory.

Intrinsics, device serials, native RGB/depth extrinsics, robot geometry, skills,
control limits and motion authorization are unchanged. Old capture packages and
source export manifests remain historical evidence; do not reuse their camera
poses for a newly calibrated capture. Recreate observations, scene geometry and
plans using the new profile; do not resume an old trajectory with a new calibration.
