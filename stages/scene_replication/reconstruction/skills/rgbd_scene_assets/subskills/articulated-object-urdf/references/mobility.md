# Required Articulation Mobility Check

Verify physical opening, release and closing with the selected export. A valid URDF or a directly positioned preview proves none of them. Initial penetration, binding, false interior barriers, unintended stops and unsupported self-motion block delivery.

## Deliver the Mechanism, Not the Test Drive

Separate initial joint position, delivered joint dynamics, and temporary actuation. A demonstrated open–hold–close sequence establishes motion and travel, not self-closing behavior. Never infer a spring, detent, latch or powered return from a commanded hold or return. If no authorized evidence supports an active or restoring mechanism, deliver a passive joint with zero position-drive stiffness. Retain justified damping, friction and travel limits; the loader's default drive target must not turn the initial position into a restoring setpoint. If evidence supports a return or retention mechanism, model and verify that behavior instead of suppressing it.

Use diagnostic actuation only within the test. Restore the delivered joint properties and remove the test input before observing release. Never package a diagnostic positional servo or require the robot to hold a passive drawer open merely because the reconstruction test used a servo.

## Check the Selected Export

Use the production loader, selected URDF/collisions and delivered materials, contact offsets, gravity, friction, damping, limits and root pose. Include relevant obstacles and loads. An isolated check can diagnose the furniture but cannot certify its assembled placement.

1. **Inspect rest.** Look for unintended penetration and persistent conflicting contacts. When blocked, inspect named contact pairs; camera or robot motion is not joint motion.
2. **Open by physical actuation.** Apply a plausible bounded effort or temporary drive in the permitted direction. Do not prescribe the measured joint position during motion. Log position over time, effort, resistance and contacts, including intermediate states. Normal supports, designed stops and expected resistance are allowed; unexplained blockage is not.
3. **Release and observe.** Remove the external effort or temporary drive and step simulation with the delivered dynamics. Record the release position, subsequent joint motion, duration, contacts and delivered drive settings. Observe for long enough to assess the intended next operation. For a passive drawer, release from a settled open pose and confirm that it remains usable without external holding or unsupported drift toward the closed stop. A driven hold is not a release check. Test intended return or retention behavior where evidence supports it.
4. **Close and confirm use.** Use the intended closing action or verified return mechanism. Check endpoints, intermediate states and support for relevant loads. Direct positioning is only for diagnostic starts or renders.

Justify effort, duration and tolerances from asset scale and intended use. Do not apply a universal force threshold or extreme force to get a pass. A diagnostic drive does not prove autonomous robot success.

## Repair and Delivery

Repair the affected part or joint in Reconstruction. Keep accepted exterior and physical parameters unless evidence justifies change. Use Blender MCP for authored edits and preserve the source. Regenerate affected CuACD link collisions from current complete metric visuals; remove stale hulls from the motion envelope.

Do not hide binding by disabling collisions, removing load-bearing walls, reducing friction/contact offsets, skipping the obstructed range via zero/limits or teleporting through it.

Rerun only affected checks. Record resource hashes, delivered and temporary drive settings, opening/release/closing traces, contacts and useful images/video outside the bundle. Reuse the evidence in assembly when still valid. Explicitly report failed or unrun checks; do not publish the asset as manipulation-ready or send it downstream for grasp/force tuning.
