# Simulated human assistance

`human_help_apple_to_table()` is a zero-argument manipulation tool, explicitly labelled
human assistance. It moves `red_apple` to a developer-selected free tabletop site in
the reconstructed scene. It is not evidence of autonomous grasping or reaching.

The skill uses the usual action log and TextContent/ImageContent feedback, but skips
robot initialization, perception models and motion planning. The simulation host alone
runs `simulation.py`, changes the apple pose, clears its velocities and refreshes RGB-D.
Only this named operation is accepted over the authenticated session; arbitrary actor
names/poses are not accepted. Old observation IDs are invalidated, and perception memory
is marked invalid. Other robot sessions without the callback reject the operation.

This example assumes a floor apple and the original clear table site. It does not
implement held-object transfer, clutter-aware placement, human communication, settling
verification, or real-hardware assistance. Scene truth is confined to this explicit
simulation exception and host-only evidence; it is not exposed to ordinary skills.
