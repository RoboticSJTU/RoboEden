"""Application selects the adapter; policy uses only the neutral API."""
import argparse
import json
import numpy as np
from robot_interface import SimulatorBridge, JointPositionCommand, OutputConfig
from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig


def run_algorithm(bridge):
    obs = bridge.reset(seed=0)
    arm_target = obs.robot_state.joint_positions.astype(float)
    arm_target[0] += .03
    measured = []
    for opening in [1.0, 0.25, 0.75, 0.0]:
        command = JointPositionCommand(np.r_[arm_target, opening])
        for _ in range(40):
            result = bridge.step(command)
            obs = result.observation
            if result.done:
                break
        measured.append({'target': opening, 'measured': obs.robot_state.gripper_position,
                         'max_arm_error_rad': float(np.max(np.abs(obs.robot_state.joint_positions-arm_target)))})
        if result.done:
            break
    print(json.dumps({'cameras': [image.name for image in obs.images], 'action_dim': bridge.robot_info.action_dim,
                      'gripper_positions': measured}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--record', action='store_true')
    p.add_argument('--output-dir', default='runtime/libraries/simulator_bridge/records')
    args = p.parse_args()
    with SimulatorBridge(PhysicsBackend(PhysicsConfig()),
            OutputConfig(enabled=args.record, directory=args.output_dir)) as bridge:
        run_algorithm(bridge)
        if bridge.output_directory is not None:
            print('Records:', bridge.output_directory)
