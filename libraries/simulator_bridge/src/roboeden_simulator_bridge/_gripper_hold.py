"""Physics-substep detection for the bilateral gripper hold."""
import math

import numpy as np


class GripperHold:
    def __init__(self, physics_hz):
        # Include both endpoints of a window covering at least 250 ms.
        self.samples = np.zeros((math.ceil(0.25 * physics_hz) + 1, 2))
        self.min_impulse = 1e-6 / physics_hz  # A 1 µN normal-force noise floor.
        self.clear()

    def clear(self):
        self.latched = False
        self.count = self.cursor = 0

    def update(self, positions, closed, signs, has_bilateral_contact):
        self.samples[self.cursor] = positions
        self.cursor = (self.cursor + 1) % len(self.samples)
        self.count = min(self.count + 1, len(self.samples))
        if (self.count == len(self.samples)
                and np.all((positions - closed) * signs > 1e-5)
                and np.all(np.ptp(self.samples, axis=0) < 0.0002)
                and has_bilateral_contact()):
            self.clear()
            self.latched = True
        return self.latched

    def state(self):
        # Fixed shape for checkpoint schema validation; discard stale ring slots.
        samples = self.samples.copy()
        samples[self.count:] = 0.
        return dict(latched=self.latched, count=self.count, cursor=self.cursor,
                    samples=samples.tolist())

    def validate_state(self, state):
        count, cursor = state['count'], state['cursor']
        if (not 0 <= count <= len(self.samples)
                or not 0 <= cursor < len(self.samples)
                or (count < len(self.samples) and cursor != count)
                or (state['latched'] and count)):
            raise ValueError('checkpoint_gripper_hold_state_invalid')

    def restore(self, state):
        self.validate_state(state)
        self.latched, self.count, self.cursor = state['latched'], state['count'], state['cursor']
        self.samples[:] = state['samples']


def has_bilateral_contact(contacts, fingers, robot, physx, min_impulse):
    """Both fingers must load one movable body, or one hull of a movable link."""
    by_finger = (set(), set())
    for contact in contacts:
        bodies = contact.bodies
        for i, body in enumerate(bodies):
            if body == fingers[0]:
                hits = by_finger[0]
            elif body == fingers[1]:
                hits = by_finger[1]
            else:
                continue
            other = bodies[1 - i]
            if isinstance(other, physx.PhysxRigidDynamicComponent) and not other.kinematic:
                # Separate convex pieces can belong to one rigid object.
                key = (other, None)
            elif (isinstance(other, physx.PhysxArticulationLinkComponent)
                  and other.articulation != robot):
                # Do not combine separate hulls (e.g. a drawer knob and fascia).
                movable = other
                while movable.parent is not None and movable.joint.type == 'fixed':
                    movable = movable.parent
                if movable.joint.type == 'fixed':
                    continue
                key = (other, contact.shapes[1 - i])
            else:
                continue
            if sum(abs(p.impulse @ p.normal) for p in contact.points) > min_impulse:
                hits.add(key)
                if key in by_finger[0] and key in by_finger[1]:
                    return True
            break
    return False
