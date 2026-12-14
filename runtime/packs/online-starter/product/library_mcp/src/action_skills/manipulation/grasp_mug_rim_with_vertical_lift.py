"""Pinch a mug wall with one finger inside and one outside, then lift."""
from roboeden_action_tools.mug_rim_grasp import mug_rim_candidates
from .grasp_with_vertical_lift import execute_vertical_lift_grasp


def grasp_mug_rim_with_vertical_lift(controller, request):
    return execute_vertical_lift_grasp(controller, request, candidate_provider=mug_rim_candidates)
