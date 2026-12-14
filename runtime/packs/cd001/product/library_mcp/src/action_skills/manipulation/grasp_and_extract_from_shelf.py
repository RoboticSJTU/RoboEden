"""Grasp a visible shelf object and carry it out along a shallow rising path."""

from .grasp_with_vertical_lift import plan_and_execute_pick


def grasp_and_extract_from_shelf(controller, request):
    return plan_and_execute_pick(controller, request, extraction=True)
