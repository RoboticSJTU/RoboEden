"""Place a held object on a horizontal shelf and withdraw through its open front."""

from .place_on_horizontal_surface import plan_and_execute_placement


def place_on_shelf(controller, request):
    return plan_and_execute_placement(controller, request, shelf=True)
