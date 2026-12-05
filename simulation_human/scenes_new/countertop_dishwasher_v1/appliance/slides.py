"""Twin side-slide profiles (metres); local Z is relative to the owning link."""


def slide_parts(fixed):
    for side in (-1, 1):
        if fixed:
            # Outboard web fastened to the frame; two flanges capture the tongue.
            yield (side * 0.1815, 0.031, 0.064), (0.003, 0.362, 0.024), "enamel"
            for z in (0.053, 0.075):
                yield (side * 0.1775, 0.031, z), (0.011, 0.362, 0.002), "steel"
            yield (side * 0.178, 0.211, 0.064), (0.010, 0.003, 0.022), "enamel"
        else:
            # A rearward tail keeps 54 mm of engagement at full extension.
            yield (side * 0.1775, 0.041, 0.017), (0.004, 0.326, 0.014), "steel"
            for y in (-0.097, 0.098):
                yield (side * 0.175, y, 0.017), (0.006, 0.019, 0.010), "steel"
