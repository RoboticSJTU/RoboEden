"""Labels for capture and downstream reconstruction."""


def segment_purposes(segment):
    """Describe reusable evidence independently of the acquisition route."""
    defaults = {
        'overview': ['global_localization'],
        'static_overview': ['global_localization'],
        'object': ['object_observation'],
        'static_closeup': ['object_observation'],
        'articulation': ['articulation_motion'],
    }
    values = segment.get('purposes', defaults.get(segment.get('kind'), []))
    if (not isinstance(values, list) or not values or
            not all(isinstance(value, str) and value.strip() for value in values)):
        raise ValueError('Segment purposes must be a nonempty list of labels')
    return list(dict.fromkeys(values))
