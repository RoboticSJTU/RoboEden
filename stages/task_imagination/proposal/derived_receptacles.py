"""Validate inferred, non-independent task receptacles without changing assets.

Validation establishes reference/schema consistency, not physical feasibility or
truth of visual evidence. Simulator mechanisms and measured geometry remain
untouched. Inferred regions retain their distinct provenance in asset_regions.
"""
from copy import deepcopy
import re

from .entities import manipulation_aliases


KINDS = frozenset({'support_surface', 'container_interior', 'hanging_site'})
FIELDS = frozenset({'name', 'parent_id', 'natural_language_name', 'kind', 'evidence', 'source'})
SOURCE = 'image_and_config_inference'


def augment_entities_with_derived_receptacles(entities, response):
    """Return a copied inventory extended with validated inferred subregions.

    Parents must be original entity/link IDs, and each addition must be used in
    the common response objects. No new independent objects, nested additions,
    joints, dimensions, or mechanism claims are accepted as structured fields.
    Evidence text remains a model inference, never simulator certification.
    """
    if not isinstance(entities, list) or not isinstance(response, dict):
        raise ValueError('Expected an entity list and a response object')
    result = deepcopy(entities)
    additions = response.get('derived_receptacles', [])
    if not isinstance(additions, list):
        raise ValueError('derived_receptacles must be a list')
    if not additions:
        return result

    reserved = set()
    parents = {}
    def parent(identifier, index):
        if not isinstance(identifier, str) or not identifier:
            raise ValueError('Original entity/link identifier must be a nonempty string')
        if identifier in parents and parents[identifier] != index:
            raise ValueError('Ambiguous original parent ID: ' + identifier)
        parents[identifier] = index
        reserved.add(identifier)

    for index, entity in enumerate(entities):
        if not isinstance(entity, dict) or not isinstance(entity.get('name'), str):
            raise ValueError('Invalid original entity')
        parent(entity['name'], index)
        for link in entity.get('links', []):
            parent(link['name'], index)
        for joint in entity.get('joints', []):
            if joint.get('name'):
                reserved.add(joint['name'])
            if joint.get('body'):
                parent(joint['body'], index)
        for region in entity.get('asset_regions', []):
            for field in ('name', 'body'):
                if region.get(field):
                    reserved.add(region[field])

    aliases = manipulation_aliases(entities)
    objects = response.get('objects')
    if not isinstance(objects, list) or any(not isinstance(obj, dict) for obj in objects):
        raise ValueError('Derived receptacles require a shared objects list')
    referenced = {obj.get('simulator_id') for obj in objects if isinstance(obj.get('simulator_id'), str)}
    for addition in additions:
        if not isinstance(addition, dict) or set(addition) != FIELDS:
            raise ValueError('Derived receptacle requires exactly: ' + ', '.join(sorted(FIELDS)))
        if any(not isinstance(value, str) or not value.strip() for value in addition.values()):
            raise ValueError('Derived receptacle fields must be nonempty strings')
        name = addition['name']
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', name):
            raise ValueError('Invalid derived receptacle ID: ' + name)
        if name in reserved:
            raise ValueError('Duplicate or reserved derived receptacle ID: ' + name)
        owner = addition['parent_id']
        if owner not in parents or aliases.get(owner, owner) != owner:
            raise ValueError('Derived parent must be an original entity or link: ' + owner)
        if addition['kind'] not in KINDS or addition['source'] != SOURCE:
            raise ValueError('Invalid derived receptacle kind or inference source')
        if name not in referenced:
            raise ValueError('Derived receptacle is not referenced by response objects: ' + name)
        region = deepcopy(addition)
        region.update(body=owner, independent_object=False, simulator_certified=False,
            provenance={'source': SOURCE, 'parent_id': owner,
                'evidence': addition['evidence'],
                'validation_scope': 'schema and references only; geometry, mechanisms, capacity and reachability are not certified'})
        result[parents[owner]].setdefault('asset_regions', []).append(region)
        reserved.add(name)
    return result
