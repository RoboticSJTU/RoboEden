"""Worker operations. All paths are validated by the MCP boundary."""
import hashlib,json,os,shutil
from pathlib import Path
from .jobs import save,folder

def strict_schema(schema):
    if isinstance(schema,dict):
        if 'properties' in schema:schema['required']=list(schema['properties']);schema['additionalProperties']=False
        for value in schema.values():strict_schema(value)
    elif isinstance(schema,list):
        for value in schema:strict_schema(value)
    return schema

def vlm_review(mesh,images,output,instructions,original=None,observed=None,asset=None,mesh_units="metres"):
    from .mesh import load
    from .render import previews
    from .core.vlm import decide
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if mesh_units not in ('metres','native'):raise ValueError('Unknown mesh units')
    if mesh_units=='native' and (observed or asset):raise ValueError('Native model is not registered to metric observations')
    geometry=load(mesh)
    evidence=dict(sha256=hashlib.sha256(Path(mesh).read_bytes()).hexdigest(),faces=len(geometry.faces))
    render=previews(mesh,output/'render',units=mesh_units);inputs=[*images,render['contact']]
    unit_note='Mesh-local metres.' if mesh_units=='metres' else 'Unregistered native units, NOT metres.'
    prompt=('Compare the reference images and exported model previews. '+unit_note+' '+instructions+
            ' Accept a recognizable model with usable key features and approximately consistent proportions. '
            'Allow harmless surface, texture and hidden-geometry differences. Report only relevant visible defects; '
            'do not require topology counts or exact geometric agreement. Suggest edits only when useful.')
    metrics={'geometry_valid':bool(evidence['faces'])}
    if original:
        previous=previews(original,output/'original_render',units=mesh_units);inputs.append(previous['contact'])
        metrics['original_sha256']=hashlib.sha256(Path(original).read_bytes()).hexdigest()
        prompt+=' The last contact sheet is the original model; focus on the changed features.'
    schema=strict_schema({'type':'object','properties':{'accepted':{'type':'boolean'},'issues':{'type':'array','items':{'type':'string'}},'reason':{'type':'string'},'improvements':{'type':'array','items':{'type':'string'}}}})
    decision=decide(prompt,inputs,schema,output/'vlm')
    receipt={'mesh_sha256':evidence['sha256'],'candidate_mesh':str(Path(mesh).resolve()),'decision':decision,'metrics':metrics,'render':render,'accepted':bool(decision.get('accepted'))}
    save(output/'review.json',receipt);return {**receipt,'review_path':str((output/'review.json').resolve())}


def execute_operation(operation,args,output):
    output=Path(output)
    if operation=='collision_generation':
        from .collision import generate_mesh_collisions,generate_urdf_collisions
        if bool(args.get('mesh'))==bool(args.get('urdf')):raise ValueError('Supply exactly one mesh or URDF')
        if args.get('urdf'):
            if args.get('mesh_units','metres')!='metres':raise ValueError('URDF geometry must be metric')
            return generate_urdf_collisions(args['urdf'],output)
        return generate_mesh_collisions(args['mesh'],output,args.get('mesh_units','metres'))
    if operation in ('object_segmentation','sam3d_generation'):
        from .sam3d import segment,generate
        return (segment if operation=='object_segmentation' else generate)(args,output)
    if operation=='repair':
        from .mesh import apply_plan
        from .render import previews
        result=apply_plan(args['mesh'],args['plan'],output);result['render']=previews(result['candidate_mesh'],output/'render');save(output/'repair.json',result);return result
    if operation=='mesh_review':return vlm_review(args['mesh'],args['reference_images'],output,args['instructions'],args.get('original'),args.get('observed'),args.get('asset'),args.get('mesh_units','metres'))
    raise ValueError('Unknown operation')
