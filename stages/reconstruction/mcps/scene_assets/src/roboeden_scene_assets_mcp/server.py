"""Video-to-rigid-assets stdio server. stdout is reserved for MCP."""
import hashlib,importlib.util,json,os,re,shutil,sys,uuid
from pathlib import Path
from typing import Any,Literal
from mcp.server.fastmcp import FastMCP
from scene_assets_mcp import jobs

mcp = FastMCP('scene-assets', instructions=(
    'Use rgbd-scene-assets with the authorized recording and frozen run budgets. '
    'Start from the supplied model image when available. Register each reviewed model as soon as '
    'its same-state RGB-D is usable; do not wait for other objects. Poll durable jobs by ID. '
    'Use measured cameras, not source CAD, true poses or masks. Verify the assembled exports '
    'and physical behavior before packaging. A successful job is not quality approval.'
))
READ={'readOnlyHint':True,'openWorldHint':False}
WRITE={'readOnlyHint':False,'destructiveHint':False,'openWorldHint':False}
EXTERNAL={'readOnlyHint':False,'destructiveHint':False,'openWorldHint':True}

@mcp.tool(annotations=WRITE)
def prepare_agent_bundle(run_directory:str,output_directory:str,agent_config:str,bundle_config:str|None=None)->dict[str,Any]:
    """Prepare a selected recorded-RGBD delivery for skill-development campaigns in robot-base coordinates. Absolute paths: reconstruction run with delivery_manifest, a NEW output directory, and unified robot runtime TOML. Verifies recorded camera/root calibration, copies only scene asset dependencies/previews/local parameters. Sets movable scene joint damping from bundle_config (default 0.2); preserves other physics, including friction and stiffness. Consumers use packaged physics directly. Omits modeling history and quality-review narratives. No inference, simulation, campaign launch or source mutation. Output poses are management-only; current control localization still requires agent-provided current-image boxes and public RGB-D."""
    from scene_assets_mcp.agent_bundle import prepare_agent_bundle as prepare
    return prepare(run_directory,output_directory,agent_config,bundle_config)

@mcp.tool(annotations=READ)
def capabilities()->dict[str,Any]:
    """Read-only package and SAM 3D deployment-path availability, plus supported contracts."""
    names=['mcp','numpy','trimesh','manifold3d','cv2','plotly','jsonschema','roboeden_segmentation','roboeden_sapien','cuacd']
    availability={n:importlib.util.find_spec(n) is not None for n in names}
    from scene_assets_mcp.sam3d import availability as sam3d_availability
    return {'version':'0.1.0','availability':availability,'python':sys.executable,'home':str(jobs.home()),'codex_cli':shutil.which('codex') is not None,
        'sam3d':sam3d_availability(),
        'rgbd':{'create_run':'create_rgbd_run','skill':'rgbd-scene-assets','retry_limits':'frozen runtime_config.json','global_pointcloud':False,'sensor_depth':'aligned optical Z metres'},
        'models':{'geometry':'recorded_rgbd: recorded FK camera poses + aligned sensor depth','vlm':'gpt-6-astra/high','mesh':'SAM 3D Objects + 10x attribute-aware reduction + UV'},
        'geometry_contract':'recorded_rgbd: RGB + rectified K + per-frame measured-joint FK camera poses + synchronized optical-Z depth; first camera world. Read recording segment ranges and first-frame RGB inventory. Source CAD, source object poses and true masks remain forbidden.',
        'mesh_edits':{'required_tool':'Blender MCP execute_blender_code','standalone_script_fallback':False},
        'collision_generation':{'backend':'cuacd','version':'0.1.0','profile':'default','tool':'start_collision_generation','threshold':.05,'preprocess':'auto','preprocess_resolution':64,'requires_nvidia_gpu':True,'modifies_existing_assets':False},
        'pose_edits':'positive local XYZ scale, world XYZ Euler rotation degrees and translation metres about explicit local pivot',
        'concurrency':'one local heavy worker at a time; persistent queue/running/result and bounded timeout; cancellation kills only its process group',
        'limits':'Package availability is not GPU/weight/API health. Rigid objects only; collision opening clearance and dynamic physics are not inferred from visual topology.'}


@mcp.tool(annotations=WRITE)
def start_collision_generation(mesh_path:str|None=None,urdf_path:str|None=None,mesh_units:Literal['metres','native']='metres',timeout_seconds:int=900)->dict[str,Any]:
    """Generate NEW collision resources with CuACD 0.1.0 default: normalized threshold .05, auto preprocessing at 64, no forced piece cap. Supply exactly one selected visual mesh or metric URDF. URDF generation uses complete link-local visuals and returns a link mapping; it does not rewrite the source URDF. Serial worker, generic 2-to-8 GiB allocator retry. Poll get_job. Output coordinates match input; native units remain native. Returns all pieces and a rigid-loader file-count compatibility flag, never truncates. Success requires existing visual review, not automatic quality approval. Existing scenes/robot assets stay untouched."""
    if bool(mesh_path)==bool(urdf_path):raise ValueError('Supply exactly one mesh_path or urdf_path')
    if urdf_path and mesh_units!='metres':raise ValueError('URDF geometry must be metric')
    return jobs.start('collision_generation',dict(mesh=jobs.file(mesh_path) if mesh_path else None,
        urdf=jobs.file(urdf_path) if urdf_path else None,mesh_units=mesh_units),timeout_seconds)


@mcp.tool(annotations=WRITE)
def create_rgbd_run(input_directory:str,runtime_config:str,inventory_json:str)->dict[str,Any]:
    """Initialize a recorded-camera + aligned RGB-D modeling run from resolved config and visually reviewed inventory. No VGGT/SfM/checkpoint required. Freezes config and per-object retry limits; does not run inference. Use rgbd-scene-assets skill scripts for localization, fitting and validation."""
    from scene_assets_mcp.rgbd_runs import create_run as create
    return create(input_directory,runtime_config,inventory_json)


@mcp.tool(annotations=WRITE)
def start_object_segmentation(run_id:str,object_id:str,image_path:str,prompt:str,source_frame:str,timeout_seconds:int=900)->dict[str,Any]:
    """Run SAM3 on one RGB view and return all instance masks/overlays/scores. source_frame records original video timestamp/frame and crop. Agent selects the mask visually; no highest-score auto-pick."""
    from scene_assets_mcp.sam3d import start_segmentation
    return start_segmentation(run_id,object_id,image_path,prompt,source_frame,timeout_seconds)

@mcp.tool(annotations=WRITE)
def start_sam3d_generation(run_id:str,object_id:str,segmentation_job_id:str,mask_index:int,selection_reason:str,feedback:str='',seed:int=42,timeout_seconds:int=1800)->dict[str,Any]:
    """Generate one native colored mesh and Gaussian, then fixed 10x attribute-aware reduction and 2048px UV GLB in an isolated backend. Takes a visually selected mask from succeeded SAM3 job. Frozen generation budget counts failed/cancelled submissions; retries require main-agent feedback. Native coordinates are NOT metres. Poll get_job; success is not quality acceptance."""
    from scene_assets_mcp.sam3d import start_generation
    return start_generation(run_id,object_id,segmentation_job_id,mask_index,selection_reason,feedback,seed,timeout_seconds)

@mcp.tool(annotations=READ)
def get_model_attempts(run_id:str,object_id:str)->dict[str,Any]:
    """Read persistent generation attempts and backup feedback revisions for this run/object. Changing agents or output directories does not reset the budget."""
    from scene_assets_mcp.sam3d import attempts
    return attempts(run_id,object_id)

@mcp.tool(annotations=WRITE)
def reserve_backup_revision(run_id:str,object_id:str,baseline_mesh:str,feedback:str)->dict[str,Any]:
    """Reserve a backup feedback modification within the frozen run-config limit (legacy default 3) BEFORE messaging the modeling subagent. Initial backup has revision 0. Failure consumes the reserved revision; does not execute agent code."""
    from scene_assets_mcp.sam3d import reserve_backup_revision as reserve
    return reserve(run_id,object_id,baseline_mesh,feedback)

@mcp.tool(annotations=WRITE)
def import_generated_model(run_id:str,object_id:str,glb_path:str,review_json:str)->dict[str,Any]:
    """Select a raw generated GLB after visual review into a new immutable snapshot. Review JSON binds object_id, mesh_sha256, reviewed=true, quality_accepted, reason, reference_images/render_images; failed quality needs selected_for_delivery=true. Recheck hashes before metric registration. Metric backups are selected through the RGB-D delivery workflow."""
    from scene_assets_mcp.sam3d import select_model
    return select_model(run_id,object_id,glb_path,review_json)

@mcp.tool(annotations=READ)
def inspect_mesh(mesh_path:str)->dict[str,Any]:
    """Inspect actual triangles, metric local bounds, seam-welded topology/genus and SHA256. Does not fill holes or certify semantics."""
    from scene_assets_mcp.mesh import inspect
    return inspect(jobs.file(mesh_path))

@mcp.tool(annotations=READ)
def check_clearance(mesh_paths:list[str],origins:list[list[float]],directions:list[list[float]],max_distance_m:float)->dict[str,Any]:
    """Check finite sampled ray segments against a visual mesh or all convex collision pieces together. Rays and files must share metric local coordinates. Reports blocked rays and nearest hits; zero-radius rays do not certify full finger/robot clearance."""
    from scene_assets_mcp.collision import RUNTIME_FILE_LIMIT
    if not 1<=len(mesh_paths)<=RUNTIME_FILE_LIMIT:raise ValueError(f'Need 1..{RUNTIME_FILE_LIMIT} meshes')
    from scene_assets_mcp.mesh import clearance
    return clearance([jobs.file(p) for p in mesh_paths],origins,directions,max_distance_m)

@mcp.tool(annotations=EXTERNAL)
def start_mesh_review(mesh_path:str,reference_images:list[str],instructions:str='',original_mesh:str|None=None,observed_npz:str|None=None,asset_json:str|None=None,timeout_seconds:int=900,mesh_units:Literal['metres','native']='metres')->dict[str,Any]:
    """Review exported SAPIEN previews against reference images and return accepted/issues with concise reasons. Approximate shape and useful features are sufficient. original_mesh adds a before/after comparison. Use mesh_units=native for unregistered models. This operation does not perform topology or physical tests or edit geometry. Reuse an adequate existing preview review instead of calling again."""
    if mesh_units=='native' and (observed_npz or asset_json):raise ValueError('Native mesh review cannot use metric asset pose or observed points')
    if not 1<=len(reference_images)<=8:raise ValueError('Need 1..8 actual reference images')
    if observed_npz and not asset_json:raise ValueError('World observed points require asset_json transform')
    return jobs.start('mesh_review',dict(mesh=jobs.file(mesh_path),reference_images=[jobs.file(p) for p in reference_images],instructions=instructions,original=jobs.file(original_mesh) if original_mesh else None,observed=jobs.file(observed_npz) if observed_npz else None,asset=jobs.file(asset_json) if asset_json else None,mesh_units=mesh_units),timeout_seconds)

@mcp.tool(annotations=READ)
def get_job(job_id:str)->dict[str,Any]:
    """Read durable queued/running/succeeded/failed/cancelled/interrupted status, absolute result paths and log path. Execution success is separate from quality acceptance."""
    return jobs.get(job_id)

@mcp.tool(annotations={'readOnlyHint':False,'destructiveHint':True,'openWorldHint':False})
def cancel_job(job_id:str)->dict[str,Any]:
    """Cancel only this local process group; retain partial evidence, never accept it."""
    return jobs.cancel(job_id)

def main():mcp.run(transport='stdio')
if __name__=='__main__':main()
