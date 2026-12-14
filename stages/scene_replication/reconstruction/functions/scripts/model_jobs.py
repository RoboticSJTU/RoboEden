"""CLI access to the same durable SAM3/SAM3D jobs when MCP tools are stale."""
import argparse, json
from pathlib import Path
from scene_assets_mcp import sam3d, jobs


def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['segment','generate','attempts','reserve-backup','poll']);p.add_argument('--request',required=True);a=p.parse_args()
    data=json.loads(Path(a.request).read_text())
    call={'segment':sam3d.start_segmentation,'generate':sam3d.start_generation,
          'attempts':sam3d.attempts,'reserve-backup':sam3d.reserve_backup_revision,'poll':jobs.get}[a.operation]
    print(json.dumps(call(**data),ensure_ascii=False))

if __name__=='__main__':main()
