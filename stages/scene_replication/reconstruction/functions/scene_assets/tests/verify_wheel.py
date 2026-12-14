"""Import the main-environment modules of a wheel; SAM3D uses its own environment."""
import argparse,json,os,subprocess,sys,tempfile
from pathlib import Path

def main(wheel):
    with tempfile.TemporaryDirectory(prefix='scene-assets-wheel-') as target:
        subprocess.run([sys.executable,'-I','-m','pip','install','--no-deps','--no-index','--target',target,str(Path(wheel).resolve())],check=True)
        code='''import sys,importlib,pkgutil,json
sys.path.insert(0,sys.argv[1])
import scene_assets_mcp
assert scene_assets_mcp.__file__.startswith(sys.argv[1])
modules=[m.name for m in pkgutil.walk_packages(scene_assets_mcp.__path__,scene_assets_mcp.__name__+'.') if '.sam3d_backend.' not in m.name]
for name in modules:
 module=importlib.import_module(name)
 assert module.__file__.startswith(sys.argv[1]),module.__file__
print(json.dumps({'wheel_imported_modules':len(modules),'modules':modules}))
'''
        env=dict(os.environ);env.pop('PYTHONPATH',None);env.pop('SCENE_ASSETS_PROJECT',None)
        subprocess.run([sys.executable,'-I','-c',code,target],check=True,env=env,cwd=target)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('wheel');main(p.parse_args().wheel)
