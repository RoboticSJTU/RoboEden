"""Complete the supported CMake Python install with upstream pure Python files."""
import shutil,sysconfig,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
dest=Path(sysconfig.get_paths()['purelib'])/'vamp'
shutil.copytree(root/'vendor/vamp-src/src/vamp',dest,dirs_exist_ok=True)
import vamp
assert hasattr(vamp, 'robots')
record={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('_core/*.so')}
(root/'installed-artifacts.json').write_text(json.dumps(record,indent=2))
print('VAMP CMake installation:',dest,vamp.robots)
