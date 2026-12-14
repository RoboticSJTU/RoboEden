import importlib.util
import os
import shutil
from .core import ROOT, SCENES, select_pack, settings


def check():
    cfg = settings()
    failed = []

    def row(label, v):
        print(("OK      " if v else "MISSING ") + label)
        if not v:
            failed.append(label)

    for name in ("codex", "bwrap", "ffmpeg"):
        row(name, shutil.which(name))
    for mod in ("sapien", "torch", "warp", "mcp", "roboeden_robot", "roboeden_runtime"):
        row(mod, importlib.util.find_spec(mod))
    for scene in SCENES:
        for m in ("learned", "online"):
            row(scene + " " + m, select_pack(scene, m))
    row("SAM3 weights", (ROOT / "runtime/resources/models/sam3/sam3.pt").is_file())
    row("GraspGenX source", (ROOT / "runtime/third_party/GraspGenX/graspgenx").is_dir())
    row(
        "GraspGenX weights",
        len(list((ROOT / "runtime/resources/models/graspgenx/release").glob("*/*.pth"))) == 2,
    )
    if cfg["backend"] == "api":
        row("API credential reference", os.getenv(cfg["key_env"]))
    print(
        "Discovery only. Run a bounded plan for GPU, camera, provider and action feedback."
    )
    if failed:
        raise SystemExit(1)
