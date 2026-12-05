"""Linux worker sandbox. Host code supplies an explicit resource allowlist."""

from pathlib import Path
import shutil


def isolated_command(argv, *, reads, writes, cwd, environment=None, network=False):
    """Build bubblewrap argv using system paths and the supplied resource mounts."""
    executable = shutil.which("bwrap")
    if executable is None:
        raise RuntimeError("bubblewrap is required")
    command = [
        executable,
        "--tmpfs",
        "/",
        "--unshare-pid",
        "--proc",
        "/proc",
        "--unshare-ipc",
        "--die-with-parent",
        "--new-session",
        "--dev-bind",
        "/dev",
        "/dev",
    ]
    if not network:
        command.append("--unshare-net")
    else:
        # Network permission needs DNS and CA certificates, not the host home.
        reads = [*reads, *[Path(p) for p in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/ssl/certs") if Path(p).exists()]]
    system = [
        Path(p)
        for p in (
            "/usr",
            "/lib",
            "/lib64",
            "/bin",
            "/sbin",
            "/etc/ld.so.cache",
            "/etc/alternatives",
            "/etc/fonts",
            "/etc/vulkan",
            "/etc/OpenCL",
            "/sys",
        )
        if Path(p).exists()
    ]
    for value in [*system, *map(Path, reads)]:
        if not value.exists():
            raise FileNotFoundError(value)
        # Mount symlink targets at both resolved and requested paths.
        command.extend(["--ro-bind", str(value.resolve()), str(value.absolute())])
        if value.resolve() != value.absolute():
            command.extend(["--ro-bind", str(value.resolve()), str(value.resolve())])
    for value in map(Path, writes):
        value = value.resolve()
        if not value.is_dir():
            raise ValueError("Writable mount must be an existing directory")
        command.extend(["--bind", str(value), str(value)])
    command.extend(["--dir", "/tmp", "--dir", "/tmp/home", "--clearenv"])
    for key, value in {
        "HOME": "/tmp/home",
        "PATH": "/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        **(environment or {}),
    }.items():
        command.extend(["--setenv", key, str(value)])
    return [*command, "--chdir", str(Path(cwd).resolve()), "--", *map(str, argv)]
