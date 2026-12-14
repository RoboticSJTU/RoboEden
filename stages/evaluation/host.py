"""Compatibility entry for existing deployment launchers."""
from stages.deployment.host import main, occupied, prepare, report

__all__ = ["main", "occupied", "prepare", "report"]

if __name__ == "__main__":
    main()
