"""Design tasks and render operator priorities from a Stage 2 reconstruction."""
from support.task_design.design.generate import main as generate


def main(argv=None):
    return generate(argv, operator_report=True)


if __name__ == "__main__":
    raise SystemExit(main())
