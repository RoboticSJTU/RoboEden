"""Design tasks and render operator priorities from a scene reconstruction."""
from roboeden.stages.task_imagination.proposal.generate import main as generate


def main(argv=None):
    return generate(argv, operator_report=True)


if __name__ == "__main__":
    raise SystemExit(main())
