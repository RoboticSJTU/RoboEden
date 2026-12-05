"""Request a cooperative stop; never signal an unrelated simulator."""
import argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    run=parser.parse_args().run.resolve(strict=True)
    if not (run/'host/host.json').exists():
        raise SystemExit('Not a prepared Stage 4 run')
    (run/'STOP').write_text('External stop requested\n')
    print('Stop requested; active trajectories stop at the next command boundary. Wait for host report.')


if __name__=='__main__':
    main()
