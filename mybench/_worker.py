"""Isolate Kit's application-wide shutdown from the command-line exit status."""
import json
import sys
import traceback
from argparse import Namespace
from pathlib import Path

from .runtime import launch
from .bundled import activate


def main():
    work = Path(sys.argv[1])
    args = Namespace(**json.loads((work/"args.json").read_text()))
    sys.argv[:] = [sys.argv[0]]
    activate()
    app = launch(args.gpu)
    try:
        activate()
        from .runner import run
        status = run(args, work)
        (work / "status").write_text(str(status))
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
