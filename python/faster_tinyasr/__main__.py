"""The `ftasr` command (also `python -m faster_tinyasr`)."""

import os
import signal
import sys

from ._faster_tinyasr import _cli


def main() -> None:
    # recognition runs outside the interpreter: let Ctrl-C end the process right away
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if os.name == "nt":
        os.system("")  # turns on ANSI escapes in the Windows console
    sys.exit(_cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
