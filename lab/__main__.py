"""uv run python -m lab"""

import sys

from .cli import main

if __name__ == "__main__":  # the processes of lab/crew.py read this file too
    sys.exit(main())
