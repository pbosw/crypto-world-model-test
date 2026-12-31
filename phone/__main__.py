"""python -m phone: serves the app to this computer. Tailscale passes it on to your own devices."""

from __future__ import annotations

import argparse
import os

from .jobs import ROOT
from .server import create_server


def main() -> None:
    ask = argparse.ArgumentParser(prog="python -m phone", description=__doc__)
    ask.add_argument("--port", type=int, default=8770)
    a = ask.parse_args()
    host, owner = os.environ.get("PHONE_HOST", ""), os.environ.get("PHONE_OWNER", "")
    if bool(host) != bool(owner):
        raise SystemExit("set both PHONE_HOST and PHONE_OWNER, or neither")
    server = create_server(a.port, ROOT / "var", host, owner)
    print(f"http://127.0.0.1:{a.port} and {f'https://{host}' if host else 'no other device'}")
    server.serve_forever()


if __name__ == "__main__":
    main()
