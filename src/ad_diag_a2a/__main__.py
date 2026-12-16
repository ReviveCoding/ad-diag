"""Local A2A service and read-only differential verification."""

import argparse
import asyncio
import json
from pathlib import Path

from ad_diag_a2a.transport import cluster
from ad_diag_a2a.verification import verify


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "full", "historical", "serve"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--port", type=int, default=8787, help="Loopback orchestrator port for serve"
    )
    args = parser.parse_args()
    if args.command == "serve":
        async with cluster(port=args.port) as (urls, _):
            print(json.dumps(urls, indent=2), flush=True)
            await asyncio.Event().wait()
    else:
        print(json.dumps(await verify(args.command, args.artifacts), indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
