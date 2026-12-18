"""Command-line entry point for the EdgeVeil backend API (Module 7).

From ``ai-engine``::

    python -m api.api_server
    python -m api.api_server --host 127.0.0.1 --port 8080

The default host and port come from ``ApiConfig.from_env()``. The server binds
to 127.0.0.1 by default so it is not exposed to the local network unless asked.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional, Sequence

from api.app import create_app
from config import ApiConfig

LOGGER = logging.getLogger(__name__)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the EdgeVeil backend REST API. Metadata only; raw camera frames "
            "are never accepted, stored or sent."
        )
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Bind address (default from EDGEVEIL_API_HOST or 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port (default from EDGEVEIL_API_PORT or 5000).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        base = ApiConfig.from_env()
        overrides = {}
        if args.host is not None:
            overrides["host"] = args.host
        if args.port is not None:
            overrides["port"] = args.port
        config = ApiConfig(
            host=overrides.get("host", base.host),
            port=overrides.get("port", base.port),
            max_request_bytes=base.max_request_bytes,
        )
        app = create_app(config)
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 1

    print(f"EdgeVeil API listening on http://{config.host}:{config.port}")
    app.run(host=config.host, port=config.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
