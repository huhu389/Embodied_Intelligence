"""Local single-user lab. Use one browser tab per data directory."""

import argparse
import errno
import socket
import threading
import webbrowser
from pathlib import Path

from werkzeug.serving import make_server

from shifang.web import create_app


def desktop_port(preferred):
    """Keep an existing lab session intact when the desktop launcher runs again."""
    with socket.socket() as test:
        try:
            test.bind(("127.0.0.1", preferred))
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
            return 0  # The OS will assign an unused loopback port.
    return preferred


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5178)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data"))
    parser.add_argument("--open", action="store_true")
    parser.add_argument(
        "--layout", type=Path, help="Start with object poses saved from /probe state"
    )
    args = parser.parse_args()
    application = create_app(args.data, args.layout)
    import logging

    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    port = desktop_port(args.port) if args.open else args.port
    with make_server("127.0.0.1", port, application) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if args.open:
            threading.Thread(
                target=webbrowser.open,
                args=(url + ("/probe" if args.layout else "/dual"),),
                daemon=True,
            ).start()
        server.serve_forever()
