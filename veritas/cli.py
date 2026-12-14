"""veritas health | veritas explain request.json

Both commands talk to the symex and simpactx services directly
(SYMEX_API_URL, SIMPACTX_API_URL); the veritas server is not needed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from veritas.http_clients import SimpactxClient, SymexClient
from veritas.pipeline import run_pipeline
from veritas.schemas import RunRequest


def main() -> None:
    parser = argparse.ArgumentParser(prog="veritas", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="check that both services are reachable")
    explain = sub.add_parser("explain", help="run the pipeline for one instance")
    explain.add_argument("request", type=Path, help="JSON file with a /run request")
    args = parser.parse_args()

    clients = {"symex": SymexClient(), "simpactx": SimpactxClient()}
    if args.command == "health":
        status = {name: client.health() for name, client in clients.items()}
        for name, ok in status.items():
            print(f"{name}: {'ok' if ok else 'unreachable'} ({clients[name].base_url})")
        sys.exit(0 if all(status.values()) else 1)

    body = RunRequest.model_validate_json(args.request.read_text(encoding="utf-8"))
    result = run_pipeline(body, clients["symex"], clients["simpactx"])
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()