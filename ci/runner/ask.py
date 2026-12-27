#!/usr/bin/env python3
"""Asks the dispatcher on the host for a runner label and prints `label=...` for GITHUB_OUTPUT.
Runs in the pick container, which holds no credential: `ask.py pick` or `ask.py colab`.
"""
import json
import os
import socket
import sys

SOCKET = "/run/aig-dispatch/socket"


def main():
    request = {"op": sys.argv[1], "run": int(os.environ["GITHUB_RUN_ID"]),
               "attempt": int(os.environ["GITHUB_RUN_ATTEMPT"])}
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(SOCKET)
        s.sendall(json.dumps(request).encode() + b"\n")
        for line in s.makefile("r", encoding="utf-8"):
            answer = json.loads(line)
            if "log" in answer:
                print(answer["log"], file=sys.stderr, flush=True)
            elif "label" in answer:
                print("label=" + answer["label"])
                return 0
            else:
                print("::error::" + answer["error"], file=sys.stderr)
                return 1
    print("::error::the dispatcher closed the connection", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as error:
        print(f"::error::cannot reach the dispatcher: {error.strerror}", file=sys.stderr)
        sys.exit(1)
