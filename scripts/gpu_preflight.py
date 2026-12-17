#!/usr/bin/env python3
"""Check at job start that every allocated GPU can run a small computation.

A broken GPU (uncorrectable ECC error, driver mismatch, ...) otherwise surfaces minutes later
deep inside a vLLM traceback. Exits 1 with the node name and the command to avoid the node.
"""
from __future__ import annotations

import os
import socket
import sys


def main() -> int:
    import torch

    node = os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]
    problem = None
    n = torch.cuda.device_count()
    if n == 0:
        problem = "no usable GPU (driver too old for this PyTorch build, or no GPU allocated)"
    for i in range(n):
        try:
            x = torch.ones(1024, 1024, device=f"cuda:{i}")
            if float((x @ x).sum()) != 1024.0 ** 3:
                problem = f"GPU {i} returned a wrong result"
            free, total = torch.cuda.mem_get_info(i)
            print(f"gpu {i}: {torch.cuda.get_device_name(i)}, {free / 1e9:.0f} of {total / 1e9:.0f} GB free, "
                  f"CUDA {torch.version.cuda}", flush=True)
        except Exception as exc:  # noqa: BLE001 - any failure means the node is unusable for us
            problem = f"GPU {i}: {str(exc).splitlines()[0]}"
    if problem:
        print(f"GPU PREFLIGHT FAILED on node {node}: {problem}\n"
              f"Submit again with --sbatch-arg=--exclude={node} and report the node to YCRC.", flush=True)
        return 1
    print(f"gpu preflight ok on {node}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
