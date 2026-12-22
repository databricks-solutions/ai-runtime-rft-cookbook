"""NCCL's network for miles' Ray actors, which see only the environment a launcher hands miles
(`execute_train(extra_env_vars=...)`)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

INFINIBAND = Path("/sys/class/infiniband")


def network_env(environ: Mapping[str, str] = os.environ, devices: Path = INFINIBAND) -> dict[str, str]:
    """`NCCL_NET` for the actors: the job's, else NCCL's own InfiniBand transport on a node with InfiniBand ports."""
    if environ.get("NCCL_NET"):
        return {"NCCL_NET": environ["NCCL_NET"]}
    try:
        layers = [port.read_text().strip() for port in devices.glob("*/ports/*/link_layer")]
    except OSError:
        return {}
    # The image's EFA plugin would win over NCCL's own transports, then find no EFA provider on an InfiniBand
    # node and fall back to TCP over the Ethernet NIC. EFA ports report another link layer, so EFA nodes keep it.
    return {"NCCL_NET": "IB"} if "InfiniBand" in layers else {}
