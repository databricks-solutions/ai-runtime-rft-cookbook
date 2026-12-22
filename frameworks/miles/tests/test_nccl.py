"""rft_miles.nccl: the NCCL network miles' actors get on a node."""

from rft_miles.nccl import network_env


def _ports(root, layers):
    for index, layer in enumerate(layers):
        port = root / f"dev{index}" / "ports" / "1"
        port.mkdir(parents=True)
        (port / "link_layer").write_text(layer + "\n")
    return root


def test_an_infiniband_node_uses_nccls_own_transport(tmp_path):
    # an H100 node: eight mlx5 HCAs on InfiniBand beside an Ethernet one
    assert network_env({}, _ports(tmp_path, ["InfiniBand"] * 8 + ["Ethernet"])) == {"NCCL_NET": "IB"}


def test_an_efa_node_or_one_without_rdma_keeps_nccls_default(tmp_path):
    assert network_env({}, _ports(tmp_path / "efa", ["Unspecified"] * 4)) == {}
    assert network_env({}, tmp_path / "none") == {}


def test_the_jobs_choice_wins(tmp_path):
    assert network_env({"NCCL_NET": "Socket"}, _ports(tmp_path, ["InfiniBand"])) == {"NCCL_NET": "Socket"}
