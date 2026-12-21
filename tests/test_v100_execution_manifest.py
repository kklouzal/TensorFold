"""The tracked SC117 V100 preparation packet and its catalogue rule, CPU only."""

import json
from pathlib import Path

import pytest

from tools.v100_execution_manifest import catalogue

PACKETS = Path(__file__).resolve().parents[1] / "deploy/v100/execution-profiles"


@pytest.mark.parametrize("lanes,count", [(24, 171), (32, 227)])
def test_tracked_packet_is_the_rule_catalogue_and_loads_as_preparation(lanes, count):
    from tensorfold.families.qwen4_exp.cuda.exact_graph_policy import DEMAND_POLICY, parse_policy
    from tensorfold.families.qwen4_exp.cuda.owner_preparation import parse_preparation

    packet = json.loads((PACKETS / f"sc117-tp8etp4-mtp4-p{lanes}.preparation.json").read_text(encoding="utf-8"))
    assert parse_preparation(packet) is not None
    policy = packet["exact_graph_policy"]
    assert policy["policy"] == DEMAND_POLICY
    assert policy["keys"] == catalogue(lanes, 4) == parse_policy(policy)["keys"]   # sorted as the loader sorts
    assert len(policy["keys"]) == count


def test_tracked_qwen4_packet_is_the_depth3_rule_catalogue_with_eight_head_rn_blocks_and_native_family():
    from tensorfold.families.qwen4_exp.cuda.exact_graph_policy import DEMAND_POLICY, parse_policy
    from tensorfold.families.qwen4_exp.cuda.owner_preparation import parse_preparation

    packet = json.loads((PACKETS / "qwen4-35b-tp8etp4-mtp3-p24.preparation.json").read_text(encoding="utf-8"))
    assert parse_preparation(packet) is not None
    # Qwen4-35B-A3B: 4 peers x 2 local heads per KV-head group; the runtime-parameterized native family and
    # prepared M32 linears; the HC writeback capture is the native family's own writeback, so it is not separate.
    assert packet["rn_heads_per_block"] == 8
    assert packet["native_family"] == "owned-native-family-v1"
    assert packet["prepared_linears"] == "owned-prepared-m32-v1"
    assert "native_hc_writeback_capture" not in packet
    policy = packet["exact_graph_policy"]
    assert policy["policy"] == DEMAND_POLICY
    assert policy["keys"] == catalogue(24, 3) == parse_policy(policy)["keys"]


def test_catalogue_rule_keys_fit_depth_plus_one_rows_per_participant():
    keys = catalogue(2, 4)
    assert keys == sorted(keys) and len({tuple(key) for key in keys}) == len(keys)
    assert {tuple(key) for key in keys} == (
        {(role, rows, 1) for rows in range(1, 6) for role in ("verify", "mtp")}
        | {("mtp", 2, 2), ("mtp", 6, 2), ("mtp", 10, 2), ("verify", 6, 2), ("verify", 7, 2), ("verify", 8, 2),
           ("verify", 10, 2)})
    assert all(rows <= 5 * count for _role, rows, count in catalogue(32, 4))
    with pytest.raises(ValueError):
        catalogue(0, 4)


def test_draft_schedule_adds_full_width_keys_for_each_shallower_count():
    base = {tuple(key) for key in catalogue(6, 3)}
    scheduled = {tuple(key) for key in catalogue(6, 3, (3, 3, 1))}
    assert scheduled - base == {(role, 2 * p, p) for p in (3, 4, 5, 6) for role in ("verify", "mtp")}
    assert {tuple(key) for key in catalogue(6, 3, (3,))} == base
    with pytest.raises(ValueError, match="schedule"):
        catalogue(6, 3, (4,))


def test_tracked_qwen4_p32_packet_is_the_scheduled_rule_catalogue():
    from tensorfold.families.qwen4_exp.cuda.exact_graph_policy import parse_policy
    from tensorfold.families.qwen4_exp.cuda.owner_preparation import parse_preparation

    # --parallel 32 --mtp-drafts 3 --mtp-drafts-by-requests 3,3,2,3,1: the p24 packet's preparations with the
    # depth-3 catalogue at 32 lanes plus the depth-1 full-width keys of 5..32 requests.
    packet = json.loads((PACKETS / "qwen4-35b-tp8etp4-mtp3-p32-s33231.preparation.json").read_text(encoding="utf-8"))
    p24 = json.loads((PACKETS / "qwen4-35b-tp8etp4-mtp3-p24.preparation.json").read_text(encoding="utf-8"))
    assert parse_preparation(packet) is not None
    assert {k: v for k, v in packet.items() if k != "exact_graph_policy"} == {
        k: v for k, v in p24.items() if k != "exact_graph_policy"}
    policy = packet["exact_graph_policy"]
    assert policy["keys"] == catalogue(32, 3, (3, 3, 2, 3, 1)) == parse_policy(policy)["keys"]
    assert len(policy["keys"]) == 250
