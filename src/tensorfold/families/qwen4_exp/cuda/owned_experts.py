"""Private, exclusive TP8/ETP4 native qualification preparation.

Default serving retains reference execution. These arenas are execution scratch,
not sequence state; target/prompt/method owners coexist and execute serially.
"""
from dataclasses import dataclass, field
import os

from ..expert_partition import ExpertPartition

POLICY = "owned-etp4-native-slots-v1"
_GROUPED_DOWN = os.environ.get("TENSORFOLD_PRIVATE_SM70_GROUPED_DOWN", "inherit")
if _GROUPED_DOWN not in ("inherit", "grouped-v1"):
    raise ValueError("TENSORFOLD_PRIVATE_SM70_GROUPED_DOWN requires inherit or grouped-v1")


def wire_identity(plan):
    """Adapt the hashable plan key to JSON without changing its internal identity.

    A OneCat plan ends in one flat selector tuple; other plan fields are scalar.
    Unknown values remain untouched for the strict runtime validator to reject.
    """
    result = list(plan.identity)
    if result and type(result[-1]) is tuple:
        result[-1] = list(result[-1])
    return result


@dataclass(frozen=True)
class Plan:
    partition: ExpertPartition
    hidden: int
    slots: int
    rows: int
    prefill_rows: int
    mtp: bool
    _gate_up: object = None
    _reference_gate_up: object = field(default=None, init=False, compare=False, repr=False)
    _onecat: bool = field(default=False, init=False, compare=False, repr=False)
    _onecat_policy: str | None = field(default=None, init=False, compare=False, repr=False)

    def __post_init__(self):
        p = self.partition
        if (type(p) is not ExpertPartition or p.world != 8 or p.etp != 4
                or type(self.mtp) is not bool):
            raise ValueError("owned native preparation requires exact TP8/ETP4 placement and method binding")
        if any(type(v) is not int or v <= 0 for v in (self.hidden, self.slots, self.rows, self.prefill_rows)):
            raise ValueError("owned native preparation requires positive exact geometry")
        if max(self.rows, self.prefill_rows) * self.slots > 65535:
            raise ValueError("owned native preparation exceeds its 65535-pair envelope")
        if _GROUPED_DOWN == "grouped-v1" and (self.hidden != 2560 or p.experts != 512):
            raise ValueError("grouped owned down160 requires the admitted SC117 hidden/global expert geometry")
        if self._gate_up is not None:
            from tensorfold.cuda.sm70.gguf_ops import _GroupedGateUp
            from .onecat_experts import OneCatGU

            if type(self._gate_up) not in (_GroupedGateUp, OneCatGU) or _GROUPED_DOWN != "grouped-v1":
                raise ValueError("private gate/up requires its typed selector and prepared grouped down")
            onecat = type(self._gate_up) is OneCatGU
            if onecat and (self.hidden != 2560 or self.slots != 11):
                raise ValueError("1Cat trial requires the SC117 expert geometry")
            object.__setattr__(self, "_onecat", onecat)
            if onecat:
                from .onecat_frame_experts import POLICY as frame_policy

                object.__setattr__(self, "_onecat_policy", frame_policy)
            object.__setattr__(self, "_reference_gate_up", _GroupedGateUp(4) if onecat else self._gate_up)
        self.resources(self.rows)

    @property
    def identity(self):
        p = self.partition
        original = (POLICY, p.world, p.etp, p.experts, p.full_width, self.hidden,
                    self.slots, self.rows, self.prefill_rows, self.mtp)
        identity = original if _GROUPED_DOWN == "inherit" else original + (_GROUPED_DOWN,)
        if self._onecat:
            return identity + (self._onecat_policy, self._gate_up.identity)
        return identity if self._gate_up is None else identity + ("grouped-gate-up", self._gate_up.rows)

    def resources(self, rows):
        if type(rows) is not int or not 0 < rows <= self.rows:
            raise ValueError("owned decode arena exceeds its prepared rows")
        local = 8 * self.slots * ((1 + int(self.mtp)) * rows + self.prefill_rows)
        reserve = (1 + int(self.mtp)) * self.partition.routing_workspace(
            max(rows, self.prefill_rows), self.slots)
        grouped = 0
        if _GROUPED_DOWN == "grouped-v1":
            from tensorfold.cuda.sm70.gguf_ops import grouped_workspace_words

            grouped = 4 * ((1 + int(self.mtp)) * grouped_workspace_words(rows * self.slots, self.partition.count)
                           + grouped_workspace_words(self.prefill_rows * self.slots, self.partition.count))
        if local + grouped > reserve:
            raise MemoryError("owned arenas exceed the paid reference routing reservation")
        down_scratch = 0
        target_scratch = prefill_scratch = 0
        if self._onecat and self._gate_up.down_method == "onecat-q8-slots":
            from tensorfold.cuda.sm70.onecat_moe_down import scratch_layout

            # Target and optional prefill each own one reusable panel. MTP
            # retains its independent FP32 provider and has no Q8 scratch.
            target_scratch = scratch_layout(min(rows, 32))["additional_device_bytes"]
            if self._gate_up.prefill_method == "candidate":
                prefill_scratch = scratch_layout(min(self.prefill_rows, 32))["additional_device_bytes"]
            down_scratch = target_scratch + prefill_scratch
        experiment = {} if self._gate_up is None else {"grouped_gate_up_rows": self._gate_up.rows}
        if self._onecat:
            experiment = {"onecat_gu_selector": list(self._gate_up.identity),
                          "reference_grouped_gate_up_rows": 4,
                          "decode_panel_rows": 32,
                          "prefill_expert_implementation": self._gate_up.prefill_method,
                          "mtp_expert_implementation": "tensorfold-fp32" if self.mtp else None,
                          "additional_device_bytes_scope": "role arenas only; shared GU frame paid once as additive resident credit"}
        return {**experiment, "policy": POLICY, "exclusive_provider": True, "local_arena_bytes": local,
                "grouped_down": _GROUPED_DOWN, "grouping_arena_bytes": grouped,
                "contained_routing_reserve_bytes": reserve, "additional_device_bytes": down_scratch,
                "onecat_down_scratch_bytes": down_scratch,
                "target_down_scratch_bytes": target_scratch, "prefill_down_scratch_bytes": prefill_scratch,
                "activation_storage": "existing-moe-act", "output_storage": "existing-moe-y",
                "qualification": "private-unqualified"}

    def bind(self, w):
        from .gguf_weights import GGUFExperts

        c = w.cfg
        if (w.meta.get("expert_partition") != self.partition.identity()
                or c.hidden != self.hidden or c.top_k + 1 != self.slots or c.moe_width != self.partition.width
                or c.shared_width <= 0 or (w.mtp is not None) != self.mtp):
            raise ValueError("owned preparation differs from actual target/method geometry")
        target_banks = [layer.moe.experts for layer in w.layers]
        banks = list(target_banks)
        if w.mtp is not None:
            banks.append(w.mtp.layer.moe.experts)
        for bank in banks:
            if (type(bank) is not GGUFExperts or bank.partition != self.partition
                    or bank.implementation != "reference" or bank.dims != self.hidden
                    or any(part.n != c.shared_width for part in bank.shared[:2])
                    or bank.shared[2].k != c.shared_width):
                raise ValueError("owned preparation requires matching resident target/MTP banks")
        if self._onecat:
            from .onecat_frame_experts import OneCatFrameOwner

            owner = w.meta.get("onecat_experts")
            if (type(owner) is not OneCatFrameOwner or owner.spec is not self._gate_up or not owner.complete
                    or any(getattr(bank, "_onecat_provider", None) is None for bank in target_banks)
                    or self.mtp and getattr(w.mtp.layer.moe.experts, "_onecat_provider", None) is not None):
                raise ValueError("1Cat owned provider lacks its complete admitted weight planes")
        # Validate all banks before publishing any exclusive provider binding.
        for bank in banks:
            bank.implementation = POLICY
            bank._owned_expert_plan = self
        if self._onecat:
            for bank in target_banks:
                bank._owned_expert_role = "onecat-target"
            if self.mtp:
                w.mtp.layer.moe.experts._owned_expert_role = "tensorfold-fp32-mtp"
        if self._onecat:
            owner.adopt(self._gate_up)
        w.meta["owned_expert_plan"] = self

    def arena(self, buffers):
        import torch

        rows = buffers.rows
        if buffers.prefill:
            if rows != self.prefill_rows:
                raise ValueError("owned prompt arena differs from its prepared rows")
        elif not 0 < rows <= self.rows:
            raise ValueError("owned decode arena differs from its prepared rows")
        b = buffers.moe
        if (b.act.shape != (rows, self.slots, self.partition.width) or b.act.dtype != torch.float16
                or not b.act.is_contiguous() or b.y.shape != (rows, self.slots, self.hidden)
                or b.y.dtype not in (torch.float16, torch.float32) or not b.y.is_contiguous()
                or b.pick.shape != (rows, self.slots) or b.pick.device != b.act.device
                or b.y.device != b.act.device):
            raise ValueError("owned arena cannot reuse the actual MoE storage")
        grouping = None
        if _GROUPED_DOWN == "grouped-v1":
            from tensorfold.cuda.sm70.gguf_ops import grouped_workspace_words

            grouping = torch.empty(grouped_workspace_words(rows * self.slots, self.partition.count),
                                   dtype=torch.int32, device=b.act.device)
        q8 = status = None
        if (self._onecat and self._gate_up.down_method == "onecat-q8-slots"
                and (not buffers.prefill or self._gate_up.prefill_method == "candidate")
                and getattr(buffers, "owner_role", "decode") != "mtp"):
            from tensorfold.cuda.sm70.onecat_moe_down import scratch_layout

            facts = scratch_layout(min(rows, 32))
            q8 = torch.empty(facts["q8_shape"], dtype=torch.uint8, device=b.act.device)
            status = torch.empty(facts["status_shape"], dtype=torch.int32, device=b.act.device)
        return Arena(self, torch.empty((rows, self.slots), dtype=torch.int64, device=b.act.device),
                     b.act, b.y, grouping, prefill=buffers.prefill, q8=q8, status=status)

    def reconcile(self, decoder):
        arenas = [decoder.buf, decoder.pbuf] + ([decoder.mbuf] if self.mtp else [])
        rows = decoder.buf.rows
        if self.mtp and decoder.mbuf.rows != rows:
            raise ValueError("owned method and target arena extents differ")
        expected = self.resources(rows)
        owners = [b.owned_experts for b in arenas]
        if any(a is None or a.plan is not self for a in owners):
            raise ValueError("owned execution arena lacks its prepared owner")
        pointers = [a.local.data_ptr() for a in owners]
        actual = sum(a.local.numel() * a.local.element_size() for a in owners)
        grouping_bytes = sum(0 if a.grouping is None else a.grouping.numel() * a.grouping.element_size() for a in owners)
        grouping_pointers = [a.grouping.data_ptr() for a in owners if a.grouping is not None]
        down_scratch = sum(t.numel() * t.element_size() for a in owners for t in (a.q8, a.status) if t is not None)
        if down_scratch != expected["onecat_down_scratch_bytes"]:
            raise MemoryError("materialized candidate down scratch differs from its additive reservation")
        if len(set(grouping_pointers)) != len(grouping_pointers) or grouping_bytes != expected["grouping_arena_bytes"]:
            raise MemoryError("materialized grouped routing arenas differ from their contained reservation")
        if len(set(pointers)) != len(pointers) or actual != expected["local_arena_bytes"]:
            raise MemoryError("materialized owned arenas differ from their contained reservation")
        result = {**expected, "materialized_local_arena_bytes": actual, "materialized_grouping_arena_bytes": grouping_bytes,
                  "materialized_onecat_down_scratch_bytes": down_scratch,
                  "arena_rows": [b.rows for b in arenas]}
        if self._onecat:
            owner = decoder.w.meta["onecat_experts"]
            if owner.spec is not self._gate_up or not owner.lease.enabled:
                raise RuntimeError("1Cat decode arena lacks its admitted resident weight owner")
            result["onecat_weight_residency"] = owner.profile()
        return result


@dataclass(frozen=True)
class Arena:
    plan: Plan
    local: object
    activation: object
    output: object
    grouping: object = None
    prefill: bool = False
    q8: object = None
    status: object = None

    def execute(self, bank, x, picks, out):
        if (getattr(bank, "_owned_expert_plan", None) is not self.plan or bank.implementation != POLICY
                or out.data_ptr() != self.output.data_ptr() or x.shape[0] > self.local.shape[0]):
            raise ValueError("owned execution lacks its exclusive prepared bank/arena")
        rows = x.shape[0]
        if (self.plan._onecat and (not self.prefill or self.plan._gate_up.prefill_method == "candidate")
                and bank._owned_expert_role == "onecat-target"):
            if self.grouping is None:
                raise ValueError("1Cat decoded role lacks its paid grouped-down arena")
            from tensorfold.cuda.sm70.gguf_ops import grouped_workspace_words

            # The bank/frame remain exclusively borrowed for this invocation.
            # A whole-prefill union pays packing once; every panel's selected
            # experts are a subset. No token/state survives into another layer.
            frame_prepared = (bank._onecat_provider.prepare_prefill_frame(bank, picks)
                              if self.prefill else False)
            # Every panel completes its packing and GU reads in current-stream
            # order before the next panel reuses the owner's shared frame.
            # Row independence preserves the original per-slot outer fold.
            for first in range(0, rows, 32):
                stop = min(first + 32, rows)
                words = grouped_workspace_words((stop - first) * picks.shape[1], self.plan.partition.count)
                candidate_scratch = ({} if self.q8 is None else
                                     {"q8": self.q8[:(stop - first) * self.plan.slots],
                                      "status": self.status[:stop - first]})
                if frame_prepared:
                    candidate_scratch["_frame_prepared"] = True
                bank._onecat_provider.run_slots(bank, x[first:stop], picks[first:stop],
                    local=self.local[first:stop], activation=self.activation[first:stop].view(-1, 160),
                    out=out[first:stop], grouping=self.grouping[:words], **candidate_scratch)
            return out
        if self.grouping is None:
            return _native(bank, x, picks, local=self.local[:rows],
                           activation=self.activation[:rows].view(-1, self.plan.partition.width), out=out)
        from tensorfold.cuda.sm70.gguf_ops import grouped_workspace_words

        words = grouped_workspace_words(rows * picks.shape[1], self.plan.partition.count)
        return _native(bank, x, picks, local=self.local[:rows],
                       activation=self.activation[:rows].view(-1, self.plan.partition.width), out=out, grouping=self.grouping[:words],
                       _gate_up=self.plan._reference_gate_up)


def _native(bank, x, picks, **scratch):
    """The bank's native ETP4 candidate; calls of up to 64 rows take the two-launch shared-expert FFN.

    The shared FFN keeps the reference program's operation boundaries (FP32 sums, SiLU and product, one FP16
    rounding, FP32 output) with a fixed per-row summation order (numerics-changing versus the padded-M32 cuBLAS
    reference: a different FP32 summation order). Prompt pieces of up to 64 rows take it too, as they took the
    same reference program as decode before, so a token's shared output does not depend on whether it was
    prefilled or decoded (a prefix-cache hit re-decodes prompt tail tokens). Larger prompt pieces and unsupported
    geometry keep the bank's own path.
    """
    from tensorfold.cuda.sm70 import gguf_ops, shared_ffn
    from .gguf_weights import GGUFDense

    shared = bank.shared
    if not (len(shared) == 3 and all(type(m) is GGUFDense for m in shared)
            and shared_ffn.selected(x, *(m.weight for m in shared))):
        return bank.forward_partitioned_native_candidate(x, picks, **scratch)
    part = bank.partition
    if part is None or part.etp != 4 or part.world != 8:
        raise ValueError("owned native candidate requires an explicit TP8/ETP4 bank")
    return gguf_ops.experts_owned(x, picks, bank.gate, bank.up, bank.down, first=part.first, experts=part.experts,
                                  width=bank.width, shared=shared_ffn.run(x, *(m.weight for m in shared)), **scratch)
