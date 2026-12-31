"""GGUF loader allocation plans adapted to the shared CUDA admission contract."""

from providerone.cuda.capacity import Weights


def capacity_options(model_dir, rank, world, mtp=False, mtp_model_dir=None, draft_ids=None, prefill_plan=None,
                     position_profile=None, expert_tensor_parallel_size=None, routing_rows=None, _onecat_owner=None):
    from .gguf_weights import model_plan, weight_byte_plan

    plan = weight_byte_plan(model_dir, tp=(rank, world), mtp=mtp, draft_ids=draft_ids,
                            mtp_model_dir=mtp_model_dir,
                            **({"_onecat_owner": _onecat_owner} if _onecat_owner is not None else {}),
                            **({"expert_tensor_parallel_size": expert_tensor_parallel_size} if expert_tensor_parallel_size is not None else {}),
                            **({"routing_rows": routing_rows} if routing_rows is not None else {}),
                            **({"prefill_plan": prefill_plan} if prefill_plan is not None else {}),
                            **({"position_profile": position_profile} if position_profile is not None else {}))
    if mtp:
        if mtp_model_dir is None:
            raise ValueError("GGUF native MTP requires a matching stock floating or shared-GGUF companion")
        from .sm70_mtp_weights import byte_plan

        prototype, _ = model_plan(model_dir, (rank, world),
            **({"position_profile": position_profile, "rope": position_profile.target.rope}
               if position_profile is not None else {}),
            **({"expert_tensor_parallel_size": expert_tensor_parallel_size} if expert_tensor_parallel_size is not None else {}))
        draft = byte_plan(prototype, mtp_model_dir, tp=(rank, world),
                          **({"routing_rows": routing_rows} if routing_rows is not None else {}))
        plan["resident_bytes"] += draft["resident_bytes"]
        for field in ("staging_bytes", "host_staging_bytes"):
            plan[field] = max(plan[field], draft[field])
        plan["workspace_bytes"] += draft["workspace_bytes"]

    def estimate(_directory):
        return (Weights(int(plan["resident_bytes"]), int(plan["staging_bytes"]), 0),
                int(plan["host_staging_bytes"]))

    return {"weight_estimator": estimate,
            "host_resident": int(plan["host_resident_bytes"]),
            "host_extra_staging": 0,
            "device_workspace_bytes": int(plan.get("workspace_bytes", 0))}
