"""Control-frame operation codes the leader announces to every rank (engine.py) and the prefix cache issues."""

OP_STOP, OP_ATTACH, OP_DETACH, OP_FORWARD, OP_BATCH = 1, 2, 3, 4, 5
OP_SNAP, OP_RESTORE, OP_DROP, OP_COPY, OP_GROW = 6, 7, 8, 9, 10
OP_HSPILL, OP_HRESTORE = 11, 12                                   # host prefix tier (prefix_host.py)
OP_LAYERS = 13                                                    # continue a split prompt forward (engine.py)
OP_AHEAD = 14                                                     # a decode round staged on the device (run-ahead)
# The TP8 vision tower (--vision; engine.py ``_tower``): kind in a. T_ENCODE: frame handle b of a c x d patch grid
# (rank 0's pixels broadcast); T_FREE: drop the handles in the payload.
OP_TOWER = 15
T_ENCODE, T_FREE = 1, 2
# One operation of the embedding model or the reranker beside this one (``companions.worker.over_pipes``)
OP_COMPANION = 16
# Every rank writes its host prefix tier image (cuda.kv_persist) and agrees. DeepSeek-V4.1 SM70 announces it with the
# same value, beside its own codes (32-41; 38 was its retired OP_HGROW).
OP_HPERSIST = 39
