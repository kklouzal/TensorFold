"""Control-frame operation codes the leader announces to every rank (engine.py) and the prefix cache issues."""

OP_STOP, OP_ATTACH, OP_DETACH, OP_FORWARD, OP_BATCH = 1, 2, 3, 4, 5
OP_SNAP, OP_RESTORE, OP_DROP, OP_COPY, OP_GROW = 6, 7, 8, 9, 10
OP_HSPILL, OP_HRESTORE = 11, 12                                   # host prefix tier (prefix_host.py)
OP_LAYERS = 13                                                    # continue a split prompt forward (engine.py)
OP_AHEAD = 14                                                     # a decode round staged on the device (run-ahead)
# Every rank writes its host prefix tier image (cuda.kv_persist) and agrees. DeepSeek-V4.1 SM70 announces it with the
# same value, beside its own codes (32-41; 38 was its retired OP_HGROW).
OP_HPERSIST = 39
