"""Control-frame operation codes the leader announces to every rank (engine.py) and the prefix cache issues."""

OP_STOP, OP_ATTACH, OP_DETACH, OP_FORWARD, OP_BATCH = 1, 2, 3, 4, 5
OP_SNAP, OP_RESTORE, OP_DROP, OP_COPY, OP_GROW = 6, 7, 8, 9, 10
OP_HSPILL, OP_HRESTORE = 11, 12                                   # host prefix tier (prefix_host.py)
OP_LAYERS = 13                                                    # continue a split prompt forward (engine.py)
OP_EXPERT_REBALANCE = 14                                          # phase, old epoch, new epoch, nonce, placement IDs
OP_RING_BIND, OP_RING_RELEASE = 15, 16                             # rank-local physical sliding-bank ownership
