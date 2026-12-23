"""tick.py: the transition with the sum: us a boundary behind 20 MB of reads in graphs, and the median phase times, per load order"""
import os, sys, json, statistics as st, torch
import test_ds41_sum_transition as T
FORMS = [("0", "0"), ("1", "0"), ("2", "0"), ("5", "1500"), ("5", "3000"), ("6", "3000")]

def ticks(c, rank):
    from tensorfold.cuda.sm70 import ds41_hc, ds41_dense as dense
    from test_ds41_dense_spread import planes
    gate, scratch = ds41_hc.gate("cuda"), dense.Scratch("cuda", 0)
    reader = dense.Group([planes(dense.Q8, n, 5120, n) for n in (1280, 512)], scratch)
    small = torch.randn(1, 5120, device="cuda").half()
    reads = lambda: (reader(small), reader(small))
    def graph(fn):
        for _ in range(2): fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(40): fn()
        return g
    def timed(g):
        ts = []
        for _ in range(15):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); b.synchronize(); ts.append(a.elapsed_time(b) * 1e3 / 40)
        return st.median(ts)
    base, found = timed(graph(reads)), []
    for rows in (1, 6, 11, 16, 22, 44):
        residual, rest = T.boundary(rows, rows)
        for kind, more in T.sums(rows, rank, rows).items():
            if kind == "pair": continue
            row = {"rows": rows, "sum": kind}
            for order in (FORMS, FORMS[::-1]):
                for defer, pause in order:
                    os.environ["HC_DEFER"], os.environ["HC_PAUSE"] = defer, pause
                    g = graph(lambda: (reads(), ds41_hc.transition(residual, c.pending(*more), gate=gate, **rest)))
                    us = timed(g) - base
                    for _ in range(12): g.replay()
                    torch.cuda.synchronize()
                    x = ds41_hc.extension().ticks().double(); x = x[x[:, 0, 0] > 0]
                    rel = torch.where(x > 0, x - x[:, :, 0].min(1).values[:, None, None], torch.nan)
                    last = torch.nan_to_num(rel, nan=-1).max(1).values.median(0).values / 1e3
                    row.setdefault(f"{defer}/{pause}", []).append((round(us, 1), [round(float(v), 1) for v in last[1:10]]))
                    del g
            found.append(row)
    return {"us": found}

if __name__ == "__main__":
    if sys.argv[1] == "rank":
        rank, world, port = map(int, sys.argv[2:5])
        from tensorfold.cuda.comm import NCCL
        from tensorfold.families.deepseek_v4.cuda.collectives import Collectives
        comm = NCCL(); comm.open(rank, world, "127.0.0.1", port, row_reduce=True, hier128=(80, 5120))
        r = ticks(Collectives(comm), rank); torch.cuda.synchronize(); comm.close(); print(json.dumps(r), flush=True)
    else:
        T.__file__ = __file__
        out = T.run_ranks("ticks")
        json.dump(out, open("/runs/" + sys.argv[1], "w"))
        for i in (0,):
            for u in out[i]["us"]:
                print(u["rows"], u["sum"])
                for k, v in u.items():
                    if "/" in k: print("   ", k, v)
