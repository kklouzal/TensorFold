"""What do the draft counters of a server say about four ideas for more tokens a round? Each with an error bar.

  draft_decisions.py read [--url URL] [--save STATS.json]
  draft_decisions.py show STATS.json

The server must run with PROVIDERONE_DS41_DRAFT_DETAIL=1 (ideas 1 and 2) and with PROVIDERONE_DS41_DRAFT_RECORD=8 and rejection
sampling (ideas 2 to 4). The counters begin at its start, so read them once, at the end of a day of ordinary use or of a
test. The command only reads /stats: it may ask a server that serves users.

  1 copy first      behind 16 or more matching tokens, draft 15 tokens from the text without asking the drafter
  2 steer           a bonus on the score of the staged copy's token while the drafts follow the copy
  3 temperature     a constant factor on the drafter's inverse temperature
  4 confidence      a scale on the drafter's confidences, which share the rows between two and more streams

Gains 1 and 2 are in tokens a second at one stream, from the round times of --short-ms and --long-ms (six and sixteen
rows; the defaults were measured on eight V100s at 150 W). Gain 3 is in tokens a round. The error is the jackknife over 32
groups of replies, printed as +- two standard errors: rounds of one reply are alike, replies are not. The limits were
written before any of these counters was read.

Verdicts: BUILD or CHANGE when the whole interval is past the limit, DROP or KEEP when none of it is, else OPEN: read more.
There is no pass or fail. Exit code: 0 done, 2 the server or the file could not be used or has none of the counters.
"""

import array
import base64
import math
import sys

if __package__:
    from . import client
else:
    import client

SHORT_MS, LONG_MS = 11.42, 17.19    # median verify rounds of one stream
FIVE_LIMIT = 0.90                   # 1: the drafter keeps all five more often than this: the text alone adds nothing
SPEED_LIMIT = 0.01                  # 1, 2: a gain below this does not carry the work and its risks
STEP_LIMIT = 0.93                   # 2: from this chance a step on, the model gives no gain
TOKENS_LIMIT = 0.005                # 3
SCALE_LIMIT = 1.2                   # 4: a head too flat by 0.7 (scale 1.43) cost 0.8 to 2.1 % in simulation; too sharp, nothing
LEAST_GROUPS = 8                    # an error from fewer groups of replies means little
DRAFTS, BINS, RULES = 5, 16, ("one by one", "block")
LAW_SUMS = 6                        # ``ds41_reject_launch.h``: kLawSums, kBinsAt, kCopyAt, kCopySums
BINS_AT = len(RULES) * DRAFTS * LAW_SUMS
COPY_AT = BINS_AT + DRAFTS * BINS * 3
COPY_SUMS = 12


def jackknife(groups: list, figure) -> tuple[float, float, int]:
    """(``figure`` of the sum of ``groups``, two standard errors, groups with anything in them). ``groups``: equally long
    rows of sums; ``figure`` may return None where it has no value."""
    used = [row for row in groups if any(row)]
    total = [math.fsum(column) for column in zip(*used)]
    value = figure(total) if used else None
    if value is None:
        return math.nan, math.nan, len(used)
    without = [figure([a - b for a, b in zip(total, row)]) for row in used]
    n = len(used)
    if n < 2 or any(v is None for v in without):
        return value, math.inf, n
    mean = math.fsum(without) / n
    return value, 2 * math.sqrt((n - 1) / n * math.fsum((v - mean) ** 2 for v in without)), n


def verdict(value: float, error: float, groups: int, limit: float, above: str, below: str) -> str:
    if groups < LEAST_GROUPS or not math.isfinite(value + error):
        return f"OPEN: {groups} groups of replies are too few"
    return above if value - error > limit else below if value + error < limit else "OPEN"


def percent(value: float, error: float, sign: str = "+") -> str:
    return f"{100 * value:{sign}.2f} % +- {100 * error:.2f}"


def ratio(top: float, bottom: float):
    return top / bottom if bottom > 0 else None


# ---------------------------------------------------------------- idea 1: host counters

def copy_groups(detail: dict, width: str = "1") -> tuple[list, list]:
    """(names, sums by group) of ``dspark.detail.copies`` at one width, every rule together."""
    cells = list(detail.get("copies", {}).get(width, {}).values())
    if not cells:
        return [], []
    names = cells[0]["group_fields"]
    return names, [[math.fsum(values) for values in zip(*rows)] for rows in zip(*(cell["groups"] for cell in cells))]


def leaves(detail: dict) -> None:
    """How often a draft leaves a followed copy that was right there."""
    for length, name in (("short", "fewer than 16"), ("long", "16 or more")):
        held = wrong = steps = 0
        for cell in detail.get("copies", {}).get("1", {}).values():
            row = cell["steps"][length]
            held, wrong, steps = held + sum(row["held"]), wrong + sum(row["left_right"]), steps + sum(row["steps"])
        if held + wrong:
            print(f"  behind {name} matching tokens, of {steps} drafts: {100 * held / steps:.1f} % are the copy's and kept; "
                  f"where the copy was right, {100 * wrong / (held + wrong):.1f} % left it")


def copy_first(detail: dict, short: float, long: float) -> str:
    print("1 copy first, one stream")
    names, groups = copy_groups(detail)
    at = {name: i for i, name in enumerate(names)}
    if not groups or not sum(row[at["trials"]] for row in groups):
        print("  no round behind 16 matching tokens")
        return "OPEN: nothing counted"
    leaves(detail)
    of = lambda name: lambda s: s[at[name]]
    five = jackknife(groups, lambda s: ratio(s[at["long_five"]], s[at["long"]]))
    print(f"  the drafter keeps all five in {percent(*five[:2], '')} of {sum(map(of('long'), groups)):.0f} such rounds "
          f"(limit {100 * FIVE_LIMIT:.0f} %)")

    def saved(s):
        spent = (s[at["rounds"]] - s[at["extended"]]) * short + s[at["extended"]] * long
        frames = s[at["replaced"]] * short + (s[at["replaced_extended"]] - s[at["trials"]]) * long
        return spent / (spent - frames) - 1 if spent > max(frames, 0) else None

    trials = sum(map(of("trials"), groups))
    print(f"  one frame of copied text stands for {sum(map(of('replaced'), groups)) / trials:.2f} rounds of the drafter's own "
          f"rows and {sum(map(of('replaced_extended'), groups)) / trials:.2f} with copied ones ({trials:.0f} trials)")
    gain = jackknife(groups, saved)
    print(f"  tokens/s {percent(*gain[:2])} (limit {100 * SPEED_LIMIT:.0f} %)")
    if five[2] >= LEAST_GROUPS and five[0] - five[1] > FIVE_LIMIT:
        return "DROP: the drafter follows the text by itself"
    return verdict(*gain, SPEED_LIMIT, "BUILD", "DROP")


# ---------------------------------------------------------------- ideas 2 to 4: the record of the tested rows

def recorded(record: dict, more: bool) -> list:
    """The sums by group for frames of one stream, or of ``more``."""
    groups, classes, sums = record["shape"]
    values = array.array("f", base64.b64decode(record["sums"]))
    if sys.byteorder == "big":
        values.byteswap()
    if (sums, len(values)) != (COPY_AT + DRAFTS * COPY_SUMS, groups * classes * sums):
        raise client.CannotCheck("the record has another layout than this command knows")
    return [list(values[(g * classes + more) * sums:(g * classes + more + 1) * sums]) for g in range(groups)]


def law(s, rule: int, k: int) -> float:
    """The expected kept drafts under factor ``k``, over all rows."""
    return sum(s[(rule * DRAFTS + j) * LAW_SUMS + 1 + k] for j in range(DRAFTS))


def frames(s, rule: int) -> float:
    return s[rule * DRAFTS * LAW_SUMS]


def steer(record: dict, detail: dict, short: float, long: float) -> str:
    print("2 steer the drafts to a staged copy, one stream")
    groups = recorded(record, False)
    choices = detail.get("by_choice", {}).get("1", {}).values()
    names, own = copy_groups(detail)
    extended = sum(row[names.index("extended")] for row in own) if own else 0
    copied = sum(cell["copies_kept"] for cell in choices) / extended if extended else 7.8
    lanes = lambda s: s[COPY_AT]
    kept = lambda s, b: sum(s[COPY_AT + j * COPY_SUMS + 1 + b] for j in range(DRAFTS))
    whole = lambda s, b: s[COPY_AT + (DRAFTS - 1) * COPY_SUMS + 8 + b]       # all five are the copy's, and kept
    if not sum(map(lanes, groups)):
        print("  no recorded frame followed a copy")
        return "OPEN: nothing recorded"

    def speed(s, b):
        count = frames(s, 0) + frames(s, 1)
        if count <= 0:
            return None
        drafts = law(s, 0, 0) + law(s, 1, 0) + kept(s, b) - kept(s, 0)
        return (count + drafts + whole(s, b) * copied) / (count * short + whole(s, b) * (long - short))

    def step(s):
        return max(0.0, s[COPY_AT + (DRAFTS - 1) * COPY_SUMS + 8] / lanes(s)) ** (1 / DRAFTS) if lanes(s) > 0 else None

    today = jackknife(groups, step)
    share = jackknife(groups, lambda s: ratio(lanes(s), frames(s, 0) + frames(s, 1)))
    print(f"  {percent(*share[:2], '')} of the frames follow a copy; a draft is the copy's and kept with {percent(*today[:2], '')} "
          f"a step (limit {100 * STEP_LIMIT:.0f} %); an extended round keeps {copied:.1f} copied drafts")
    gains = []
    for b, bonus in enumerate(record["bonuses"], 1):
        gain = jackknife(groups, lambda s: None if speed(s, 0) is None or speed(s, b) is None else speed(s, b) / speed(s, 0) - 1)
        gains.append(gain)
        print(f"  bonus {bonus:g}: tokens/s {percent(*gain[:2])} (limit {100 * SPEED_LIMIT:.0f} %)")
    if today[2] >= LEAST_GROUPS and today[0] - today[1] > STEP_LIMIT:
        return "DROP: the drafts follow the copy by themselves"
    result = best(gains, SPEED_LIMIT, "BUILD", "DROP")
    if result == "BUILD":           # a frame grows when all five drafts are the copy's, kept or not; only the kept ones are counted
        print("  provisional: the longer frames of copies that were drafted and not kept are not charged")
    return result


def best(gains: list, limit: float, above: str, below: str) -> str:
    """The verdict on several values of one constant: one past the limit is enough, and all must miss it."""
    found = [verdict(*gain, limit, above, below) for gain in gains]
    return next((v for v in found if v == above), below if all(v == below for v in found) else
                next((v for v in found if v.startswith("OPEN")), "OPEN"))


def temperature(record: dict) -> str:
    print("3 a factor on the drafter's inverse temperature")
    out = []
    for more, name in ((False, "one stream"), (True, "more streams")):
        groups = recorded(record, more)
        for rule, title in enumerate(RULES):
            count = sum(frames(s, rule) for s in groups)
            if not count:
                continue
            tokens = jackknife(groups, lambda s: None if frames(s, rule) <= 0 else 1 + law(s, rule, 0) / frames(s, rule))
            print(f"  {name}, {title}: {count:.0f} lanes, {tokens[0]:.3f} +- {tokens[1]:.3f} expected tokens a round without copies")
            gains = []
            for k, factor in enumerate(record["factors"]):
                if k:
                    gain = jackknife(groups, lambda s: None if frames(s, rule) <= 0 else
                                     (law(s, rule, k) - law(s, rule, 0)) / (frames(s, rule) + law(s, rule, 0)))
                    gains.append(gain)
                    print(f"    factor {factor:g}: tokens a round {percent(*gain[:2])}")
            out.append(f"{name}, {title}: {best(gains, TOKENS_LIMIT, 'CHANGE', 'KEEP')}")
    print(f"  (limit {100 * TOKENS_LIMIT:.1f} %)")
    return "; ".join(out) or "OPEN: nothing recorded"


def scale_of(bins: list):
    """The a of the best fit true chance = sigmoid(a * logit + b) through ``bins`` (weight, confidence, truth sums)."""
    points = [(w, math.log(c / (w - c)), t / w) for w, c, t in bins if w > 0 and 0 < c < w]
    if len(points) < 2:
        return None
    a, b = 1.0, 0.0
    for _ in range(50):
        ga = gb = haa = hab = hbb = 0.0
        for w, x, y in points:
            p = 1 / (1 + math.exp(-max(-50.0, min(50.0, a * x + b))))
            g, h = w * (y - p), w * p * (1 - p)
            ga, gb, haa, hab, hbb = ga + g * x, gb + g, haa + h * x * x, hab + h * x, hbb + h
        det = haa * hbb - hab * hab
        if det <= 1e-12 * haa * hbb:
            return None
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a + max(-1.0, min(1.0, da)), b + max(-1.0, min(1.0, db))
        if abs(da) + abs(db) < 1e-10:
            break
    return a


def confidence(record: dict) -> str:
    print("4 the drafter's confidence against the true chance to be kept, two and more streams")
    groups = recorded(record, True)
    cell = lambda s, j, n: s[BINS_AT + (j * BINS + n) * 3:BINS_AT + (j * BINS + n) * 3 + 3]
    if not any(any(s[BINS_AT:COPY_AT]) for s in groups):
        print("  no recorded frame of two or more streams")
        return "OPEN: nothing recorded"
    for j in range(DRAFTS):
        part = lambda s, i: sum(cell(s, j, n)[i] for n in range(BINS))
        said = jackknife(groups, lambda s: ratio(part(s, 1), part(s, 0)))
        gap = jackknife(groups, lambda s: None if part(s, 0) <= 0 else (part(s, 2) - part(s, 1)) / part(s, 0))
        print(f"  draft {j + 1}: confidence {100 * said[0]:.1f} %, true {percent(*gap[:2])} away from it")
    scale = jackknife(groups, lambda s: scale_of([[sum(cell(s, j, n)[i] for j in range(DRAFTS)) for i in range(3)]
                                                 for n in range(BINS)]))
    print(f"  the best scale on the confidence logits: {scale[0]:.3f} +- {scale[1]:.3f} (limit {SCALE_LIMIT}; above 1: the head is "
          "too flat)")
    return verdict(*scale, SCALE_LIMIT, "CHANGE: fit a scale", "KEEP")


def show(stats: dict, short: float, long: float) -> int:
    drafting = stats.get("dspark") or {}
    detail, record = drafting.get("detail") or {}, drafting.get("record") or {}
    if not record.get("frames"):
        record = {}
    if not detail.get("copies") and not record:
        raise client.CannotCheck("no draft counters: start the server with PROVIDERONE_DS41_DRAFT_DETAIL=1 and "
                                 "PROVIDERONE_DS41_DRAFT_RECORD=8, and read them after some hundred recorded frames")
    if record:
        print(f"{record['frames']} recorded frames, every {record['every']}th")
        sharpen, bonus = record.get("law", (1.0, 0.0))
        if (sharpen, bonus) != (1.0, 0.0):
            print(f"the server drafts with factor {sharpen:g} and bonus {bonus:g} already: ideas 2 and 3 come on top of them")
    ideas = [lambda: copy_first(detail, short, long)] if detail.get("copies") else []
    if record:
        ideas += [lambda: steer(record, detail, short, long), lambda: temperature(record), lambda: confidence(record)]
    for idea in ideas:
        print(f"  -> {idea()}")
    return client.PASSED


def read(args) -> int:
    stats = client.Server(args.url, "unused").stats()
    if args.save:
        client.save(args.save, stats)
    return show(stats, args.short_ms, args.long_ms)


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("read", help="read a server's counters now")
    ask.add_argument("--url", default="http://127.0.0.1:8000", help="the server (default %(default)s)")
    ask.add_argument("--save", help="also keep the whole /stats answer in this file")
    ask.set_defaults(func=read)
    old = commands.add_parser("show", help="a saved /stats answer")
    old.add_argument("stats")
    old.set_defaults(func=lambda args: show(client.load(args.stats), args.short_ms, args.long_ms))
    for command in (ask, old):
        command.add_argument("--short-ms", type=float, default=SHORT_MS, help="a round of six rows (default %(default)s)")
        command.add_argument("--long-ms", type=float, default=LONG_MS, help="a round of sixteen rows (default %(default)s)")
    args = parser.parse_args(argv)
    return client.run(args.func, args)


if __name__ == "__main__":
    sys.exit(main())
