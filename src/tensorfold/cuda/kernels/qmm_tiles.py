"""The grouped 4-bit lane matmul's block by rows and chip (host only; blocks never change bits)."""

WIDE_SMS = 96               # SM 12.0 GPUs from this many SMs (the RTX PRO 6000's 188) take the wide blocks


def group_tile(m: int, major: int, minor: int, sms: int) -> int:
    """0 (the kernel's own pick by rows and chip) or a wide block for ``m`` rows on SM major.minor with ``sms`` SMs."""

    if (major, minor) != (12, 0) or sms < WIDE_SMS or m <= 16:
        return 0
    return 12 if m <= 32 else 11 if m <= 64 else 10 if m <= 96 else 11


def capped_row_tile(m: int) -> int:
    """Rows a program takes: 16 to 128, then tiles of 128 (a row's bits never depend on its tile)."""

    for b in (16, 32, 64, 128):
        if m <= b:
            return b
    return 128


_SPLIT_K = """def split_k(n: int, k: int{signature}) -> int:
    tiles, units, sk = -(-n // {bn}), k // {unit}, 1
    while sk < {cap} and tiles * sk < {target} and units % (sk * 2) == 0 and units // (sk * 2) >= {floor}:
        sk *= 2
    return sk
"""


def k_split_rule(bn: int, unit: int, cap: int, target: int, floor: int, params: tuple[str, ...] = ()):
    """One family matmul's K-slice count, a function of the weight's shape (n, k) alone (never of the row count):
    double ``sk`` from 1 while it stays under ``cap``, the ceil(n / ``bn``) column tiles times ``sk`` stay under
    ``target`` programs, ``sk * 2`` divides the k // ``unit`` K units and each slice keeps at least ``floor`` units.

    Returns ``split_k(n, k, ...)`` taking the names in ``params`` ("unit", "target"), in that order, as parameters
    defaulting to the given values. Eager launches call it per matmul, so it is compiled with the other constants as
    literals: a hand-written copy's bytecode and cost (closure loads or default-filled parameters measured 1-6%
    slower a call on the serving image's Python 3.15)."""

    constants = {"bn": bn, "unit": unit, "cap": cap, "target": target, "floor": floor}
    if any(type(value) is not int or value < 1 for value in constants.values()):
        raise ValueError(f"K-slice rule constants must be positive integers: {constants}")
    if not set(params) <= {"unit", "target"} or len(set(params)) != len(params):
        raise ValueError(f"K-slice rule parameters are 'unit' and/or 'target', not {params}")
    text = _SPLIT_K.format(signature="".join(f", {name}: int = {constants[name]}" for name in params),
                           **{**constants, **{name: name for name in params}})
    scope: dict = {}
    exec(compile(text, f"<k_split_rule {bn} {unit} {cap} {target} {floor} {params}>", "exec"), scope)
    return scope["split_k"]
