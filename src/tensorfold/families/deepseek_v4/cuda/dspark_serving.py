"""DSpark speculative serving: preparation of the verification owner and the per-lane acceptance decisions."""

import math

import torch

from . import dspark_weights as dw


def sampled_draftable(sampling) -> bool:
    """A positive finite temperature: verification draws the serial decoder's tokens (``decide_sampled``)."""
    return sampling is not None and math.isfinite(sampling.temperature) and sampling.temperature > 0


def prepare_128k_verifier(engine, weights: dw.DSparkWeights, *, bucket: int, depth: int):
    """Build a detached eager owner from preloaded weights for a stopped TP8 scheduler.

    The private caller owns draft residency, startup budgeting and any later
    graph capture. This function never installs the verifier on the engine.
    """
    target = engine.target
    if (engine.context != 131072 or engine.yarn_factor != 16 or target.rotor_cache is None or engine.graphs is None
            or engine._closed or engine.scheduler is not None or engine.part is not None or target.pool.owned
            or getattr(engine, "_draft_verify", None) is not None):
        raise ValueError("DSpark preparation requires an idle private 128K H64 target with decode graphs")
    if (type(bucket) is not int or not 1 <= bucket <= min(3, engine.streams)
            or type(depth) is not int or not 1 <= depth <= dw.BLOCK):
        raise ValueError("DSpark preparation requires an explicit supported bucket and depth")
    return prepare_verifier(engine, weights, ((bucket, depth),))


def prepare_verifier(engine, weights: dw.DSparkWeights, shapes: tuple[tuple[int, int], ...]):
    """Construct the shared head and rollback owner before capture and admission; ``shapes``: (vector width,
    drafts per stream) for consecutive widths from one."""
    from .dspark_graph import FixedVerifyOwner, SpecShape
    from .dspark_head import DSparkHead
    from .speculation import Speculation

    target = engine.target
    vocab_first = target.w.embed_first
    layout = dw.ft_layout(target.g, rank=engine.rank, world=engine.world, vocab_first=vocab_first)
    if len(target.w.layers) != target.g.layers:
        raise ValueError("DSpark weights must match the loaded 1017 target and this rank's head")
    _check_head_weights(target, weights, layout)
    head = DSparkHead(weights, slots=engine.slots, comm=engine.coll, device=target.device,
                     vocab_first=vocab_first, target_embed=target.embed, window_rope=target.window_rope)
    spec = Speculation(target)
    shapes = tuple(SpecShape(engine, head, spec, bucket, depth, engine.context, use_prepared_embedding=True)
                   for bucket, depth in shapes)
    if len(shapes) == 1:
        return FixedVerifyOwner(shapes[0])
    return FixedVerifyOwner(shapes[-1], narrower=shapes[:-1])


def prepare_pipeline_draft_head(target, weights: dw.DSparkWeights, *, target_embed):
    """Prepare a private eager draft head on the PP2 output stage.

    ``target_embed`` is an input-stage producer adapter. For each requested
    ID it must return the completed original target embedding row in owned
    CUDA storage, ready for use on the output lane's current stream. The head
    retains the NOISE row from startup and requests anchor rows on each draft.
    The caller supplies this output stage's vocabulary projection when it
    invokes the head. Stage transport, verification and graph capture are
    outside this preparation contract.
    """
    from .dspark_head import DSparkHead

    w = target.w
    if w.tp != 4 or w.head is None or w.embed is not None or target.rotor_cache is None:
        raise ValueError("DSpark pipeline preparation requires the TP4 RotorQuant output owner")
    if not callable(target_embed) or getattr(target_embed, "__self__", None) is target:
        raise ValueError("DSpark pipeline preparation needs the input-stage producer's ready embedding adapter")
    vocab_first = w.rank * (target.g.vocab // w.tp)
    layout = dw.ft_layout(target.g, rank=w.rank, world=w.tp, vocab_first=vocab_first, stage=w.stage)
    _check_head_weights(target, weights, layout)
    return DSparkHead(weights, slots=target.slots, comm=target.c, device=target.device, vocab_first=vocab_first,
                      target_embed=target_embed, window_rope=target.window_rope)


def _check_head_weights(target, weights, layout):
    if (weights.layout != layout or [stage.index for stage in weights.stages] != list(range(dw.STAGES))
            or weights.markov_head.shape != (dw.VOCAB // layout.world, dw.MARKOV_RANK)
            or weights.markov_embed.shape != (dw.VOCAB, dw.MARKOV_RANK)
            or any(tensor.device != target.device or tensor.dtype != torch.bfloat16
                   for tensor in (weights.markov_head, weights.markov_embed))):
        raise ValueError("DSpark weights must match the loaded 1017 target and this rank's head")


def decide(choices, anchor, proposed, room, eos):
    from tensorfold.engine.draft_acceptance import accepted_prefix

    if len(choices) != len(proposed) + 1 or room <= 0:
        raise ValueError("invalid DSpark verification result geometry")

    def reachable():
        for token, error in choices:
            if error is not None:
                raise error
            yield token

    return accepted_prefix(reachable(), [anchor, *proposed], room, eos)


def decide_sampled(sampling, logits, anchor, proposed, position, room, eos, constraint=None, sampler=None):
    """Sampled verification coupled to serial decoding: every row draws the target's own keyed token.

    Row j (the anchor, then each proposal) samples position ``position + 1 + j`` with ``sample_rows``, the serial
    decoder's rule (seed, position and token keyed), and a proposal survives only its parent's draw, as greedy
    verification keeps an argmax. Every emitted token is the token serial decoding draws, so drafting changes no
    reply; a point-mass proposal survives with probability p(token), as under standard rejection. A reply grammar
    first drops proposals no path can keep, then masks each retained row by its path. ``sampler``: a one-rank
    full-vocabulary ``DeviceSampler`` that draws every retained row at once under the same rule (a top-k-off
    policy); each row keeps ``sample_rows``' NaN/+inf and no-finite-score errors, raised only if the row is reached.
    """
    from tensorfold.cuda.sampling import sample_rows

    from .device_sampling import eligible

    if len(logits) != len(proposed) + 1 or room <= 0:
        raise ValueError("invalid DSpark verification result geometry")
    tokens = [anchor, *proposed]
    rows = logits
    if constraint is not None:
        window = constraint.window(tokens, list(range(-1, len(proposed))))
        tokens = window.tokens
        rows = constraint.mask(logits[:len(tokens)], window) if window.rows else logits[:len(tokens)]
    if sampler is not None and eligible(sampling):
        return decide(_device_rows(sampler, rows[:len(tokens)], position, sampling), anchor, tokens[1:], room, eos)
    # only rows a surviving parent can reach are drawn
    choices = []
    for j in range(len(tokens)):
        choice = sample_rows(rows[j:j + 1], [position + 1 + j], sampling)[0]
        choices.append((choice, None))
        if j + 1 >= len(tokens) or choice != tokens[j + 1] or choice in eos or len(choices) >= room:
            break
    return decide(choices + [(None, None)] * (len(tokens) - len(choices)), anchor, tokens[1:], room, eos)


def _device_rows(sampler, rows, position, sampling):
    """[(token, error)] of full rows [n, vocab] drawn at positions position + 1 + j (one host read)."""
    from .device_sampling import row_words

    n = rows.shape[0]
    rows = rows.float().contiguous()
    top = rows.max(-1).values
    tokens = sampler.sample(rows, top, sampler.upload([position + 1 + j for j in range(n)]),
                            sampler.words(row_words(sampling) * n, n))
    bad = (torch.isnan(rows) | torch.isposinf(rows)).any(-1)
    flags = torch.stack([tokens, bad.long(), (~torch.isfinite(top)).long()], 1).tolist()
    out = []
    for token, nan, empty in flags:
        if nan:
            out.append((None, ValueError("sampling scores contain NaN or positive infinity")))
        elif empty:
            out.append((None, ValueError("a complete vocabulary row needs at least one finite score")))
        else:
            out.append((token, None))
    return out


def decide_unmasked(constraint, choices, anchor, proposed, room, eos):
    """A lane whose grammar is idle at its anchor, chosen from unmasked rows: only the rows before the first one the
    grammar constrains along the proposals (or the first proposal it cannot keep) are reachable this round; that row
    waits for the next round's masked choice. Row 0 is unconstrained, so a round always emits a token."""
    tokens = [anchor, *proposed]
    window = constraint.window(tokens, list(range(-1, len(proposed))))
    limit = min(window.rows[0] if window.rows else len(tokens), len(window.tokens))
    return decide(choices[:limit], anchor, tokens[1:limit], room, eos)


def decide_constrained(constraint, logits, choices, anchor, proposed, room, eos):
    """Read only reachable target choices in the reply grammar's current state."""
    from .round_sampling import compact_packet, greedy_tokens

    window = constraint.window([anchor, *proposed], list(range(-1, len(proposed))))
    # A linear proposal chain can only lose a suffix. The target has already
    # evaluated all its rows, but only the retained prefix can be selected.
    width = len(window.tokens)
    if window.rows:
        rows = constraint.mask(logits[:width], window)
        choices = greedy_tokens(compact_packet(rows, 0).cpu().unsqueeze(0), width)
    return decide(choices[:width], anchor, window.tokens[1:], room, eos)
