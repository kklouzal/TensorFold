"""DSpark speculative serving: preparation of the verification owner and the per-lane acceptance decisions."""

import math

import torch

from . import dspark_weights as dw


def sampled_draftable(sampling) -> bool:
    """A positive finite temperature: verification draws with the serial decoder's keyed rule (``decide_sampled``)."""
    return sampling is not None and math.isfinite(sampling.temperature) and sampling.temperature > 0


def own_rows(bucket: int, depth: int, tokens: int, menu):
    """(most rows, row menu or None) of the counts a ``bucket``-stream vector fills with the drafter's own drafts,
    where its menu has larger ones for copied drafts too (``FixedVerifyOwner``'s ``plain``); None where it has not."""
    counts = (*(menu[0] if menu else ()), tokens)
    own = tuple(count for count in counts if count <= bucket * (dw.BLOCK + 1))
    if depth <= dw.BLOCK or not own or own == counts:
        return None
    return own[-1], (own[:-1], menu[1]) if own[1:] else None


def prepare_verifier(engine, weights: dw.DSparkWeights, shapes: tuple[tuple, ...]):
    """Construct the shared head and rollback owner before capture and admission; ``shapes``: (vector width, most
    drafts per stream, verify rows of the vector, ``SpecShape``'s row menu or None) for consecutive widths from one,
    each prepared at every verify index class of the context (``graphs.VERIFY_INDEX_CLASSES``). A width whose streams
    may draft past the head's block reads the owner's staged copies, and has a second shape at each class for vectors
    without any (``own_rows``)."""
    from .dspark_graph import COPY_TOKENS, FixedVerifyOwner, SpecShape
    from .dspark_head import DSparkHead
    from .graphs import VERIFY_INDEX_CLASSES, index_classes
    from .speculation import MAX_ROWS, Speculation

    target = engine.target
    vocab_first = target.w.embed_first
    layout = dw.ft_layout(target.g, rank=engine.rank, world=engine.world, vocab_first=vocab_first)
    if (weights.layout != layout or len(target.w.layers) != target.g.layers
            or [stage.index for stage in weights.stages] != list(range(dw.STAGES))
            or weights.markov_head.shape != (dw.VOCAB // layout.world, dw.MARKOV_RANK)
            or weights.markov_embed.shape != (dw.VOCAB, dw.MARKOV_RANK)
            or any(tensor.device != target.device or tensor.dtype != torch.bfloat16
                   for tensor in (weights.markov_head, weights.markov_embed))):
        raise ValueError("DSpark weights must match the loaded V4.1 target and this rank's head")
    head = DSparkHead(weights, slots=engine.slots, comm=engine.coll, device=target.device,
                     vocab_first=vocab_first, target_embed=target.embed, window_rope=target.window_rope)
    rows = max(depth for _, depth, _, _ in shapes) + 1
    spec = Speculation(target, max(MAX_ROWS, rows))
    copies = (torch.full((engine.slots, 1 + COPY_TOKENS), -1, dtype=torch.int64, device=target.device)
              if rows > dw.BLOCK + 1 else None)
    plain = tuple((bucket, depth, *own) for bucket, depth, tokens, menu in shapes
                  if (own := own_rows(bucket, depth, tokens, menu)) is not None)
    build = lambda widths: tuple(
        SpecShape(engine, head, spec, bucket, depth, index_context, use_prepared_embedding=True, tokens=tokens,
                  menu=menu, copies=copies)
        for bucket, depth, tokens, menu in widths
        for index_context in index_classes(engine.context, VERIFY_INDEX_CLASSES))
    return FixedVerifyOwner(*build(shapes), copies=copies, plain=build(plain))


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
    verification keeps an argmax. Every emitted token is the target's own keyed draw from its verify row, so
    drafting adds no drafter bias: a point-mass proposal survives with probability p(token), as under standard
    rejection. Verify-row logits are not bit-identical to the decode-row logits of an undrafted run (multi-row
    frames, other kernels and reduction orders), so a drafted reply can differ from it at a near-tie draw. A reply
    grammar first drops proposals no path can keep, then masks each retained row by its path. ``sampler``: a
    one-rank full-vocabulary ``DeviceSampler`` that draws every retained row at once under the same rule (a top-k-off
    policy); each row keeps ``sample_rows``' NaN/+inf and no-finite-score errors, raised only if the row is reached.
    """
    from tensorfold.cuda.device_sampling import drawn, eligible
    from tensorfold.cuda.sampling import sample_rows

    if len(logits) != len(proposed) + 1 or room <= 0:
        raise ValueError("invalid DSpark verification result geometry")
    tokens = [anchor, *proposed]
    rows = logits
    if constraint is not None:
        window = constraint.window(tokens, list(range(-1, len(proposed))))
        tokens = window.tokens
        rows = constraint.mask(logits[:len(tokens)], window) if window.rows else logits[:len(tokens)]
    if sampler is not None and eligible(sampling):
        n = len(tokens)
        choices = drawn(sampler.packet(rows[:n], [position + 1 + j for j in range(n)], [sampling] * n))
        return decide(choices, anchor, tokens[1:], room, eos)
    # only rows a surviving parent can reach are drawn
    choices = []
    for j in range(len(tokens)):
        choice = sample_rows(rows[j:j + 1], [position + 1 + j], sampling)[0]
        choices.append((choice, None))
        if j + 1 >= len(tokens) or choice != tokens[j + 1] or choice in eos or len(choices) >= room:
            break
    return decide(choices + [(None, None)] * (len(tokens) - len(choices)), anchor, tokens[1:], room, eos)


def decide_unmasked(constraint, choices, anchor, proposed, room, eos):
    """A lane whose grammar is idle at its anchor, chosen from unmasked rows. A token that can end idleness
    (``Constraint.triggers``) ends the round's choices as an end token does, so every reachable row is unconstrained
    (row 0 is, so a round always emits a token) and the row after a trigger waits for the next round, masked when the
    grammar then constrains it. A run-ahead round applies the same rule on the device
    (``FixedDraftDecoder._ends_table``)."""
    return decide(choices, anchor, proposed, room, (*eos, *constraint.triggers))


def decide_constrained(constraint, logits, choices, anchor, proposed, room, eos):
    """Read only reachable target choices in the reply grammar's current state."""
    from tensorfold.cuda.tp_rows import compact_packet, greedy_tokens

    window = constraint.window([anchor, *proposed], list(range(-1, len(proposed))))
    # A linear proposal chain can only lose a suffix. The target has already
    # evaluated all its rows, but only the retained prefix can be selected.
    width = len(window.tokens)
    if window.rows:
        rows = constraint.mask(logits[:width], window)
        choices = greedy_tokens(compact_packet(rows, 0).cpu().unsqueeze(0), width)
    return decide(choices[:width], anchor, window.tokens[1:], room, eos)
