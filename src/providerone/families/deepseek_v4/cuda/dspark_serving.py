"""DSpark speculative serving: preparation of the verification owner and the per-lane acceptance decisions."""

import math
import os
import struct

import torch

from . import dspark_weights as dw


REJECTION_ENV = "PROVIDERONE_DS41_EXPERIMENT_DRAFT_REJECTION"


def block_rejection() -> bool:
    """Whether sampled drafts are verified by rejection sampling of a round's drafts together (default), or, with 0, by the
    target's keyed draw, which alone gives the undrafted reply of a seed. Every rank reads the same variable."""
    value = os.environ.get(REJECTION_ENV, "block")
    if value not in ("0", "block"):
        raise ValueError(f"{REJECTION_ENV} must be 0 or block")
    return value == "block"


RECORD_ENV = "PROVIDERONE_DS41_DRAFT_RECORD"


def record_every() -> int:
    """Of the frames with drafts tested by rejection, every how manieth is recorded (``ds41_reject.Recorder``; 0, the default:
    none). Every rank reads the same variable."""
    value = os.environ.get(RECORD_ENV, "0")
    if not (value.isascii() and value.isdecimal()) or int(value) > 1 << 20:
        raise ValueError(f"{RECORD_ENV} must be 0 or a number of frames, such as 8")
    if int(value) and not block_rejection():
        raise ValueError(f"{RECORD_ENV} records drafts that are tested by rejection: it needs {REJECTION_ENV}=block")
    return int(value)


SHARPEN_ENV, STEER_ENV = "PROVIDERONE_DS41_EXPERIMENT_DRAFT_SHARPEN", "PROVIDERONE_DS41_EXPERIMENT_DRAFT_STEER"
SHARPEN, STEER = 1.07, 4.0      # recorded on 21 hours of agent traffic (``draft_decisions.py``), one stream


def proposal_law() -> tuple[float, float]:
    """(factor on the inverse temperature, bonus on the staged copy's next token) of drafts that are tested by rejection,
    which follow any law the test knows (``ds41_draft_tokens``); (1, 0) is the drafter's own. The factor stays
    small so that the weights stay within FP64 at the least temperatures (``ds41_reject.LEAST_TEMPERATURE``). Every rank reads the same variables."""
    law = []
    for name, usual, low, high in ((SHARPEN_ENV, SHARPEN, 0.5, 1.25), (STEER_ENV, STEER, 0.0, 16.0)):
        try:
            value = float(os.environ.get(name, usual))
        except ValueError:
            value = math.nan
        if not low <= value <= high:
            raise ValueError(f"{name} must be a number from {low:g} to {high:g}")
        law.append(value)
    return law[0], law[1]


GRAMMAR_WORD = 6        # of the row words: the nucleus denominator's log2, which nothing reads of a row without a nucleus


def verify_words(s) -> list[int]:
    """Stream ``s``'s ``device_sampling`` row words for a verify vector. Those of a whole-vocabulary draw also say whether the
    reply has a grammar (``GRAMMAR_WORD``), so that every rank picks the same rule for its drafts (``rejects``)."""
    from providerone.cuda.device_sampling import row_words, whole_row

    words = row_words(s.sampling)
    if s.constraint is not None and whole_row(words):
        words[GRAMMAR_WORD] = 1
    return words


def rejects(words) -> int:
    """How a lane of these ``verify_words`` is verified by rejection (``ds41_reject.TOKEN``, ``BLOCK``; 0: it is not): a draw
    from the whole vocabulary (no top-p or min-p cut, whose draws come after the frame) at a temperature whose weights stay
    within FP64 (a block's from 0.2, else its drafts are tested one by one), and a reply without a grammar.
    A draft that starts a grammar has the frame's rows masked and decided by the keyed draw: were such a reply's other
    frames decided by rejection, the draft would choose its own rule, and the reply would no longer follow the target."""
    from providerone.cuda.device_sampling import lane_noise, whole_row
    from providerone.cuda.sm70.ds41_reject import BLOCK, LEAST_BLOCK_TEMPERATURE, LEAST_TEMPERATURE, TOKEN

    if not whole_row(words) or words[GRAMMAR_WORD]:
        return 0
    inverse = struct.unpack("<d", struct.pack("<q", lane_noise(words)[1]))[0]
    if not 0 < inverse <= 1 / LEAST_TEMPERATURE:
        return 0
    return TOKEN if inverse > 1 / LEAST_BLOCK_TEMPERATURE else BLOCK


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
    each prepared at the index classes of a vector (``graphs.verify_classes``). A width whose streams
    may draft past the head's block reads the owner's staged copies, and has a second shape at each class for vectors
    without any (``own_rows``)."""
    from .dspark_graph import FixedVerifyOwner, PostedDrafts, SpecShape, StagedCopies
    from .dspark_head import DSparkHead
    from .graphs import verify_classes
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
                      vocab_first=vocab_first, target_embed=target.embed)
    rows = max(depth for _, depth, _, _ in shapes) + 1
    spec = Speculation(target, max(MAX_ROWS, rows))
    copies = StagedCopies.empty(engine.slots, target.device) if rows > dw.BLOCK + 1 else None
    plain = tuple((bucket, depth, *own) for bucket, depth, tokens, menu in shapes
                  if (own := own_rows(bucket, depth, tokens, menu)) is not None)
    rejection = block_rejection()
    if rejection:       # the drafter's scores of a frame, which its verify launches read
        head.scores = torch.empty((max(bucket for bucket, *_ in shapes) * dw.BLOCK, dw.VOCAB // layout.world),
                                  dtype=torch.float32, device=target.device)
    recorder = None
    if every := record_every():
        from providerone.cuda.sm70.ds41_reject import Recorder

        recorder = Recorder(max(tokens for _, _, tokens, _ in shapes), engine.comm, engine.rank, target.device, every,
                            law=proposal_law())
    posted = PostedDrafts(target.device) if engine.rank == 0 and target.device.type == "cuda" else None
    build = lambda widths: tuple(
        SpecShape(engine, head, spec, bucket, depth, index_context, use_prepared_embedding=True, tokens=tokens,
                  menu=menu, copies=copies, posted=posted, rejection=rejection, recorder=recorder)
        for bucket, depth, tokens, menu in widths
        for index_context in verify_classes(engine.context))
    owner = FixedVerifyOwner(*build(shapes), copies=copies, plain=build(plain), recorder=recorder)
    # Experiment only: each variant's own shapes, at one index class of each of its widths.
    from . import ab
    from .engine import copy_depth, verify_shapes
    from .graphs import smallest_class

    def by_key(made):
        return {(s.bucket, s.index_context): s for s in made
                if s.index_context == smallest_class(owner.classes[s.bucket], ab.END)}

    ab.install(engine.target.device)
    for number, variant in enumerate(ab.VARIANTS[1:], 1):
        ab.choose(variant)
        table = verify_shapes(variant[len("rows:"):], copy_depth()) if variant.startswith("rows:") else shapes
        chosen = [shape for shape in table if shape[0] in ab.WIDTHS and shape[0] in owner.classes]
        own = tuple((bucket, depth, *rows) for bucket, depth, tokens, menu in chosen
                    if (rows := own_rows(bucket, depth, tokens, menu)) is not None)
        owner.alternates[number] = by_key(build(chosen)), by_key(build(own))
    ab.choose(ab.VARIANTS[0])
    return owner


def decide(choices, anchor, proposed, room, eos):
    from providerone.engine.draft_acceptance import accepted_prefix

    if len(choices) != len(proposed) + 1 or room <= 0:
        raise ValueError("invalid DSpark verification result geometry")

    def reachable():
        for token, error in choices:
            if error is not None:
                raise error
            yield token

    return accepted_prefix(reachable(), [anchor, *proposed], room, eos)


def decide_sampled(sampling, logits, anchor, proposed, position, room, eos, constraint=None):
    """Sampled verification coupled to serial decoding: every row draws the target's own keyed token.

    Row j (the anchor, then each proposal) samples position ``position + 1 + j`` with ``sample_rows``, the serial
    decoder's rule (seed, position and token keyed), and a proposal survives only its parent's draw, as greedy
    verification keeps an argmax. Every emitted token is the target's own keyed draw from its verify row, so
    drafting adds no drafter bias: a point-mass proposal survives with probability p(token), as under standard
    rejection. Verify-row logits are not bit-identical to the decode-row logits of an undrafted run (multi-row
    frames, other kernels and reduction orders), so a drafted reply can differ from it at a near-tie draw. A reply
    grammar first drops proposals no path can keep, then masks each retained row by its path.
    """
    from providerone.cuda.sampling import sample_rows

    if len(logits) != len(proposed) + 1 or room <= 0:
        raise ValueError("invalid DSpark verification result geometry")
    tokens = [anchor, *proposed]
    rows = logits
    if constraint is not None:
        window = constraint.window(tokens, list(range(-1, len(proposed))))
        tokens = window.tokens
        rows = constraint.mask(logits[:len(tokens)], window) if window.rows else logits[:len(tokens)]
    # only rows a surviving parent can reach are drawn
    choices = []
    for j in range(len(tokens)):
        choice = sample_rows(rows[j:j + 1], [position + 1 + j], sampling)[0]
        choices.append((choice, None))
        if j + 1 >= len(tokens) or choice != tokens[j + 1] or choice in eos or len(choices) >= room:
            break
    return decide(choices + [(None, None)] * (len(tokens) - len(choices)), anchor, tokens[1:], room, eos)
