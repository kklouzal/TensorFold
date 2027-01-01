"""Pages for replies that grow (rank 0, pure Python): how many pages of the shared pool a new request, a kept point or a
longer reply may take, so that no reply ever fails or waits for ever for pages.

A request is admitted with the pages of its prompt and of the first ``REPLY_STEP`` tokens of its reply, and gets the next
step when the reply nears their end (``Decoder._lengthen_replies``). Its claim, the prompt and the whole ``max_tokens``, is
only counted. Clients send a ``max_tokens`` that fills the window for replies of some hundred tokens; with every claim
taken at admission, ten such requests held the whole pool and the eleventh waited while most of it was never written.

The rule. Number the live requests by admission, oldest first. Request k holds h(k): its slot's pages and the snapshots of
the points kept on it. It may still need l(k): its claim less its slot's pages. F is what no live request holds: unused
pages and kept prompts, which are evicted on demand. At every moment

    (1)   l(k) <= F + h(1) + ... + h(k - 1)     for every k:

request k can finish once the older ones have, whatever the younger ones hold.

- A request that ends, by its last token or because its client left, moves h from the sum into F: (1) stays true.
- The oldest request takes its next step: l(1) <= F, so the pages are there. F and l(1) fall alike, and for the others
  h(1) grows by what F loses: (1) stays true. So the oldest request never waits for pages.
- Request i takes a step g. Nothing changes for k >= i, by the same sum. For k < i, F falls by g: the step is given if
  (1) still holds for them (``spare`` of the older ones with ``step`` 0). If not, the reply pauses.
- A new request, or a kept point's snapshot, takes n. It is given if (1) holds afterwards and each live request, the new
  one included, could still take its next step g(k) = min(step, l(k)), all of them together:

    (2)   n <= F + h(1) + ... + h(k - 1) - l(k) - g(k + 1) - g(k + 2) - ...     for every k.

What follows:

- No deadlock. In every round the oldest request reads its prompt or decodes, so it ends; then the next one is the oldest.
- No starvation of a paused reply. If i is paused, its g(i) breaks (1) for some k < i, so (2) is false for that k with any
  n: while a reply is paused, nobody is admitted. The live requests only become fewer, and i is the oldest at the latest
  when the older ones have ended.
- No starvation of a waiting request. The scheduler holds it first in line and admits nobody else before it. The live
  requests end; with none left F is the whole pool, and no claim is larger than that (``Decoder.admit``).
- Never stricter than taking the whole claim at admission: that needs n + (all l) <= F, from which (2) follows. A claim of
  at most prompt + ``REPLY_STEP`` is taken whole, as before.

A paused reply keeps its slot, pages and drafter state on the GPUs and goes on from there, so nothing is copied or computed
again. Moving it to host memory would free its pages for the others, but (1) already guarantees that they can finish without."""

REPLY_STEP = 16384          # tokens: 256 pages of a slot; one page-table upload (64 KB at most) a step


def spare(free: int, live, step: int) -> int:
    """The most that may be taken from ``free`` (F). ``live``: (l, h) of the requests whose finish it must not endanger,
    oldest first; ``step``: what each of them must still be able to take next. All in one unit (the ledger's bytes)."""
    later = sum(min(step, left) for left, _ in live)
    most = free
    for left, held in live:
        later -= min(step, left)
        most = min(most, free - left - later)
        free += held
    return most
