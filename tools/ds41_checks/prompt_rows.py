"""Does the model still see every part of its prompt, however the prompt was processed?

  prompt_rows.py [--url URL] [--model NAME] [--cancel-after SECONDS]

The server leaves out prompt rows that no later step reads, resumes prompts from kept points and pauses one prompt for
another. A mistake there loses or misplaces a part of a prompt, and the reply can still look fluent. So each request
hides one code word (or one coloured image) at a known place in dull text and asks for it:

  cold       400 to 60,000 tokens, the word near the start, in the middle or near the end
  turns      a second turn that resumes at the end of the first, a long new message, and a fork at the same point
  images     an image early, late, and between two long texts
  cancelled  a 150,000-token prompt whose client goes away while it fills, then the same prompt again, twice
  together   14 prompts of mixed length and priority, sent 0.15 s apart beside a long reply

Run it after a change to prompt kernels, prompt rows, prefix reuse, images or scheduling. It took about a minute and a
half on eight V100s.

A pass means that all 49 answers held the hidden word or colour. It cannot show a small numerical error: use
forced_decode.py for that. It cannot show wrong drafter rows either, because drafts never change the text: use
draft_yield.py.

--cancel-after: the seconds until the client goes away (default 11). The prompt must still be filling then; a server
that fills 150,000 tokens faster fails the check "cancelled while it filled" and needs a smaller value.

Exit code: 0 passed, 1 a check failed, 2 the server could not be used.
"""

import random
import sys
import threading
import time
from typing import NamedTuple

if __package__:
    from . import client
else:
    import client

WORDS = ("harbor", "quartz", "maple", "lantern", "copper", "meadow", "violet", "anchor", "timber", "falcon", "marble",
         "cinder", "willow", "ember", "garnet", "pebble")
FILLER = ("The ledger lists parts by shelf. Shelf {} holds {} boxes of washers, and shelf {} holds {} rolls of tape. "
          "Nothing on these shelves is urgent. ")
FILLER_TOKENS = 37
QUESTION = "\n\nWhat is the code word given in the text above? Answer with that one word."
COLORS = {"red": (220, 20, 20), "green": (20, 170, 40), "blue": (20, 40, 220)}
TOGETHER = 14


class Answer(NamedTuple):
    text: str
    prompt_tokens: int
    cached_tokens: int | None
    seconds: float


def filler(tokens: int, seed: int) -> str:
    """About ``tokens`` tokens of dull text."""
    rng = random.Random(seed)
    return "".join(FILLER.format(*(rng.randint(1, 99) for _ in range(4))) for _ in range(tokens // FILLER_TOKENS))


def hidden(tokens: int, share: float, seed: int, kind: str = "code word") -> tuple[str, str]:
    """(about ``tokens`` tokens of dull text with a word at ``share`` of it, that word)."""
    word = random.Random(seed).choice(WORDS)
    before, after = filler(int(tokens * share), seed), filler(int(tokens * (1 - share)), seed + 1)
    return f"{before}\nThe {kind} is {word}. Remember it.\n{after}", word


class PromptRows:
    def __init__(self, server: client.Server, cancel_after: float):
        self.server, self.cancel_after, self.check = server, cancel_after, client.Checks()

    def ask(self, messages: list, max_tokens: int = 24, **options) -> Answer:
        began = time.time()
        reply = self.server.chat(messages, False, max_tokens=max_tokens, temperature=0, **options)
        usage = reply["usage"]
        return Answer(client.message(reply).get("content") or "", usage["prompt_tokens"],
                      (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), time.time() - began)

    def expect(self, name: str, word: str, answer: Answer):
        self.check(name, word in answer.text.lower(),
                   f"want {word!r} got {answer.text[:60]!r} prompt {answer.prompt_tokens} "
                   f"cached {answer.cached_tokens} {answer.seconds:.2f} s")

    def cold(self):
        seed = 100
        for tokens in (400, 1500, 2700, 6000, 9000, 20000, 60000):
            for share in (0.02, 0.5, 0.97):
                seed += 10
                text, word = hidden(tokens, share, seed)
                self.expect(f"cold {tokens} at {share}", word, self.ask([client.user(text + QUESTION)]))

    def turns(self):
        text, old = hidden(12000, 0.3, 900)
        first = [client.user(text + "\n\nReply with OK only.")]
        history = [*first, client.assistant(self.ask(first).text)]
        self.expect("turn: old word", old,
                    self.ask([*history, client.user("What is the code word? Answer with that one word.")]))
        for name, kind, tokens, share, seed in (("turn: new word", "second password", 7000, 0.6, 910),
                                                ("fork: another word", "third password", 3000, 0.1, 920)):
            text, word = hidden(tokens, share, seed, kind)
            self.expect(name, word, self.ask([
                *history, client.user(f"{text}\n\nWhat is the {kind}? Answer with that one word.")]))

    def images(self):
        question = "Which colour fills the image: red, green or blue? Answer with one word."
        for name, rgb in COLORS.items():
            image = client.png(rgb, 224)
            for before, after in ((500, 7000), (9000, 200), (9000, 9000)):
                self.expect(f"image {before}+{after}", name, self.ask([client.user([
                    {"type": "text", "text": filler(before, before)}, image,
                    {"type": "text", "text": filler(after, after + 1) + "\n\n" + question}])]))

    def cancelled(self):
        text, word = hidden(150000, 0.4, 950)
        messages = [client.user(text + QUESTION)]
        reply = client.Reply(self.server, messages, 24, "cancelled", "greedy", return_progress=False)
        time.sleep(self.cancel_after)
        self.check("cancelled while it filled", reply.ended is None and not reply.times,
                   reply.error or f"after {self.cancel_after} s; if the reply had begun, give a smaller --cancel-after")
        reply.cancel()
        time.sleep(1)
        self.expect("cancelled, sent again", word, self.ask(messages))
        self.expect("exact repeat", word, self.ask(messages))

    def together(self):
        answers, errors = {}, []

        def ask(i, messages, word, tokens, options):
            try:
                answers[i] = f"together {tokens}", word, self.ask(messages, **options)
            except client.CannotCheck as error:
                errors.append(f"together {tokens}: {error}")

        def tell():
            try:
                self.ask([client.user("Write a long story about a lighthouse.")], 900)
            except client.CannotCheck as error:
                errors.append(f"the long reply: {error}")

        jobs = []
        for i in range(TOGETHER):
            tokens = (3000, 9000, 30000, 700, 18000)[i % 5]
            text, word = hidden(tokens, (i % 7) / 7 + 0.05, 2000 + 10 * i)
            options = {"priority": "background"} if i % 3 == 0 else {}
            jobs.append(threading.Thread(target=ask, args=(i, [client.user(text + QUESTION)], word, tokens, options)))
        story = threading.Thread(target=tell)
        story.start()
        for job in jobs:
            job.start()
            time.sleep(0.15)
        for job in (*jobs, story):
            job.join()
        for i in sorted(answers):
            self.expect(*answers[i])
        self.check("every request together was answered", not errors and len(answers) == TOGETHER,
                   errors or f"{len(answers)} of {TOGETHER}")

    def run(self) -> int:
        self.cold()
        self.turns()
        self.images()
        self.cancelled()
        self.together()
        return self.check.finish()


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    client.add_server(parser)
    parser.add_argument("--cancel-after", type=float, default=11.0, metavar="SECONDS")
    return client.run(lambda args: PromptRows(client.Server(args.url, args.model), args.cancel_after).run(),
                      parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
