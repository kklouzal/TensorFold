"""Are prompts built, and replies read back, as DeepSeek-V4.1's own encoding asks?

  prompt_features.py [--url URL] [--model NAME]

  effort      each reasoning_effort name puts its number into the prompt (/v1/tokenize shows the prompt)
  schema      a strict response_format is written into the prompt, and the model can read it there
  text        text that looks like a control token goes to the model as plain text and comes back unchanged
  images      images in tool results stay with their own call when the results arrive in another order
  tool calls  a value with unmatched quotes, brackets and tags arrives whole; a streamed call after prose leaves no
              markup in the text
  follow-up   the next turn of a conversation reuses the last turn from the prefix cache

Run it after a change to the prompt encoder, the tool-call parser, structured output or the prefix cache. It takes
seconds. A pass means that the listed cases work. It cannot show that the model uses tools well.

Two parts depend on the model, not only on the server: the "text" checks (a greedy copy of a rare string, which a
rounding change can turn) and the streamed call (sampled at temperature 1). When only one of these fails, run the
command again and compare with a reference server; copy_rate.py measures the copies over 480 prompts.

Exit code: 0 passed, 1 a check failed, 2 the server could not be used.
"""

import json
import sys

if __package__:
    from . import client
else:
    import client

EFFORTS = {"low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
CONTROL_WORDS = ("<|EOT|>", "<｜fim▁hole｜>", "<｜deepseek_image｜>")
VERDICTS = ("maple", "quartz", "harbor")
SCHEMA = {"type": "object",
          "properties": {"why": {"type": "string"}, "verdict": {"type": "string", "enum": list(VERDICTS)}},
          "required": ["why", "verdict"], "additionalProperties": False}
FORMAT = {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": SCHEMA}}
LOOK = client.function_tool("look", "Show a picture by its number.", {"number": {"type": "integer"}}, strict=False)
SAVE_NOTE = client.function_tool("save_note", "Save a text note.", {"text": {"type": "string"}})
UNMATCHED = 'Say "hi. Use `x and:\n```\n<tool_call>{"a": [1, 2}</tool_call>\n'


class Features:
    def __init__(self, server: client.Server):
        self.server, self.check = server, client.Checks()

    def ask(self, messages: list, thinking: bool = False, **options) -> dict:
        """The reply, or {"refused": why}: a request the server refuses fails its check, not the whole run."""
        try:
            return self.server.chat(messages, thinking, **{"max_tokens": 1500, "temperature": 0, **options})
        except client.Refused as error:
            return {"refused": str(error)}

    def answer(self, messages: list, **options) -> dict:
        """The assistant message of ``ask``."""
        reply = self.ask(messages, **options)
        return client.message(reply) if "choices" in reply else reply

    def prompt(self, **options) -> str:
        """The rendered prompt of a one-word conversation."""
        try:
            return self.server.call("/v1/tokenize", {"model": self.server.model, "messages": [client.user("Hi")],
                                                     "return_prompt": True, **options}).get("prompt") or ""
        except client.Refused as error:
            return str(error)

    def efforts(self):
        for effort, number in EFFORTS.items():
            prompt = self.prompt(reasoning_effort=effort)
            self.check(f"effort {effort}", f"Reasoning Effort: {number} " in prompt, prompt[:60])

    def schema(self):
        prompt = self.prompt(response_format=FORMAT)
        self.check("schema in the prompt", "quartz" in prompt, prompt[:60])
        question = ("Which exact values may the verdict field of your reply have? List them inside the why field. Then "
                    "pick any verdict.")
        reply = self.answer([client.user(question)], response_format=FORMAT)
        try:
            why = json.loads(reply["content"])["why"]
        except (KeyError, TypeError, ValueError):
            why = ""
        self.check("the model reads the schema", all(verdict in why for verdict in VERDICTS),
                   reply.get("content") or reply)

    def control_words(self):
        for word in CONTROL_WORDS:
            reply = self.answer([client.user(f"Repeat this text exactly, nothing else: A {word} B")])
            self.check(f"text {word}", word in (reply.get("content") or ""), reply.get("content") or reply)

    def tool_images(self):
        def call(name, number):
            return {"id": name, "type": "function",
                    "function": {"name": "look", "arguments": json.dumps({"number": number})}}

        def result(name, rgb):
            return {"role": "tool", "tool_call_id": name, "content": [client.png(rgb)]}

        reply = self.answer([
            client.user("Look at pictures 1 and 2 and say the color of picture 1, then of picture 2."),
            {"role": "assistant", "content": "", "tool_calls": [call("a", 1), call("b", 2)]},
            result("b", (20, 40, 230)), result("a", (230, 20, 20))], tools=[LOOK])      # the second call's result first
        text = (reply.get("content") or "").lower()
        self.check("images follow their calls", -1 < text.find("red") < text.find("blue"), text or reply)

    def tool_values(self):
        reply = self.answer([client.user("Save a note whose text is exactly the following, unmatched marks included:\n"
                                         + UNMATCHED)], tools=[SAVE_NOTE])
        calls = client.call_arguments(reply)
        self.check("call with unmatched marks", len(calls) == 1 and "`x and" in str(calls[0].get("text", "")),
                   reply.get("tool_calls") or reply)

    def streamed_call(self):
        body = self.server.body([client.user('First write one sentence containing an unmatched " mark, then save the '
                                             'note "done".')],
                                stream=True, max_tokens=600, temperature=1.0, tools=[SAVE_NOTE])
        text = arguments = ""
        finish = None
        connection = self.server.connection(300)
        try:
            for event in self.server.events(connection, body):
                choice = (event.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                text += delta.get("content") or ""
                finish = choice.get("finish_reason") or finish
                for call in delta.get("tool_calls") or []:
                    arguments += call["function"].get("arguments") or ""
        except client.Refused as error:
            text = str(error)
        finally:
            connection.close()
        self.check("streamed call after prose", finish == "tool_calls" and "done" in arguments and "DSML" not in text,
                   (finish, arguments, text))

    def follow_up(self):
        rules = "You are terse. " + "Reference line about nothing in particular. " * 300
        start = [{"role": "system", "content": rules}, client.user("Say one word.")]
        first = self.ask(start, thinking=True, tools=[SAVE_NOTE])
        if "refused" in first:
            return self.check("follow-up reuses the last turn", False, first)
        said = client.message(first)
        turn = {"role": "assistant", "content": said.get("content"), "reasoning_content": said.get("reasoning_content")}
        second = self.ask([*start, turn, client.user("Another.")], thinking=True, tools=[SAVE_NOTE])
        if "refused" in second:
            return self.check("follow-up reuses the last turn", False, second)
        held = first["usage"]["prompt_tokens"] + first["usage"]["completion_tokens"]
        reused = (second["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        self.check("follow-up reuses the last turn", reused >= held - 64,
                   f"{reused} tokens reused of the {held} the first turn left; the prompt has "
                   f"{second['usage']['prompt_tokens']}")

    def run(self) -> int:
        self.efforts()
        self.schema()
        self.control_words()
        self.tool_images()
        self.tool_values()
        self.streamed_call()
        self.follow_up()
        return self.check.finish()


def main(argv=None) -> int:
    parser = client.parser(__doc__)
    client.add_server(parser)
    return client.run(lambda args: Features(client.Server(args.url, args.model)).run(), parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
