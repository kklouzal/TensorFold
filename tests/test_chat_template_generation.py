"""Hugging Face's ``{% generation %}`` block (transformers' AssistantTracker) renders its body unchanged."""
import json

import pytest
from jinja2 import TemplateSyntaxError

from tensorfold.cuda.chat_template import ChatTemplate

SOURCE = ("{% for m in messages %}{% if m.role == 'assistant' %}{% generation %}<a>{{ m.content }}</a>"
          "{% endgeneration %}{% else %}<u>{{ m.content }}</u>{% endif %}{% endfor %}")


def template(directory, source):
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": source}))
    return ChatTemplate(directory)


def test_generation_block_renders_its_body(tmp_path):
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    marked = template(tmp_path, SOURCE).render(messages, tools=None, enable_thinking=False,
                                               add_generation_prompt=False)
    plain = tmp_path / "plain"
    plain.mkdir()
    unmarked = template(plain, SOURCE.replace("{% generation %}", "").replace("{% endgeneration %}", "")).render(
        messages, tools=None, enable_thinking=False, add_generation_prompt=False)
    assert str(marked) == str(unmarked) == "<u>hi</u><a>yo</a>"


def test_unterminated_generation_block_is_refused(tmp_path):
    with pytest.raises(TemplateSyntaxError):
        template(tmp_path, "{% generation %}{{ messages }}")
