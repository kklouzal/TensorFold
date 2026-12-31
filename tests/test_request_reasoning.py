import pytest

def test_glm_omitted_effort_stays_the_template_default_and_a_medium_default_is_high():
    jinja2 = pytest.importorskip("jinja2")
    from providerone.server.request_options import coerce_effort, effort_levels

    source = ("{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined "
              "and reasoning_effort in ['low', 'high'] else 'max' -%}{{ effective_reasoning_effort }}")
    levels = effort_levels(source)
    assert levels == frozenset({"low", "high", "max"})
    template = jinja2.Environment().from_string(source)
    assert template.render() == "max"
    assert template.render(reasoning_effort="medium") == "max"
    for effort in ("minimal", "low", "medium", "high", "xhigh", "max"):
        heard = coerce_effort(effort, levels)
        assert template.render(reasoning_effort=heard) == {"minimal": "low", "low": "low", "medium": "high",
                                                           "high": "high", "xhigh": "max", "max": "max"}[effort]


def test_glm_and_qwen_templates_hear_the_nearest_named_level():
    """GLM-5.3's effort line and Qwen3.8's effort line, the text in those checkpoints."""

    jinja2 = pytest.importorskip("jinja2")
    from providerone.server.request_options import coerce_effort, effort_levels, heard_effort

    glm = ("{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined "
           "and reasoning_effort in ['low', 'high'] else 'max' -%}{{ effective_reasoning_effort }}")
    qwen = ("{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}"
            "{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}"
            "{{- raise_exception('Unexpected reasoning effort') }}{%- endif -%}{{ resolved_reasoning_effort }}")
    glm_levels, qwen_levels = effort_levels(glm), effort_levels(qwen)
    assert glm_levels == frozenset({"low", "high", "max"})
    assert qwen_levels == frozenset({"low", "medium", "xhigh"})
    glm_template = jinja2.Environment().from_string(glm)
    qwen_template = jinja2.Environment().from_string(qwen)
    assert glm_template.render(reasoning_effort=coerce_effort("medium", glm_levels)) == "high"
    assert glm_template.render(reasoning_effort=coerce_effort("minimal", glm_levels)) == "low"
    assert glm_template.render(reasoning_effort=coerce_effort("xhigh", glm_levels)) == "max"
    assert glm_template.render(reasoning_effort=coerce_effort("max", glm_levels)) == "max"
    assert qwen_template.render(reasoning_effort=coerce_effort("high", qwen_levels)) == "xhigh"
    assert qwen_template.render(reasoning_effort=coerce_effort("max", qwen_levels)) == "xhigh"
    assert qwen_template.render(reasoning_effort=coerce_effort("minimal", qwen_levels)) == "low"
    assert qwen_template.render(reasoning_effort=coerce_effort("medium", qwen_levels)) == "medium"
    assert heard_effort(None, "medium", glm_levels) == "high"
    assert heard_effort(None, "high", qwen_levels) == "xhigh"
    assert heard_effort(None, "medium", qwen_levels) == "medium"


def test_nearest_named_effort_direct():
    from providerone.server.request_options import nearest_named_effort

    nearest = nearest_named_effort
    assert nearest("medium", frozenset({"xhigh", "low"})) == "low"      # non-tie, downward
    assert nearest("medium", frozenset({"minimal"})) == "minimal"       # the only named level
    assert nearest("medium", frozenset({"xhigh", "high"})) == "high"    # distance 2 vs 1
    assert nearest("medium", frozenset()) == "medium"                   # no named levels: as sent
    assert nearest("none", frozenset({"low", "high"})) == "none"        # none is not a level: as sent
    assert nearest("medium", frozenset({"low", "high"})) == "high"      # the GLM-5.3 tie: upward
    assert nearest("max", frozenset({"xhigh", "high"})) == "xhigh"
    assert nearest("max", frozenset({"low", "high"})) == "high"
    assert nearest("max", frozenset({"low", "high", "max"})) == "max"
