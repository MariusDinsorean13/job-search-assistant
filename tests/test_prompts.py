"""Prompt rules both agents rely on. They can't prove what the model does: the evals do that."""

from app.agent.loop import SYSTEM_PROMPT
from app.graph.prompt import build_system_prompt
from app.tools.registry import TOOLS


def flat(text: str) -> str:
    return " ".join(text.split())


def test_truthful_reporting_rule_reaches_v1_and_v2():
    for prompt in (SYSTEM_PROMPT, build_system_prompt(TOOLS)):
        assert "Report outcomes exactly as the tools returned them" in flat(prompt)
        assert "Never claim that something was saved, written or found after a tool error" in flat(
            prompt
        )


def test_saving_needs_a_request_in_prompt_and_tool_description():
    assert "Call save_job only if the user asked, in this conversation" in flat(SYSTEM_PROMPT)
    assert "do not save another job instead" in flat(SYSTEM_PROMPT)
    assert "Only for jobs the user explicitly asked to save" in flat(TOOLS["save_job"].description)
