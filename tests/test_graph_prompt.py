from app.agent.loop import SYSTEM_PROMPT
from app.graph.prompt import build_system_prompt
from app.tools.registry import TOOLS


def test_github_rules_only_when_github_tools_are_loaded():
    without = build_system_prompt(TOOLS)
    with_github = build_system_prompt([*TOOLS, "github__search_repositories"])

    assert "GitHub" not in without
    assert with_github.startswith(without)
    assert "user:MariusDinsorean13 is:public" in with_github
    assert "Before writing a cover letter" in with_github


def test_v1_prompt_does_not_mention_github():
    assert "github" not in SYSTEM_PROMPT.lower()
