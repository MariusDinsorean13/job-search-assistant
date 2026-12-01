"""Shared test fakes: a scripted Gemini client and tiny tools (offline, free)."""

from types import SimpleNamespace

from google.genai import types
from pydantic import BaseModel

from app.tools.base import ToolError
from app.tools.registry import Tool


class AddArgs(BaseModel):
    """Add two numbers."""

    a: int
    b: int


class BoomArgs(BaseModel):
    """Always fails."""


def boom(_: BoomArgs) -> str:
    raise ToolError("disk on fire")


def crash(_: BoomArgs) -> str:
    raise RuntimeError("bug")


FAKE_TOOLS = {
    "add": Tool("add", AddArgs, lambda args: args.a + args.b),
    "boom": Tool("boom", BoomArgs, boom),
    "crash": Tool("crash", BoomArgs, crash),
}


def call(name: str, **args) -> types.GenerateContentResponse:
    """A fake Gemini reply that asks for a tool call."""
    fn_call = types.FunctionCall(id=name, name=name, args=args)
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part(function_call=fn_call)])
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15
        ),
    )


def text(answer: str) -> types.GenerateContentResponse:
    """A fake Gemini reply with a final text answer."""
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(role="model", parts=[types.Part(text=answer)]))
        ]
    )


class FakeGemini:
    """Returns the scripted replies in order and records what it was sent.

    A scripted reply that is an Exception is raised instead (to simulate 429/503).
    """

    def __init__(self, *replies: types.GenerateContentResponse | Exception):
        self.replies = list(replies)
        self.sent: list[list[types.Content]] = []
        self.models_called: list[str] = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config):
        assert config.automatic_function_calling.disable is True
        self.sent.append(list(contents))
        self.models_called.append(model)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

