"""Shared pieces for all tools."""


class ToolError(Exception):
    """An expected, explainable tool failure (bad path, missing file, DB down...).

    The agent loop catches this and sends the message back to the model as the
    tool result, so the model can correct itself instead of the request crashing.
    """
