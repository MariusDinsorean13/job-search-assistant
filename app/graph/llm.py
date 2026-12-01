"""The Gemini call used by the graph's agent node."""

from typing import Any

from google.genai import types


class GeminiCaller:
    """Calls Gemini and reports which model answered."""

    def __init__(self, client: Any, model: str):
        self.client = client
        self.model = model

    def generate(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> tuple[types.GenerateContentResponse, str]:
        response = self.client.models.generate_content(
            model=self.model, contents=contents, config=config
        )
        return response, self.model
