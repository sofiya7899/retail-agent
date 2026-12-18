"""Scripted chat model shared by graph tests."""

import json
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool


def call(name: str, **args: Any) -> ToolCall:
    return ToolCall(name=name, args=args, id=uuid4().hex)


def request(*calls: ToolCall) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


class Scripted:
    def __init__(self, *steps: AIMessage | Exception) -> None:
        self.steps = iter(steps)
        self.inputs: list[list[AnyMessage]] = []

    def bind_tools(self, tools: list[BaseTool]) -> "Scripted":
        assert {tool.name for tool in tools} >= {
            "query_metrics", "analyze_retention", "explain_difference", "describe_dataset",
            "save_report", "list_reports", "request_report_deletion",
        }
        return self

    def invoke(self, messages: list[AnyMessage]) -> AIMessage:
        self.inputs.append(messages)
        step = next(self.steps)
        if isinstance(step, Exception):
            raise step
        return step

    def results(self) -> list[dict]:
        return [json.loads(msg.text) for msg in self.inputs[-1] if isinstance(msg, ToolMessage)]
