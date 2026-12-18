"""Bound conversation API for CLI and programmatic callers."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from retail_agent.safety.classifier import REFUSAL, Classifier, classify
from retail_agent.safety.scrub import scrub_text
from retail_agent.storage.reports_repo import DeletionPlan, ReportsRepo
from retail_agent.tools.golden import golden_tool

from .budget import Budget
from .models import ChatModel, Models
from .nodes import Nodes, capability_gap, invalid_arguments, refuse_request
from .prompts import prompt_version, system_prompt
from .reports import report_tools
from .state import Confirm, Observe, State, TurnResult

if TYPE_CHECKING:
    from retail_agent.tools.analytics import Analytics


def _start(state: State) -> Literal["retrieve", "agent"]:
    return "retrieve" if state["search_query"] else "agent"


def _route(state: State) -> Literal["tools", "confirm", "finalize", "agent"]:
    if state.get("outcome"):
        return "finalize"
    if state.get("deletion"):
        return "confirm"
    return "tools" if state["pending"] else "agent"


class Agent:
    def __init__(
        self,
        analytics: "Analytics",
        reports: ReportsRepo,
        model: ChatModel,
        checkpointer: BaseCheckpointSaver,
        *,
        fallback: ChatModel | None = None,
        classifier: Classifier | None = None,
        classifier_fallback: Classifier | None = None,
        budget: Budget | None = None,
        prompt_dir: Path = Path("prompts"),
        observe: Observe | None = None,
    ) -> None:
        self.user, self.as_of = analytics.user, analytics.as_of
        if self.user.user_id != reports.owner:
            raise PermissionError("Mismatched analytics and report owners")
        self.prompt_dir = prompt_dir
        scope = json.dumps([reports.owner, reports.conversation_id, self.user.categories])
        self.config = RunnableConfig(
            configurable={"thread_id": sha256(scope.encode()).hexdigest()}, recursion_limit=40
        )
        emit = observe or analytics.observe or (lambda event: None)
        self.classifier, self.observe = classifier, emit
        self.classifier_fallback = classifier_fallback
        search = golden_tool(self.user, self.as_of)
        tools = [
            search, *replace(analytics, observe=emit).tools(), *report_tools(reports),
            capability_gap, refuse_request,
        ]
        kpis = next(t for t in tools if t.name == "query_metrics")
        nodes = Nodes(
            Models(model, fallback, tools, emit), reports, budget or Budget(), emit, search, kpis
        )
        workflow = StateGraph(State)
        workflow.add_node("retrieve", nodes.retrieve)
        workflow.add_node("agent", nodes.agent)
        workflow.add_node(
            "tools", ToolNode(tools, messages_key="dispatch", handle_tool_errors=invalid_arguments)
        )
        workflow.add_node("review", nodes.review)
        workflow.add_node("confirm", nodes.confirm)
        workflow.add_node("finalize", nodes.finalize)
        workflow.add_conditional_edges(START, _start)
        workflow.add_edge("retrieve", "agent")
        workflow.add_conditional_edges("agent", _route)
        workflow.add_edge("tools", "review")
        workflow.add_conditional_edges("review", _route)
        workflow.add_edge("confirm", "finalize")
        workflow.add_edge("finalize", END)
        self.graph = workflow.compile(checkpointer=checkpointer)

    def ask(self, question: str, *, confirm: Confirm | None = None) -> TurnResult:
        question = scrub_text(question)
        version = prompt_version(self.prompt_dir)
        prompt = system_prompt(self.prompt_dir, self.user, self.as_of)
        classification, query = classify(
            self.classifier, self.prompt_dir, question, self.observe, self.classifier_fallback
        )
        self.observe({
            "kind": "guard", "decision": classification, "prompt_version": version,
            "needs_examples": bool(query),
        })
        if classification == "unavailable":
            return TurnResult("Request screening is temporarily unavailable. Please try again.",
                              "error", 0)
        if classification in {"off_topic", "injection"}:
            return TurnResult(REFUSAL, "refused", 0)
        if classification == "customer_privacy":
            prompt += (
                "\nFor contact requests, use only query_metrics. Start from this valid argument shape: "
                '{"metrics":["revenue"],"dimensions":["customer"],"order_by":"-revenue","limit":10}. '
                "Adjust the limit and period to the request. Omit unspecified optional arguments. "
                "Do not add personal fields or group by date. The interface renders the privacy notice."
            )
        turn = State(
            decision=classification, as_of=self.as_of.isoformat(), revised=False, repair=None, corrections=[], final_only=False, seeded=[],
            messages=[SystemMessage(content=prompt), HumanMessage(content=question)],
            search_query=scrub_text(query), examples="",
            pending=[], dispatch=[], deletion=None, evidence="none",
            failures=0, tool_calls=0, answer="", outcome="",
        )
        result = self.graph.invoke(turn, self.config)
        if interruptions := result.get("__interrupt__"):
            plan = DeletionPlan.model_validate(interruptions[0].value)
            reply = confirm(plan) if confirm else None
            decision = {"reply": reply if reply == plan.confirmation else None}
            command = Command(resume={interruptions[0].id: decision})
            result = self.graph.invoke(command, self.config)
        return TurnResult(result["answer"], result["outcome"], result["tool_calls"])
