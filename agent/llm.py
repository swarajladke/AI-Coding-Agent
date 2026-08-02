"""LLM client construction and the shared tool-execution loop.

``run_tool_loop`` is the reusable ReAct primitive that both the explore and
edit nodes are built on. Keeping it here means the nodes stay declarative:
they supply a system prompt, a tool set, and a step budget.
"""

from __future__ import annotations

import re
from typing import Sequence, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from .config import Settings
from .console import dim, warn

TModel = TypeVar("TModel", bound=BaseModel)


def build_llm(settings: Settings) -> ChatOpenAI:
    """An OpenAI-compatible client pointed at OpenRouter."""
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=settings.temperature,
        max_tokens=4096,
        timeout=180,
        max_retries=3,
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "notes-coding-agent",
        },
    )


def run_tool_loop(
    llm: BaseChatModel,
    tools: Sequence[BaseTool],
    messages: list[BaseMessage],
    max_steps: int,
) -> list[BaseMessage]:
    """Drive a tool-calling conversation until the model stops calling tools.

    Returns the full message list, including tool results, so the caller can
    feed the accumulated evidence into a structured-output call.
    """
    registry = {tool.name: tool for tool in tools}
    bound = llm.bind_tools(list(tools))

    for step in range(max_steps):
        response = bound.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            return messages

        for i, call in enumerate(tool_calls):
            tool = registry.get(call["name"])
            tool_call_id = call.get("id") or f"call_{step}_{i}"
            if tool is None:
                result = f"ERROR: unknown tool {call['name']!r}"
            else:
                try:
                    result = tool.invoke(call["args"])
                except Exception as exc:  # pragma: no cover - defensive
                    result = f"ERROR: {type(exc).__name__}: {exc}"
            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call_id)
            )

        if step == max_steps - 1:
            warn(f"Step budget ({max_steps}) reached; moving on.")

    return messages


def structured(
    llm: BaseChatModel,
    schema: type[TModel],
    messages: list[BaseMessage],
) -> TModel:
    """Force the model into a validated Pydantic schema using a three-tier ladder:

    1. Native structured output
    2. json_mode WITH PydanticOutputParser format instructions
    3. Plain invoke + fenced-JSON extraction
    """
    # Tier 1: Native structured output
    try:
        res = llm.with_structured_output(schema).invoke(messages)
        if isinstance(res, schema):
            return res
        if isinstance(res, dict):
            return schema.model_validate(res)
    except Exception as exc1:
        print(dim(f"   (structured output Tier 1 retry: {type(exc1).__name__})"))

    # Tier 2: json_mode WITH format instructions
    try:
        parser = PydanticOutputParser(pydantic_object=schema)
        instructions = parser.get_format_instructions()
        messages_t2 = list(messages) + [HumanMessage(content=instructions)]
        res = llm.with_structured_output(schema, method="json_mode").invoke(messages_t2)
        if isinstance(res, schema):
            return res
        if isinstance(res, dict):
            return schema.model_validate(res)
    except Exception as exc2:
        print(dim(f"   (structured output Tier 2 retry: {type(exc2).__name__})"))

    # Tier 3: Plain invoke + fenced-JSON extraction
    parser = PydanticOutputParser(pydantic_object=schema)
    instructions = parser.get_format_instructions()
    messages_t3 = list(messages) + [HumanMessage(content=instructions)]
    raw_response = llm.invoke(messages_t3)
    text = raw_response.content if isinstance(raw_response.content, str) else str(raw_response.content)

    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        json_str = match.group(1)
    else:
        start_idx = text.find("{")
        end_idx = text.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = text[start_idx : end_idx + 1]
        else:
            json_str = text

    try:
        return schema.model_validate_json(json_str)
    except Exception as exc3:
        model_name = getattr(llm, "model_name", getattr(llm, "model", str(llm)))
        schema_name = schema.__name__
        snippet = text[:500]
        raise RuntimeError(
            f"Failed to parse structured output for schema '{schema_name}' "
            f"using model '{model_name}': {exc3}\n"
            f"Raw response (first 500 chars):\n{snippet}"
        ) from exc3


def last_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            if isinstance(content, str) and content.strip():
                return content
            elif isinstance(content, list):
                text_parts = [
                    item["text"] for item in content
                    if isinstance(item, dict) and item.get("type") == "text" and "text" in item
                ]
                text = "\n".join(text_parts).strip()
                if text:
                    return text
    return ""
