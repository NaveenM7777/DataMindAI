"""A scripted chat model for tests (no API key, no network)."""

from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def tool_call(name, args=None, call_id="call_1"):

    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": call_id}])


class ScriptedChatModel(BaseChatModel):
    """Returns the prepared replies one by one. Records what it was shown."""

    responses: List[Any]
    repeat_last: bool = False
    index: int = 0
    seen: List[Any] = []
    error: Optional[Any] = None

    @property
    def _llm_type(self):

        return "scripted"

    def bind_tools(self, tools, **kwargs):

        return self

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs):

        self.seen.append(list(messages))

        if self.error is not None:

            raise self.error

        if self.index < len(self.responses):

            reply = self.responses[self.index]

        elif self.repeat_last:

            reply = self.responses[-1]

        else:

            raise AssertionError("The scripted model ran out of replies")

        self.index += 1

        # fresh id per call so repeated tool calls do not clash
        if reply.tool_calls:

            reply = AIMessage(
                content=reply.content,
                tool_calls=[
                    {**call, "id": f"{call['id']}_{self.index}"} for call in reply.tool_calls
                ],
            )

        return ChatResult(generations=[ChatGeneration(message=reply)])
