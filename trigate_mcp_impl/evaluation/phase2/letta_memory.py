import os

from ai_memory_sdk import Memory as NativeMemory
from letta_client.types import MessageCreate as LettaMessageCreate
from letta_client import Letta

class Memory(NativeMemory):
    def __init__(self, subject_id=None):
        super().__init__(subject_id=subject_id)

        self.letta_client = Letta(
            base_url=os.environ["LETTA_BASE_URL"]
        )
    def _create_sleeptime_agent(self, name, tags):

        agent = self.letta_client.agents.create(
            name=name,
            model=os.environ["LETTA_MODEL_HANDLE"],
            agent_type="sleeptime_agent",
            initial_message_sequence=[],
            tags=list(dict.fromkeys(
                [*(tags or []), self._default_tag]
            ))
        )
        model=os.environ["LETTA_MODEL_HANDLE"],
        embedding="openai/text-embedding-3-small",
        return agent.id

    def learn_messages(
        self,
        messages: list[dict[str, str]],
        skip_vector_storage: bool = False
    ):

        subject_id = self._get_effective_subject(None)
        agent_id = self._ensure_subject(subject_id)

        # Preserve the original SDK's message format
        # without its incorrect type annotations.
        message_history = "\n".join(
            f"{msg['role']}: {msg['content']}"
            for msg in messages
        )

        formatted_content = (
            "<messages>"
            "The following message interactions have occured:\n"
            f"{message_history}"
            "</messages>"
        )

        # Construct a native Letta API message.
        request_message = LettaMessageCreate(
            role="user",
            content=formatted_content
        )

        # Use the supported synchronous endpoint.
        response = self.letta_client.agents.messages.create(
            agent_id=agent_id,
            messages=[request_message]
        )

        # Validate the agent's completion status.
        stop = getattr(response, "stop_reason", None)
        reason = getattr(stop, "stop_reason", stop)
        reason = getattr(reason, "value", reason)

        if reason is not None and reason not in {
            "end_turn",
            "no_tool_call",
            "tool_rule"
        }:
            raise RuntimeError(
                f"Letta stopped with reason: {reason}"
            )

        # Preserve native archival memory storage.
        if not skip_vector_storage:

            for message in messages:

                self.letta_client.agents.passages.create(
                    agent_id=agent_id,
                    text=message["content"],
                    tags=[
                        message["role"],
                        self._default_tag
                    ]
                )

        return response