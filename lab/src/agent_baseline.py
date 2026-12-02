from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, facts_from_messages
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A — đối chứng chỉ có within-session memory.

    - Lịch sử lưu theo `thread_id` trên RAM, gửi lại TOÀN BỘ ở mỗi lượt (không compact).
    - Không có `User.md`: thread mới (kể cả cùng user) bắt đầu trắng.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Live mode là bonus, chưa triển khai: mọi lượt đều đi đường offline xác định.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) cùng số token của lượt này.

        `user_id` cố ý KHÔNG được dùng để tra lịch sử: Baseline chỉ nhớ theo thread.
        """

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Thứ tự: append user → đo prompt (toàn bộ lịch sử thread, gồm message hiện tại đúng một lần)
        → sinh response từ fact của chính thread → append assistant → cộng counter."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        # Chỉ dùng fact trích từ lịch sử của thread này (đúng phần đã tính vào prompt),
        # nên sang thread mới thì không còn gì để nhớ.
        facts = facts_from_messages(session.messages)
        response = answer_from_facts(message, facts)

        session.messages.append({"role": "assistant", "content": response})
        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        session.token_usage += turn_tokens
        return {
            "response": response,
            "mode": "offline",
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — chưa triển khai trong bài này.

        Hướng làm: `create_agent(build_chat_model(self.config.model), checkpointer=InMemorySaver())`.
        """

        raise NotImplementedError
