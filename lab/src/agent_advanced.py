from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B — ba lớp memory:

    1. within-session memory: recent messages của thread (trong `CompactMemoryManager`)
    2. persistent `User.md`: fact ổn định của từng user, đọc lại được sau khi tạo instance mới
    3. compact memory: lịch sử cũ của thread được nén thành summary khi vượt ngưỡng
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id → các key compact nội bộ (user_id, thread_id) đã dùng thread_id đó
        self._thread_keys: dict[str, list[str]] = {}

        # Live mode là bonus, chưa triển khai: mọi lượt đều đi đường offline xác định.
        self.langchain_agent = None

    # ------------------------------------------------------------------ public API

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) cùng số token của lượt này."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, []))

    # ------------------------------------------------------------------ internals

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        """Key compact nội bộ gồm cả user để hai user dùng trùng tên thread không lẫn lịch sử."""

        key = f"{user_id}\x1f{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._memory_key(user_id, thread_id)

        # 1–2. Trích fact ổn định và ghi vào User.md (correction thay fact cũ, câu hỏi/nhiễu bị bỏ).
        updates = extract_profile_updates(message)
        self.profile_store.upsert_facts(user_id, updates)

        # 3. Đưa message vào within-session memory; compact tự kích hoạt khi vượt ngưỡng.
        self.compact_memory.append(key, "user", message)

        # 4. Đo context thực sự dùng ở lượt này: profile + summary + recent (đã gồm message hiện tại).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, key)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        # 5. Sinh response từ hồ sơ bền vững.
        response = self._offline_response(user_id, key, message)

        # 6. Lưu câu trả lời vào thread và cộng token hội thoại (user + assistant, mỗi thứ một lần).
        self.compact_memory.append(key, "assistant", response)
        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response,
            "mode": "offline",
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
            "profile_updates": updates,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context của một lượt = User.md + summary + recent messages (message hiện tại nằm trong recent).

        `thread_id` ở đây là key compact nội bộ do `_memory_key` tạo.
        """

        context = self.compact_memory.context(thread_id)
        profile_tokens = estimate_tokens(self.profile_store.read_text(user_id))
        summary_tokens = estimate_tokens(str(context["summary"]))
        recent_tokens = sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        return profile_tokens + summary_tokens + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời từ fact trong User.md — nguồn đã được cập nhật correction mới nhất.

        Không đọc dữ liệu benchmark hay `expected_contains`; chỉ dùng hồ sơ của đúng `user_id`.
        """

        return answer_from_facts(message, self.profile_store.facts(user_id))

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — chưa triển khai trong bài này.

        Hướng làm: `build_chat_model(self.config.model)` + `InMemorySaver` + tool đọc/ghi User.md
        + dynamic prompt chèn profile + summarization middleware cho thread dài.
        """

        raise NotImplementedError
