from __future__ import annotations

import dataclasses
import unicodedata
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập cho test: state nằm trong tmp_path, ngưỡng compact nhỏ để compact xảy ra sớm."""

    config = load_config(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return dataclasses.replace(config, state_dir=state_dir, compact_threshold_tokens=80, compact_keep_messages=2)


def ask(agent, user_id: str, thread_id: str, message: str) -> str:
    result = agent.reply(user_id, thread_id, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """CRUD thô của User.md + hồ sơ do Advanced ghi phản ánh đúng correction."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("chau") == "" and store.file_size("chau") == 0

    path = store.write_text("chau", "Cần Thơ, Cần Thơ")
    assert path == store.path_for("chau") and path.exists()
    assert store.edit_text("chau", "Cần Thơ", "Vũng Tàu") is True
    assert store.read_text("chau") == "Vũng Tàu, Cần Thơ"  # chỉ thay lần xuất hiện đầu
    assert store.edit_text("chau", "Hải Phòng", "x") is False
    assert store.read_text("chau") == "Vũng Tàu, Cần Thơ"  # edit thất bại không đổi file
    assert store.file_size("chau") == len("Vũng Tàu, Cần Thơ".encode("utf-8"))

    # Hai user khác nhau (kể cả chỉ khác hoa/thường) không dùng chung file; ID nguy hiểm không thoát root.
    store.write_text("Chau", "khác")
    assert store.path_for("Chau") != store.path_for("chau")
    assert store.read_text("chau") == "Vũng Tàu, Cần Thơ"
    for unsafe in ("../escape", "..\\escape", "/abs/path"):
        try:
            unsafe_path = store.path_for(unsafe)
        except ValueError:
            continue
        assert unsafe_path.resolve().is_relative_to(store.root_dir.resolve())

    # Hồ sơ do agent ghi: correction thay fact cũ, câu hỏi không ghi đè.
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    ask(agent, "chau", "t1", "Mình tên là Bảo Châu. Mình đang sống ở Cần Thơ.")
    size_after_first = agent.memory_file_size("chau")
    ask(agent, "chau", "t1", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Vũng Tàu.")
    ask(agent, "chau", "t1", "Mình có sống ở Cần Thơ không?")
    # fact mới đứng TRƯỚC fact cũ bị phủ định: bắt lỗi coi "còn" là ranh giới mệnh đề
    ask(agent, "chau", "t1", "Giờ mình đang ở Vũng Tàu chứ không còn ở Cần Thơ nữa.")
    profile = norm(agent.profile_store.read_text("chau"))
    assert size_after_first > 0
    assert "bảo châu" in profile and "vũng tàu" in profile and "cần thơ" not in profile


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài phải compact: giữ đúng recent, summary kế thừa fact cũ, counter tách theo thread."""

    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("long", "user", "Mình tên là Bảo Châu và mình làm data engineer.")
    texts = [f"Nhật ký pipeline số {i}: " + "dữ liệu streaming và kiểm thử. " * 8 for i in range(12)]
    for text in texts:
        manager.append("long", "user", text)

    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 2 and ctx["compactions"] == manager.compaction_count("long")
    assert ctx["messages"] == [{"role": "user", "content": t} for t in texts[-2:]]
    summary = norm(ctx["summary"])
    assert "bảo châu" in summary and "data engineer" in summary  # fact từ message đầu vẫn còn
    # summary phải ngắn hơn phần lịch sử nó thay thế
    replaced = ["Mình tên là Bảo Châu và mình làm data engineer.", *texts[:-2]]
    assert estimate_tokens(ctx["summary"]) < sum(estimate_tokens(t) for t in replaced)

    manager.append("short", "user", "Một tin ngắn.")
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["messages"] == [{"role": "user", "content": "Một tin ngắn."}]

    # Qua agent: cùng tên thread nhưng khác user không cộng lẫn lịch sử.
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    for text in texts:
        agent.reply("u1", "shared", text)
    agent.reply("u2", "shared", "Xin chào")
    assert agent.compaction_count("shared") > 0
    assert agent.compact_memory.context("u2\x1fshared")["messages"][0]["content"] == "Xin chào"


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới; Baseline chỉ nhớ trong thread; nhiễu không ghi đè."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline_state = tmp_path / "baseline_state"
    baseline_state.mkdir()
    baseline = BaselineAgent(dataclasses.replace(config, state_dir=baseline_state), force_offline=True)
    teach = [
        "Mình tên là Bảo Châu. Mình đang sống ở Cần Thơ và làm data engineer.",
        "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Vũng Tàu.",
        "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.",
        "Solution architect chỉ là câu đùa, nghề của mình vẫn là data engineer.",
    ]
    for message in teach:
        advanced.reply("chau", "learn", message)
        baseline.reply("chau", "learn", message)
    advanced.reply("khoa", "learn", "Mình tên là Minh Khoa. Mình ở Đà Lạt.")

    question = "Mình tên gì, hiện ở đâu và làm nghề gì?"
    restarted = AdvancedAgent(config, force_offline=True)  # instance mới, chỉ còn User.md trên đĩa
    answer = ask(restarted, "chau", "fresh", question)
    assert "bảo châu" in answer and "vũng tàu" in answer and "data engineer" in answer
    for stale in ("cần thơ", "hà nội", "solution architect", "minh khoa", "đà lạt"):
        assert stale not in answer

    assert "bảo châu" in ask(baseline, "chau", "learn", question)  # nhớ trong cùng thread
    fresh_baseline = ask(baseline, "chau", "fresh", question)
    assert "bảo châu" not in fresh_baseline and "vũng tàu" not in fresh_baseline
    assert baseline.memory_file_size("chau") == 0 and not list(baseline_state.rglob("User.md"))


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Trên thread dài, Advanced (profile + summary + recent) xử lý ít prompt hơn Baseline (toàn bộ lịch sử)."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    messages = [f"Báo cáo vận hành ngày {i}: " + "độ trễ, lỗi và chi phí của hệ thống. " * 10 for i in range(30)]

    prompts = []
    for message in messages:
        prompts.append(baseline.reply("ops", "long", message)["prompt_tokens"])
        advanced.reply("ops", "long", message)

    # Baseline gửi lại toàn bộ lịch sử: prompt từng lượt tăng dần và tổng ≥ tổng các message.
    assert prompts == sorted(prompts) and prompts[-1] > prompts[0]
    assert baseline.prompt_token_usage("long") == sum(prompts)
    assert baseline.prompt_token_usage("long") >= sum(estimate_tokens(m) for m in messages)

    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # Prompt load không thay đổi lượng hội thoại: hai agent cùng đếm token user bằng một estimator.
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0
