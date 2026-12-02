from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field tích lũy nhiều giá trị (ghép bằng LIST_SEPARATOR); các field còn lại: giá trị mới thay giá trị cũ.
LIST_FIELDS = {"response_style": 4, "interests": 8}
LIST_SEPARATOR = " | "

PROFILE_HEADER = "# User Profile"


# ---------------------------------------------------------------------------
# Token estimator
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ceil(số ký tự sau khi strip / 4); chuỗi rỗng → 0.

    Dùng chung cho cả hai agent, compact manager và benchmark để mọi con số cùng thang đo.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Profile markdown helpers
# ---------------------------------------------------------------------------

_LABEL_TO_KEY = {label: key for key, label in PROFILE_FIELDS.items()}
_PROFILE_LINE = re.compile(r"^- \*\*(.+?)\*\*: (.*)$")


def render_profile(facts: dict[str, str]) -> str:
    """Chuyển dict fact thành markdown `User.md` theo thứ tự `PROFILE_FIELDS`."""

    lines = [PROFILE_HEADER, ""]
    for key, label in PROFILE_FIELDS.items():
        value = facts.get(key, "").strip()
        if value:
            lines.append(f"- **{label}**: {value}")
    for key, value in facts.items():  # field ngoài schema (nếu có) vẫn được giữ
        if key not in PROFILE_FIELDS and value.strip():
            lines.append(f"- **{key}**: {value.strip()}")
    return "\n".join(lines) + "\n"


def parse_profile(text: str) -> dict[str, str]:
    """Đọc ngược markdown do `render_profile` tạo; dòng không đúng định dạng bị bỏ qua."""

    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = _PROFILE_LINE.match(line.strip())
        if match:
            label, value = match.group(1).strip(), match.group(2).strip()
            facts[_LABEL_TO_KEY.get(label, label)] = value
    return facts


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(LIST_SEPARATOR) if item.strip()]


def merge_facts(existing: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Gộp fact mới vào fact cũ.

    - Field đơn (tên, nơi ở, nghề, ...): giá trị mới thay hẳn giá trị cũ → correction có hiệu lực.
    - Field danh sách (style, interests): thêm mục mới, bỏ mục trùng, giữ N mục gần nhất.
    """

    merged = dict(existing)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        if key not in LIST_FIELDS:
            merged[key] = value
            continue
        items = _split_list(merged.get(key, ""))
        for new_item in _split_list(value):
            new_norm = new_item.casefold()
            # bỏ các mục cũ trùng hoặc bị mục mới bao trùm
            items = [old for old in items if old.casefold() not in new_norm]
            if not any(new_norm in old.casefold() for old in items):
                items.append(new_item)
        merged[key] = LIST_SEPARATOR.join(items[-LIST_FIELDS[key]:])
    return merged


# ---------------------------------------------------------------------------
# Persistent store
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"^[a-z0-9_-]+$")


@dataclass
class UserProfileStore:
    """Persistent storage cho `User.md`: mỗi user một file `<root_dir>/<slug>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def _slug(self, user_id: str) -> str:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if _SAFE_ID.match(user_id):
            return user_id
        # ID có ký tự lạ/hoa/dấu chấm/slash: thay bằng '_' rồi gắn hash của ID gốc để
        # (1) không thể thoát khỏi root_dir và (2) hai ID khác nhau không dùng chung file
        # (kể cả trên hệ thống file không phân biệt hoa thường như Windows).
        base = re.sub(r"[^a-z0-9_-]+", "_", user_id.casefold()).strip("_")[:40] or "user"
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]
        return f"{base}-{digest}"

    def path_for(self, user_id: str) -> Path:
        path = self.root_dir / self._slug(user_id) / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # ghi bytes để không bị đổi '\n' thành '\r\n' trên Windows (file_size phải ổn định)
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc dùng bởi AdvancedAgent ---

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Gộp `updates` vào hồ sơ; chỉ ghi file khi nội dung thực sự đổi. Trả về True nếu đã ghi."""

        if not updates:
            return False
        current = self.facts(user_id)
        merged = merge_facts(current, updates)
        if merged == current and self.path_for(user_id).exists():
            return False
        self.write_text(user_id, render_profile(merged))
        return True


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, offline)
# ---------------------------------------------------------------------------

_QUESTION_END = re.compile(r"(?:\bkhông|\bchưa|\bchứ|\bnhỉ|\bhả|\bà)\s*[?.!]*$", re.IGNORECASE)
_QUESTION_PHRASES = re.compile(
    r"\b(là gì|là ai|ở đâu|bao nhiêu|thế nào|như thế nào|phải không|có biết|nhớ lại xem|con gì|nghề gì|gì)\s*[?.!]*$"
    r"|\b(là gì|là ai|ở đâu|phải không|có biết|nhớ lại xem)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(r"^(nếu|giả sử|lỡ như|nhỡ)\b", re.IGNORECASE)

_CLAUSE_BOUNDARY = re.compile(r"[,;:()]|\b(?:chứ|nhưng|tuy nhiên|dù|mặc dù|song)\b", re.IGNORECASE)
_NEGATION = re.compile(
    r"\b(không còn|không phải|không sống|không ở|không làm|chẳng còn|đừng|trước đây|trước đó|"
    r"lúc đầu|ban đầu|từng|cũ|hồi trước)\b",
    re.IGNORECASE,
)
_RESIDENCE_CUE = re.compile(
    r"(?:\bở|\bsống tại|\bsang|\bchuyển đến|\bchuyển tới|\bchuyển về|\bnơi ở(?: hiện tại)?(?: của mình)? là)\s+$",
    re.IGNORECASE,
)
_TRAVEL_NOISE = re.compile(r"\b(họp|công tác|du lịch|đi chơi|ghé|bay ra|bay vào|thăm)\b", re.IGNORECASE)
_JOKE = re.compile(r"\b(đùa|giỡn|nói vui|chém gió)\b", re.IGNORECASE)
_AFFIRM_JOB = re.compile(r"(?:vẫn là|nghề(?: nghiệp)?(?: của mình| hiện tại)?(?: vẫn)? là|thật ra là)\s+$", re.IGNORECASE)

_NAME_PATTERNS = [
    re.compile(r"\b(?:mình|tôi|em)\s+tên\s+(?:là\s+)?(\w[\w ]*)", re.IGNORECASE),
    re.compile(r"\btên\s+(?:của\s+)?(?:mình|tôi|em)\s+là\s+(\w[\w ]*)", re.IGNORECASE),
    re.compile(r"(?:^|[:,]\s*)tên\s+(?:là\s+)?(\w[\w ]*)", re.IGNORECASE),
]
_JOB_TITLE = re.compile(
    r"\b([A-Za-z][\w+#-]*\s+(?:engineer|manager|developer|scientist|designer|analyst|researcher|architect))\b",
    re.IGNORECASE,
)
_STYLE_CUE = re.compile(r"\b(câu trả lời|trả lời|style|giải thích)\b", re.IGNORECASE)
_STYLE_WORD = re.compile(r"\b(ngắn|gọn|bullet|ví dụ|chi tiết|lan man|cấu trúc|so sánh|trade-off)\b", re.IGNORECASE)
_INTEREST_CUE = re.compile(r"\b(?:thích|quan tâm(?: nhiều)?(?: đến| tới)?|đam mê)\s+(.+)$", re.IGNORECASE)
_TECH_TERMS = re.compile(
    r"\b(python|ai|ml|mlops|llm|rag|agent|java|javascript|typescript|golang|rust|sql|docker|kubernetes|"
    r"devops|cloud|data|react|node|c\+\+|machine learning|deep learning|nlp|memory)\b",
    re.IGNORECASE,
)
_DRINK_PATTERNS = [
    re.compile(r"\bđồ uống\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+(.+)", re.IGNORECASE),
    re.compile(
        r"\b(?:mình|tôi|em)\s+(?:vẫn\s+|hay\s+|thường\s+|rất\s+)*(?:thích\s+)?uống\s+(.+?)"
        r"(?=\s+(?:như|nhưng|mỗi|hằng|hàng|vì|để|và)\b|[,.!;]|$)",
        re.IGNORECASE,
    ),
]
_FOOD_PATTERN = re.compile(
    r"\bmón(?:\s+ăn)?\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+(.+)", re.IGNORECASE
)
_PET_PATTERN = re.compile(r"\b(?:mình|tôi|em)\s+(?:có\s+)?nuôi\s+(?:một\s+|1\s+)?(?:bé\s+|con\s+)?(.+)", re.IGNORECASE)


def _is_question(sentence: str) -> bool:
    s = sentence.strip()
    return s.endswith("?") or bool(_QUESTION_END.search(s) and re.search(r"\bcó\b", s, re.IGNORECASE)) or bool(
        _QUESTION_PHRASES.search(s)
    )


def _clean_value(value: str) -> str:
    value = re.split(r"[.!?;]", value, maxsplit=1)[0]
    # chỉ bỏ trợ từ ở CUỐI cụm ("... nhé", "... nữa"), không cắt phần nội dung phía sau
    value = re.sub(r"(?:\s+(?:nhé|nha|nhá|nữa|đấy|ạ))+\s*$", "", value, flags=re.IGNORECASE)
    return normalize_text(value).strip(" ,:-")


def _clause_before(sentence: str, index: int) -> str:
    """Phần mệnh đề đứng trước vị trí `index` (tính từ dấu phẩy/'chứ'/'nhưng' gần nhất)."""

    prefix = sentence[:index]
    last = 0
    for match in _CLAUSE_BOUNDARY.finditer(prefix):
        last = match.end()
    return prefix[last:]


def _extract_name(sentence: str) -> str | None:
    for pattern in _NAME_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        words = []
        for word in match.group(1).split():
            if not word[0].isupper():
                break
            words.append(word)
            if len(words) == 4:
                break
        if words:
            return " ".join(words)
    return None


def _extract_location(sentence: str) -> str | None:
    if _HYPOTHETICAL.search(sentence):
        return None
    chosen = None
    for location, start in find_known_locations(sentence):
        clause = _clause_before(sentence, start)
        if not _RESIDENCE_CUE.search(clause):
            continue  # "Hà Nội chỉ là nơi đi họp", "nhắc Huế", "từ Huế sang ..." ...
        if _NEGATION.search(clause) or _TRAVEL_NOISE.search(clause):
            continue  # "không còn ở Đà Nẵng", "đi họp ở Hà Nội"
        chosen = location
    return chosen


def _extract_profession(sentence: str) -> str | None:
    if _HYPOTHETICAL.search(sentence):
        return None
    joke = bool(_JOKE.search(sentence))
    chosen = None
    for match in _JOB_TITLE.finditer(sentence):
        clause = _clause_before(sentence, match.start())
        if _NEGATION.search(clause):
            continue
        # câu có "đùa": chỉ nhận nghề được khẳng định rõ ("nghề của mình vẫn là ...")
        if joke and not _AFFIRM_JOB.search(clause):
            continue
        if _JOKE.search(sentence[match.end():match.end() + 25]):
            continue  # "Product manager chỉ là câu đùa"
        chosen = match.group(1)
    return chosen


def _extract_style(sentence: str) -> str | None:
    cue = _STYLE_CUE.search(sentence)
    # từ khoá style phải nằm gần cue (cùng cụm), tránh bắt nhầm câu dài nhắc "trả lời" ở chỗ khác
    if not cue or not _STYLE_WORD.search(sentence[cue.start():cue.end() + 50]):
        return None
    return _clean_value(sentence[cue.start():])


def _extract_interests(sentence: str) -> list[str]:
    match = _INTEREST_CUE.search(sentence)
    if not match or re.search(r"\bkhông\s+(?:thích|quan tâm)", sentence, re.IGNORECASE):
        return []
    items = re.split(r",|\bvà\b|\bhoặc\b", _clean_value(match.group(1)))
    return [normalize_text(item) for item in items if _TECH_TERMS.search(item)]


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định theo `PROFILE_FIELDS`.

    - Bỏ câu hỏi và câu giả định ("Nếu ...").
    - Nơi ở/nghề chỉ nhận khi có cue khẳng định và mệnh đề không chứa phủ định/đính chính cũ.
    - Nhiễu (nơi đi họp, câu đùa) bị loại; trong một message, fact xuất hiện sau thắng fact trước.
    """

    updates: dict[str, str] = {}
    styles: list[str] = []
    interests: list[str] = []
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        name = _extract_name(sentence)
        if name:
            updates["name"] = name
        location = _extract_location(sentence)
        if location:
            updates["location"] = location
        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = profession
        style = _extract_style(sentence)
        if style:
            styles.append(style)
        interests.extend(_extract_interests(sentence))
        for pattern in _DRINK_PATTERNS:
            match = pattern.search(sentence)
            if match and _clean_value(match.group(1)):
                updates["favorite_drink"] = _clean_value(match.group(1))
                break
        match = _FOOD_PATTERN.search(sentence)
        if match and _clean_value(match.group(1)):
            updates["favorite_food"] = _clean_value(match.group(1))
        match = _PET_PATTERN.search(sentence)
        if match and _clean_value(match.group(1)):
            updates["pet"] = _clean_value(match.group(1))
    if styles:
        updates["response_style"] = LIST_SEPARATOR.join(dict.fromkeys(styles))
    if interests:
        updates["interests"] = LIST_SEPARATOR.join(dict.fromkeys(interests))
    return updates


# ---------------------------------------------------------------------------
# Offline responder (dùng chung cho Baseline và Advanced: chỉ khác nguồn fact)
# ---------------------------------------------------------------------------

_FIELD_QUERIES: list[tuple[str, re.Pattern[str]]] = [
    ("name", re.compile(r"\b(tên|là ai)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(ở đâu|nơi ở|nơi \w+ (?:đang )?sống|sống ở|sống tại|đang sống|đang ở|còn ở)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(nghề|làm gì|công việc)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(style|kiểu trả lời|cách trả lời|trả lời như thế nào)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(quan tâm|sở thích|thích gì)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(đồ uống|uống gì)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(món ăn|món gì|ăn gì)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(nuôi|thú cưng)\b", re.IGNORECASE)),
]
_RECALL_REQUEST = re.compile(r"\b(nhắc lại|nhớ lại|tóm tắt|cho mình biết|kể lại)\b", re.IGNORECASE)
_SUMMARY_REQUEST = re.compile(r"\b(tóm tắt|là ai|về mình)\b", re.IGNORECASE)


def requested_fields(message: str) -> list[str]:
    """Các field mà message đang hỏi tới (rỗng nếu message không phải câu hỏi/yêu cầu nhắc lại)."""

    text = normalize_text(message)
    is_request = any(_is_question(s) for s in split_sentences(text)) or bool(_RECALL_REQUEST.search(text))
    if not is_request:
        return []
    fields = [key for key, pattern in _FIELD_QUERIES if pattern.search(text)]
    if not fields and _SUMMARY_REQUEST.search(text):
        fields = ["name", "profession", "interests"]
    return fields


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Sinh response offline xác định từ `facts` (không đọc dữ liệu benchmark/expected).

    - Câu hỏi về field đã biết → liệt kê đúng giá trị hiện tại (một giá trị duy nhất cho field đơn).
    - Field chưa biết → nói rõ là chưa có thông tin, không đoán.
    - Câu khẳng định → xác nhận ngắn.
    """

    fields = requested_fields(message)
    if not fields:
        return "Đã ghi nhận."
    known = [f"- {PROFILE_FIELDS[k]}: {facts[k]}" for k in fields if facts.get(k)]
    unknown = [PROFILE_FIELDS[k].lower() for k in fields if not facts.get(k)]
    lines = known[:]
    if unknown:
        lines.append(f"- Chưa có thông tin về: {', '.join(unknown)}.")
    return "\n".join(lines)


def facts_from_messages(messages: list[dict[str, str]]) -> dict[str, str]:
    """Gộp fact từ các message user theo thứ tự thời gian (message sau thắng message trước)."""

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "user":
            facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
    return facts


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_NOTE_CHARS = 60


def _note_for(message: dict[str, str]) -> str:
    sentences = split_sentences(message.get("content", ""))
    first = sentences[0] if sentences else ""
    if len(first) > _NOTE_CHARS:
        first = first[:_NOTE_CHARS].rstrip() + "…"
    return f"{message.get('role', 'user')}: {first}" if first else ""


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts = []
    if facts:
        fact_text = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items())
        parts.append(f"Facts: {fact_text}")
    if notes:
        parts.append("Earlier: " + " / ".join(notes))
    return "\n".join(parts)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: fact ổn định trích từ message user + ghi chú ngắn của tối đa `max_items` message cuối."""

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "user":
            facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
    notes = [note for note in (_note_for(m) for m in messages if m.get("role") == "user") if note]
    return _render_summary(facts, notes[-max_items:] if max_items > 0 else [])


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi (summary + messages) vượt `threshold_tokens`, chuyển phần cũ vào summary.
    - Summary kế thừa fact của summary trước (lưu ở `summary_facts`) nên không mất fact cũ.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "summary_facts": {},
                "summary_notes": [],
                "compactions": 0,
            }
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        total = estimate_tokens(thread["summary"])  # type: ignore[arg-type]
        return total + sum(estimate_tokens(m["content"]) for m in thread["messages"])  # type: ignore[union-attr]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})  # type: ignore[union-attr]
        if self.context_tokens(thread_id) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return  # không có lịch sử cũ để nén → không tăng counter
        old, recent = (messages[:-keep], messages[-keep:]) if keep else (messages, [])
        facts: dict[str, str] = thread["summary_facts"]  # type: ignore[assignment]
        for message in old:
            if message["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(message["content"]))
        notes: list[str] = thread["summary_notes"]  # type: ignore[assignment]
        notes = (notes + [n for n in (_note_for(m) for m in old if m["role"] == "user") if n])[-self.max_notes:]
        thread["summary_facts"] = facts
        thread["summary_notes"] = notes
        thread["summary"] = _render_summary(facts, notes)
        thread["messages"] = list(recent)
        thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
