"""Play 服务的账号 / 会话 / 聊天记录存储层（SQLite，标准库，无 torch / FastAPI 依赖）。

设计要点：

* **只做存储，不做 HTTP**：所有 ownership 校验（``user_id``）都在这一层完成，
  路由层不直接拼 SQL。这样 ``tests/`` 可以不启动模型、不启服务就测全部数据逻辑。
* **密码**：PBKDF2-HMAC-SHA256，200k 迭代 + 每用户 16 字节随机盐，存
  ``pbkdf2_sha256$<iters>$<salt_b64>$<hash_b64>``；比较用 ``hmac.compare_digest``。
* **会话**：给浏览器的 raw token 只出现一次；库里存 ``sha256(raw)``，所以即使
  DB 文件泄露也拿不到可用的 cookie。30 天 TTL，每次请求滑动续期。
* **聊天记录**：``messages.reply_ids`` 存助手回复的**原始 token id**（JSON），
  和前端/``play_v2`` 的多轮策略一致 —— 本词表里 ``<`` ``>`` ``/`` 是独立特殊
  token，``decode→encode`` 不是恒等，回灌 id 才能保证与训练切分一致。
* 单连接 + ``threading.RLock``：play 服务是单 worker、低流量的演示服务，
  这种写法最简单也够用；SQLite 用 WAL，读写不互相阻塞。

默认库文件：``<repo>/logs/play_accounts.db``（``logs/`` 已在 .gitignore 里）。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path

# --------------------------------------------------------------------------- 常量

PASSWORD_ITERS = 200_000
SESSION_TTL_S = 30 * 24 * 3600          # 30 天
MAX_USERNAME_CHARS = 24
MIN_USERNAME_CHARS = 3
MIN_PASSWORD_CHARS = 6
MAX_PASSWORD_CHARS = 72
MAX_TITLE_CHARS = 40
MAX_MESSAGE_CHARS = 8000
MAX_SYSTEM_CHARS = 1200
MAX_PREVIEW_CHARS = 60
MAX_CONVERSATIONS = 200

_USERNAME_RE = re.compile(r"^[\w.\-]{3,24}$", re.UNICODE)   # \w 含中文、字母、数字、下划线
# set_title 可写的状态；"pending" 只能由 mark_title_pending 设置（标题任务排队中）
_SET_TITLE_STATUSES = ("none", "done", "fallback", "failed")
_TURN_MARKERS = ("\n用户：", "\n助手：", "\n用户:", "\n助手:")

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL UNIQUE COLLATE NOCASE,
  password_hash TEXT NOT NULL,
  created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at REAL NOT NULL,
  expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);

CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  title TEXT,
  system TEXT,
  title_status TEXT NOT NULL DEFAULT 'none',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_user_updated ON conversations(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  reply_ids TEXT,
  meta TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, id);
"""

MAX_IMPORT_MESSAGES = 1000
MAX_META_CHARS = 4000
MAX_REPLY_IDS = 4096
MAX_TOKEN_ID = 10_000_000


class StoreError(Exception):
    """带机器可读 code 的业务错误；路由层据此映射 HTTP 状态码。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------- 密码

def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def hash_password(password: str) -> str:
    """PBKDF2-HMAC-SHA256 + 16 字节随机盐，返回自描述字符串。"""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_ITERS)
    return f"pbkdf2_sha256${PASSWORD_ITERS}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, iters_s, salt_s, hash_s = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        salt, want = _unb64(salt_s), _unb64(hash_s)
        got = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(got, want)
    except (ValueError, TypeError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# 登录时用户名不存在也要跑一遍同样的 PBKDF2，避免「未知用户秒回 / 密码错慢半拍」的
# 计时侧信道（模块导入时算一次，约几十毫秒；不参与真实账号）。
_TIMING_DUMMY_HASH = hash_password("timing-equalizer-not-a-real-password")


# --------------------------------------------------------------------------- 校验

def validate_username(username) -> str:
    if not isinstance(username, str):
        raise StoreError("invalid", "用户名格式不对")
    name = username.strip()
    if not (MIN_USERNAME_CHARS <= len(name) <= MAX_USERNAME_CHARS) or not _USERNAME_RE.match(name):
        raise StoreError(
            "invalid",
            "用户名需 3–24 位，只能包含中文、字母、数字、下划线、点和短横线",
        )
    return name


def validate_password(password) -> str:
    if not isinstance(password, str) or not (MIN_PASSWORD_CHARS <= len(password) <= MAX_PASSWORD_CHARS):
        raise StoreError("invalid", f"密码长度需 {MIN_PASSWORD_CHARS}–{MAX_PASSWORD_CHARS} 位")
    return password


def clean_title(title: str) -> str:
    """标题清洗：折叠换行/空白、去掉首尾空白、截断到 40 字符（空则返回 ""）。"""
    text = re.sub(r"\s+", " ", str(title or "")).strip()
    return text[:MAX_TITLE_CHARS]


def _now() -> float:
    return time.time()


def _encode_meta(meta: dict | None) -> str | None:
    """把逐轮参数/统计写成紧凑 JSON；非 dict、不可序列化或过大都丢弃（返回 None）。"""
    if not isinstance(meta, dict):
        return None
    try:
        text = json.dumps(meta, ensure_ascii=False, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return None
    return text if len(text) <= MAX_META_CHARS else None


def _encode_reply_ids(reply_ids) -> str | None:
    """把助手回复 token id 编码成 JSON；非法输入返回 None（不落库，历史里会被跳过）。"""
    if reply_ids is None:
        return None
    if not isinstance(reply_ids, (list, tuple)) or len(reply_ids) > MAX_REPLY_IDS:
        return None
    try:
        ids = [max(0, min(int(i), MAX_TOKEN_ID)) for i in reply_ids]
    except (TypeError, ValueError):
        return None
    return json.dumps(ids, separators=(",", ":"))


def _coerce_created_at(value) -> float:
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return _now()
    return ts if ts == ts and 0 < ts < 1e12 else _now()      # 过滤 NaN / 明显离谱的时间


# --------------------------------------------------------------------------- 存储

class PlayStore:
    """SQLite 存储：账号、会话（cookie token）、对话、消息。

    所有公开方法都加同一把 ``RLock``；内部只用参数化 SQL。
    ``user_id`` 必填的读取/写入方法对“不属于该用户”的对象一律返回 ``None``/``False``，
    不区分“不存在”，避免泄露别人的会话 id 是否存在。
    """

    def __init__(self, path: str | Path) -> None:
        self._path = str(Path(path).resolve())
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.executescript(SCHEMA)
            # 已有库（先跑过 v1 结构）补 meta 列；新库 executescript 里已包含该列。
            cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(messages)").fetchall()}
            if "meta" not in cols:
                self._conn.execute("ALTER TABLE messages ADD COLUMN meta TEXT")
            self._conn.commit()

    # -- 生命周期 ----------------------------------------------------------

    @property
    def path(self) -> str:
        return self._path

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    # -- 内部 helper -------------------------------------------------------

    @staticmethod
    def _user_dict(row: sqlite3.Row) -> dict:
        return {"id": int(row["id"]), "username": row["username"], "created_at": float(row["created_at"])}

    @staticmethod
    def _conv_dict(row: sqlite3.Row) -> dict:
        preview = row["preview"] if "preview" in row.keys() else None
        if preview is None:
            preview = ""
        preview = re.sub(r"\s+", " ", str(preview)).strip()[:MAX_PREVIEW_CHARS]
        return {
            "id": row["id"],
            "title": row["title"],
            "title_status": row["title_status"],
            "system": row["system"],
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "message_count": int(row["message_count"]) if "message_count" in row.keys() else 0,
            "preview": preview,
        }

    @staticmethod
    def _msg_dict(row: sqlite3.Row) -> dict:
        reply_ids = None
        if row["reply_ids"]:
            try:
                reply_ids = [int(i) for i in json.loads(row["reply_ids"])]
            except (ValueError, TypeError):
                reply_ids = None
        meta = None
        if row["meta"]:
            try:
                loaded = json.loads(row["meta"])
                meta = loaded if isinstance(loaded, dict) else None
            except (ValueError, TypeError):
                meta = None
        return {
            "id": int(row["id"]),
            "role": row["role"],
            "content": row["content"],
            "reply_ids": reply_ids,
            "meta": meta,
            "created_at": float(row["created_at"]),
        }

    def _owned_conversation(self, user_id: int, conv_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM conversations WHERE id = ? AND user_id = ?", (conv_id, user_id)
        ).fetchone()

    # -- 账号 --------------------------------------------------------------

    def register(self, username: str, password: str) -> dict:
        name = validate_username(username)
        validate_password(password)
        now = _now()
        with self._lock:
            try:
                with self._conn:
                    cur = self._conn.execute(
                        "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                        (name, hash_password(password), now),
                    )
            except sqlite3.IntegrityError:
                raise StoreError("exists", "用户名已被占用") from None
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._user_dict(row)

    def login(self, username: str, password: str) -> tuple[dict, str]:
        if not isinstance(username, str) or not isinstance(password, str):
            raise StoreError("bad_credentials", "用户名或密码不对")
        name = username.strip()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE username = ?", (name,)
            ).fetchone()
        if row is None:
            # 未知用户：仍然算一次 PBKDF2，抹平与「用户存在但密码错」的耗时差
            verify_password(password, _TIMING_DUMMY_HASH)
            raise StoreError("bad_credentials", "用户名或密码不对")
        if not verify_password(password, row["password_hash"]):
            # 统一报错，不区分“用户不存在/密码错”，避免用户名枚举
            raise StoreError("bad_credentials", "用户名或密码不对")
        token = secrets.token_urlsafe(32)
        now = _now()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (_hash_token(token), int(row["id"]), now, now + SESSION_TTL_S),
            )
        return self._user_dict(row), token

    def authenticate(self, token: str | None) -> dict | None:
        """校验 cookie token；有效则滑动续期并返回 user，否则 None。"""
        if not token or not isinstance(token, str):
            return None
        digest = _hash_token(token)
        now = _now()
        with self._lock:
            row = self._conn.execute(
                "SELECT s.expires_at, u.* FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ?",
                (digest,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) < now:
                with self._conn:
                    self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (digest,))
                return None
            with self._conn:
                self._conn.execute(
                    "UPDATE sessions SET expires_at = ? WHERE token_hash = ?", (now + SESSION_TTL_S, digest)
                )
        return self._user_dict(row)

    def logout(self, token: str | None) -> None:
        if not token or not isinstance(token, str):
            return
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))

    def count_users(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"])

    # -- 对话 --------------------------------------------------------------

    def create_conversation(self, user_id: int, system: str | None = None) -> dict:
        conv_id = "c_" + uuid.uuid4().hex
        now = _now()
        system = (str(system).strip()[:MAX_SYSTEM_CHARS] or None) if system else None
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversations (id, user_id, title, system, title_status, created_at, updated_at) "
                "VALUES (?, ?, NULL, ?, 'none', ?, ?)",
                (conv_id, int(user_id), system, now, now),
            )
            row = self._conn.execute(
                "SELECT c.*, 0 AS message_count, NULL AS preview FROM conversations c WHERE c.id = ?",
                (conv_id,),
            ).fetchone()
        return self._conv_dict(row)

    def list_conversations(self, user_id: int, limit: int = 50) -> list[dict]:
        try:
            n = int(limit) if limit is not None else 50
        except (TypeError, ValueError):
            n = 50
        limit = max(1, min(n, MAX_CONVERSATIONS))
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.*, "
                "  (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count, "
                "  (SELECT m2.content FROM messages m2 WHERE m2.conversation_id = c.id "
                "   ORDER BY m2.id DESC LIMIT 1) AS preview "
                "FROM conversations c WHERE c.user_id = ? "
                "ORDER BY c.updated_at DESC, c.created_at DESC LIMIT ?",
                (int(user_id), limit),
            ).fetchall()
        return [self._conv_dict(r) for r in rows]

    def get_conversation(self, user_id: int, conv_id: str) -> tuple[dict, list[dict]] | None:
        if not isinstance(conv_id, str) or not conv_id:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT c.*, "
                "  (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count, "
                "  (SELECT m2.content FROM messages m2 WHERE m2.conversation_id = c.id "
                "   ORDER BY m2.id DESC LIMIT 1) AS preview "
                "FROM conversations c WHERE c.id = ? AND c.user_id = ?",
                (conv_id, int(user_id)),
            ).fetchone()
            if row is None:
                return None
            msgs = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC", (conv_id,)
            ).fetchall()
        return self._conv_dict(row), [self._msg_dict(m) for m in msgs]

    def rename_conversation(self, user_id: int, conv_id: str, title: str) -> dict | None:
        """改名（用户手动改标题）；清洗后为空或对象不存在返回 None。"""
        text = clean_title(title)
        if not text:
            return None
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE conversations SET title = ?, title_status = 'done' WHERE id = ? AND user_id = ?",
                (text, conv_id, int(user_id)),
            )
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT c.*, "
                "  (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count, "
                "  (SELECT m2.content FROM messages m2 WHERE m2.conversation_id = c.id "
                "   ORDER BY m2.id DESC LIMIT 1) AS preview "
                "FROM conversations c WHERE c.id = ?",
                (conv_id,),
            ).fetchone()
        return self._conv_dict(row)

    def delete_conversation(self, user_id: int, conv_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?", (conv_id, int(user_id))
            )
        return cur.rowcount > 0

    def append_message(
        self,
        user_id: int,
        conv_id: str,
        role: str,
        content: str,
        reply_ids: list[int] | None = None,
        system: str | None = None,
        meta: dict | None = None,
    ) -> dict | None:
        if role not in ("user", "assistant"):
            raise StoreError("invalid", "消息角色只能是 user 或 assistant")
        if not isinstance(content, str):
            raise StoreError("invalid", "消息内容必须是字符串")
        if meta is not None and not isinstance(meta, dict):
            raise StoreError("invalid", "meta 必须是 JSON 对象")
        text = content[:MAX_MESSAGE_CHARS]
        ids_json = _encode_reply_ids(reply_ids) if role == "assistant" else None
        meta_json = _encode_meta(meta)
        now = _now()
        with self._lock, self._conn:
            if self._owned_conversation(int(user_id), conv_id) is None:
                return None
            cur = self._conn.execute(
                "INSERT INTO messages (conversation_id, role, content, reply_ids, meta, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (conv_id, role, text, ids_json, meta_json, now),
            )
            if system is not None:
                sys_text = str(system).strip()[:MAX_SYSTEM_CHARS] or None
                self._conn.execute(
                    "UPDATE conversations SET updated_at = ?, system = ? WHERE id = ?",
                    (now, sys_text, conv_id),
                )
            else:
                self._conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id)
                )
            row = self._conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._msg_dict(row)

    def import_conversation(
        self,
        user_id: int,
        title: str | None,
        system: str | None,
        messages: list[dict],
    ) -> tuple[dict, list[dict]]:
        """把导出的数据版对话记录恢复成一个**新**对话（属于 ``user_id``）。

        在一个事务里完成：标题/设定 + 全部消息（保留原始顺序、时间戳、``reply_ids``、``meta``）。
        非法输入抛 ``StoreError("invalid")``，不会写库。
        """
        if not isinstance(messages, list):
            raise StoreError("invalid", "对话记录必须是消息数组")
        if len(messages) > MAX_IMPORT_MESSAGES:
            raise StoreError("invalid", f"对话记录太长（最多 {MAX_IMPORT_MESSAGES} 条消息）")
        prepared: list[dict] = []
        for item in messages:
            if not isinstance(item, dict):
                raise StoreError("invalid", "每条消息必须是 JSON 对象")
            role = item.get("role")
            if role not in ("user", "assistant"):
                raise StoreError("invalid", "消息角色只能是 user 或 assistant")
            content = item.get("content")
            if not isinstance(content, str):
                raise StoreError("invalid", "消息内容必须是字符串")
            reply_ids_json = None
            raw_ids = item.get("reply_ids")
            if raw_ids is not None:
                # 契约：reply_ids 必须是 token id 数组（任意 role 出现都必须合法；
                # 只有助手消息会真正存下来，用户消息上的 reply_ids 被忽略）。
                if not isinstance(raw_ids, (list, tuple)):
                    raise StoreError("invalid", "reply_ids 必须是 token id 数组")
                if len(raw_ids) > MAX_REPLY_IDS:
                    raise StoreError("invalid", "reply_ids 太长")
                if not all(isinstance(i, int) and not isinstance(i, bool) for i in raw_ids):
                    raise StoreError("invalid", "reply_ids 必须是整数数组")
                ids = [max(0, min(i, MAX_TOKEN_ID)) for i in raw_ids]
                if role == "assistant":
                    reply_ids_json = json.dumps(ids, separators=(",", ":"))
            meta = item.get("meta")
            if meta is not None and not isinstance(meta, dict):
                raise StoreError("invalid", "meta 必须是 JSON 对象")
            prepared.append({
                "role": role,
                "content": content[:MAX_MESSAGE_CHARS],
                "reply_ids": reply_ids_json,
                "meta": _encode_meta(meta),
                "created_at": _coerce_created_at(item.get("created_at")),
            })

        conv_id = "c_" + uuid.uuid4().hex
        now = _now()
        title_text = clean_title(title) if title else None
        title_status = "done" if title_text else "none"
        system_text = (str(system).strip()[:MAX_SYSTEM_CHARS] or None) if system else None
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversations (id, user_id, title, system, title_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conv_id, int(user_id), title_text, system_text, title_status, now, now),
            )
            for msg in prepared:
                self._conn.execute(
                    "INSERT INTO messages (conversation_id, role, content, reply_ids, meta, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (conv_id, msg["role"], msg["content"], msg["reply_ids"], msg["meta"], msg["created_at"]),
                )
        got = self.get_conversation(int(user_id), conv_id)
        if got is None:                                            # 理论上不可能
            raise StoreError("not_found", "对话创建失败")
        return got

    def history_for(self, user_id: int, conv_id: str, max_turns: int = 8) -> list[tuple[str, list[int]]]:
        """取最近 ``max_turns`` 组完整问答，返回 ``[(user_text, reply_ids), ...]``（时间正序）。

        只回灌“有完整助手回复且带 token id”的轮次；没有 reply_ids 的助手消息（理论上
        不会出现，防御用）跳过。
        """
        max_turns = max(0, min(int(max_turns), 64))
        if max_turns == 0:
            return []
        with self._lock:
            if self._owned_conversation(int(user_id), conv_id) is None:
                return []
            rows = self._conn.execute(
                "SELECT role, content, reply_ids FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conv_id,),
            ).fetchall()
        pairs: list[tuple[str, list[int]]] = []
        pending_user: str | None = None
        for row in rows:
            if row["role"] == "user":
                pending_user = row["content"]
                continue
            if pending_user is None or not row["reply_ids"]:
                continue
            try:
                ids = [int(i) for i in json.loads(row["reply_ids"])]
            except (ValueError, TypeError):
                continue
            if not ids:
                continue
            pairs.append((pending_user, ids))
            pending_user = None
        return pairs[-max_turns:]

    def history_turns(self, user_id: int, conv_id: str, max_turns: int = 64) -> list[dict]:
        """取最近 ``max_turns`` 组完整问答（支持跨模型/按 token 预算动态截断），返回时间正序 dict 列表。

        每项结构：``{"user": str, "assistant": str, "reply_ids": list[int] | None, "model": str | None}``。
        即使旧消息没有 ``reply_ids`` 或来自不同词表的模型，仍保留 ``assistant`` 文本供目标模型重编码。
        """
        max_turns = max(0, min(int(max_turns), 128))
        if max_turns == 0:
            return []
        with self._lock:
            if self._owned_conversation(int(user_id), conv_id) is None:
                return []
            rows = self._conn.execute(
                "SELECT role, content, reply_ids, meta FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conv_id,),
            ).fetchall()
        turns: list[dict] = []
        pending_user: str | None = None
        for row in rows:
            if row["role"] == "user":
                pending_user = row["content"]
                continue
            if pending_user is None:
                continue
            ids = None
            if row["reply_ids"]:
                try:
                    parsed = [int(i) for i in json.loads(row["reply_ids"])]
                    if parsed:
                        ids = parsed
                except (ValueError, TypeError):
                    ids = None
            model_id = None
            if row["meta"]:
                try:
                    m = json.loads(row["meta"])
                    if isinstance(m, dict):
                        model_id = m.get("model_id") or m.get("model")
                except (ValueError, TypeError):
                    model_id = None
            assistant_text = str(row["content"] or "")
            if not ids and not assistant_text.strip():
                continue
            turns.append({
                "user": pending_user,
                "assistant": assistant_text,
                "reply_ids": ids,
                "model": model_id,
            })
            pending_user = None
        return turns[-max_turns:]

    # -- 标题 --------------------------------------------------------------

    def message_count(self, conv_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?", (conv_id,)
            ).fetchone()
        return int(row["n"])

    def set_title(self, conv_id: str, title: str | None, status: str = "done") -> bool:
        if status not in _SET_TITLE_STATUSES:
            raise StoreError("invalid", f"未知标题状态：{status}")
        text = clean_title(title) if title else None
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE conversations SET title = ?, title_status = ? WHERE id = ?",
                (text or None, status, conv_id),
            )
        return cur.rowcount > 0

    def mark_title_pending(self, conv_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE conversations SET title_status = 'pending' WHERE id = ?", (conv_id,)
            )
        return cur.rowcount > 0
