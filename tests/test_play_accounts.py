"""独立黑盒测试：play v3 账号 / 会话 / 历史存储 + HTTP API。

Contract: ``logs/play_v3_contract.md``（权威）。本文件只按契约写断言，不镜像实现细节。

覆盖：
* ``serve.play_store.PlayStore`` 存储层：注册/登录/鉴权/登出、重复与非法输入、
  token 只存哈希、会话滑动过期、会话 CRUD、消息预览/计数、history_for 配对与顺序、
  标题状态迁移、跨用户隔离、close 后重开持久化。全部用 ``tmp_path``。
* ``serve.retnet_play_server`` HTTP 层：TestClient 挂内层 app，用 ``tmp_path`` 的
  accounts DB；绝不触发真实模型（只打 401/404/400 早退路径）。

两组测试都允许在实现落地前 skip/fail：模块不存在时 skip（importorskip），
存在但行为不符契约时 fail —— 那正是要找的 bug。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ps = pytest.importorskip("serve.play_store")
PlayStore = ps.PlayStore
StoreError = ps.StoreError

PW = "secret123"


# --------------------------------------------------------------------------- helpers


def _new_store(tmp_path: Path, name: str = "accounts.db") -> PlayStore:
    return PlayStore(str(tmp_path / name))


def _register(store: PlayStore, username: str = "alice", password: str = PW) -> dict:
    return store.register(username, password)


def _login(store: PlayStore, username: str = "alice", password: str = PW) -> tuple[dict, str]:
    return store.login(username, password)


def _user_id(store: PlayStore, username: str = "alice", password: str = PW) -> int:
    try:
        user, _ = _login(store, username, password)
    except StoreError:
        user = _register(store, username, password)
    return user["id"]


def _db_rows(db_path: Path, sql: str, args: tuple = ()) -> list[dict]:
    """独立 sqlite3 连接（只读用；测试自己写 expire 除外）。"""
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]
    finally:
        conn.close()


def _db_exec(db_path: Path, sql: str, args: tuple = ()) -> None:
    conn = sqlite3.connect(str(db_path), timeout=10)
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _raw_sqlite_bytes(db_path: Path) -> bytes:
    """把 DB 主文件 + WAL 附属文件全读成 bytes（WAL 模式下新写入可能只在 -wal 里）。"""
    out = b""
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            out += p.read_bytes()
    return out


def _append_pair(store: PlayStore, user_id: int, conv_id: str, user_text: str,
                 reply_ids: list[int], reply_text: str = "回复") -> None:
    assert store.append_message(user_id, conv_id, "user", user_text) is not None
    assert store.append_message(user_id, conv_id, "assistant", reply_text,
                                reply_ids=reply_ids) is not None


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "accounts.db"


@pytest.fixture()
def store(db_path: Path):
    st = PlayStore(str(db_path))
    try:
        yield st
    finally:
        st.close()


# --------------------------------------------------------------------------- 注册 / 登录 / 会话


def test_register_returns_public_profile(store):
    user = store.register("alice", PW)
    assert isinstance(user, dict)
    assert set(user) == {"id", "username", "created_at"}, "user dict 不得包含密码/哈希字段"
    assert isinstance(user["id"], int) and user["id"] > 0
    assert user["username"] == "alice"
    assert isinstance(user["created_at"], float)
    # 公开形状里绝不能出现任何密码材料
    blob = json.dumps(user)
    assert "password" not in blob.lower() and "hash" not in blob.lower()


def test_register_trims_username(store):
    user = store.register("  bob  ", PW)
    assert user["username"] == "bob"


@pytest.mark.parametrize("second", ["alice", "ALICE", " alice "])
def test_register_duplicate_is_case_insensitive(store, second):
    store.register("Alice", PW)
    with pytest.raises(StoreError) as ei:
        store.register(second, PW)
    assert ei.value.code == "exists"


@pytest.mark.parametrize(
    "username",
    ["", "  ", "ab", "a" * 25, "bad name", "bad/name", "bad@name", "a\tb", "ab!"],
)
def test_register_invalid_username(store, username):
    with pytest.raises(StoreError) as ei:
        store.register(username, PW)
    assert ei.value.code == "invalid"
    assert store.count_users() == 0


def test_register_allows_cjk_and_dots_dashes(store):
    # 正则 ^[\w.\-]{3,24}$ 且 re.UNICODE：中文、点、横线合法
    for name in ["用户甲", "a.b-c", "张三_01"]:
        store.register(name, PW)
    assert store.count_users() == 3


@pytest.mark.parametrize("password", ["", "12345", "x" * 73])
def test_register_invalid_password(store, password):
    with pytest.raises(StoreError) as ei:
        store.register("alice", password)
    assert ei.value.code == "invalid"


def test_register_valid_boundary_lengths(store):
    store.register("abc", "123456")          # 用户名 3 / 密码 6
    store.register("a" * 24, "x" * 72)       # 用户名 24 / 密码 72
    assert store.count_users() == 2


def test_login_returns_user_and_raw_token(store):
    store.register("alice", PW)
    user, token = store.login("alice", PW)
    assert set(user) == {"id", "username", "created_at"}
    assert user["username"] == "alice"
    assert isinstance(token, str) and token
    # token_urlsafe(32) → 43 字符；留一点余量，但必须远长于低熵口令
    assert len(token) >= 40


def test_login_username_case_insensitive(store):
    # 列定义 username ... UNIQUE COLLATE NOCASE，登录必须同样大小写不敏感
    store.register("Alice", PW)
    user, token = store.login("alice", PW)
    assert user["username"] == "Alice"
    assert store.authenticate(token)["username"] == "Alice"


def test_login_unknown_user_and_wrong_password_same_error(store):
    store.register("alice", PW)
    errors = []
    for username, password in [("alice", "wrongpass"), ("nobody", PW)]:
        with pytest.raises(StoreError) as ei:
            store.login(username, password)
        errors.append(ei.value)
    assert [e.code for e in errors] == ["bad_credentials", "bad_credentials"]
    # 用户名不存在与密码错误必须不可区分（防枚举）—— 契约：same bad_credentials error
    assert errors[0].message == errors[1].message


def test_login_unknown_user_constant_time_and_no_side_effect(store):
    """F4 回归：未知用户也要跑一次 dummy PBKDF2（时序不可测，只测外部可观察语义）。"""
    store.register("alice", PW)
    for username, password in [("ghost", PW), ("alice", "definitely-wrong"),
                               ("another_ghost", "another-wrong")]:
        with pytest.raises(StoreError) as ei:
            store.login(username, password)
        err = ei.value
        assert err.code == "bad_credentials"
        assert err.message == "用户名或密码不对"
    # 失败登录不得创建用户 / 不得建 session
    assert store.count_users() == 1
    assert _db_rows(Path(store.path), "SELECT COUNT(*) AS n FROM sessions")[0]["n"] == 0


def test_authenticate(store):
    store.register("alice", PW)
    _, token = _login(store)
    user = store.authenticate(token)
    assert user is not None and user["username"] == "alice"
    assert store.authenticate(None) is None
    assert store.authenticate("") is None
    assert store.authenticate("not-a-real-token") is None


def test_session_stores_only_token_hash(db_path: Path, store):
    store.register("alice", PW)
    _, token = _login(store)
    sha = _sha256_hex(token)

    rows = _db_rows(db_path, "SELECT token_hash FROM sessions")
    assert len(rows) == 1
    assert rows[0]["token_hash"] == sha
    assert rows[0]["token_hash"] != token

    raw = _raw_sqlite_bytes(db_path)
    assert token.encode() not in raw, "明文 session token 不得出现在数据库文件（含 WAL）里"


def test_authenticate_slides_expiry(db_path: Path, store):
    store.register("alice", PW)
    _, token = _login(store)
    old = _db_rows(db_path, "SELECT expires_at FROM sessions WHERE token_hash=?",
                   (_sha256_hex(token),))[0]["expires_at"]
    assert old > time.time() + 29 * 86400, "TTL 应为 30 天"

    # 把过期时间压到 60 秒后，再鉴权一次；滑动后必须回到 ~30 天
    _db_exec(db_path, "UPDATE sessions SET expires_at=? WHERE token_hash=?",
             (time.time() + 60, _sha256_hex(token)))
    assert store.authenticate(token) is not None
    slid = _db_rows(db_path, "SELECT expires_at FROM sessions WHERE token_hash=?",
                    (_sha256_hex(token),))[0]["expires_at"]
    assert slid > time.time() + 29 * 86400


def test_authenticate_rejects_expired_session(db_path: Path, store):
    store.register("alice", PW)
    _, token = _login(store)
    _db_exec(db_path, "UPDATE sessions SET expires_at=? WHERE token_hash=?",
             (time.time() - 1, _sha256_hex(token)))
    assert store.authenticate(token) is None


def test_logout_invalidates_token(store):
    store.register("alice", PW)
    _, token = _login(store)
    assert store.authenticate(token) is not None
    store.logout(token)
    assert store.authenticate(token) is None
    store.logout(None)          # 幂等，不抛异常


def test_count_users(store):
    assert store.count_users() == 0
    store.register("alice", PW)
    store.register("bob", PW)
    assert store.count_users() == 2


def test_path_property(db_path: Path):
    st = PlayStore(str(db_path))
    try:
        assert isinstance(st.path, str)
        assert Path(st.path).exists()
    finally:
        st.close()


# --------------------------------------------------------------------------- 会话 CRUD


def test_create_conversation_shape(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    assert set(conv) >= {"id", "title", "title_status", "system", "created_at",
                         "updated_at", "message_count", "preview"}
    assert isinstance(conv["id"], str) and conv["id"].startswith("c_")
    assert conv["title"] is None
    assert conv["title_status"] == "none"
    assert conv["message_count"] == 0
    assert conv["preview"] == ""
    assert isinstance(conv["created_at"], float)
    assert isinstance(conv["updated_at"], float)


def test_create_conversation_with_system(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid, system="你用中文回答")
    assert conv["system"] == "你用中文回答"


def test_list_conversations_order_by_updated_desc(store):
    uid = _user_id(store)
    ids = []
    for _ in range(3):
        ids.append(store.create_conversation(uid)["id"])
        time.sleep(0.01)
    listed = [c["id"] for c in store.list_conversations(uid)]
    assert listed == ids[::-1], "updated_at DESC"

    # append_message 必须 bump updated_at → 最老的那条跳到第一
    store.append_message(uid, ids[0], "user", "hello")
    listed = [c["id"] for c in store.list_conversations(uid)]
    assert listed[0] == ids[0]


def test_list_conversations_limit_clamped(store):
    uid = _user_id(store)
    for _ in range(3):
        store.create_conversation(uid)
        time.sleep(0.01)
    assert len(store.list_conversations(uid, limit=1)) == 1
    assert len(store.list_conversations(uid, limit=0)) == 1, "limit 下限 clamp 到 1"
    assert len(store.list_conversations(uid, limit=500)) == 3
    assert len(store.list_conversations(uid, limit=2)) == 2


def test_get_conversation_returns_messages(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    got = store.get_conversation(uid, conv["id"])
    assert got is not None
    conv2, messages = got
    assert conv2["id"] == conv["id"]
    assert messages == []

    store.append_message(uid, conv["id"], "user", "你好")
    store.append_message(uid, conv["id"], "assistant", "你好呀", reply_ids=[7, 8])
    conv3, messages = store.get_conversation(uid, conv["id"])
    assert conv3["message_count"] == 2
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "你好"
    assert messages[0]["reply_ids"] is None
    assert messages[1]["reply_ids"] == [7, 8]
    assert set(messages[1]) == {"id", "role", "content", "reply_ids", "meta", "created_at"}
    assert messages[0]["meta"] is None and messages[1]["meta"] is None


def test_conversation_ownership_isolation(store):
    alice = _user_id(store, "alice")
    store.register("bob", PW)
    bob = _user_id(store, "bob")
    conv = store.create_conversation(alice)
    _append_pair(store, alice, conv["id"], "机密问题", [1, 2])

    assert store.list_conversations(bob) == []
    assert store.get_conversation(bob, conv["id"]) is None
    assert store.rename_conversation(bob, conv["id"], "偷来的标题") is None
    assert store.delete_conversation(bob, conv["id"]) is False
    assert store.append_message(bob, conv["id"], "user", "注入") is None
    assert store.history_for(bob, conv["id"]) == []

    # 跨用户失败后原数据不能被动过
    assert store.get_conversation(alice, conv["id"])[0]["title"] is None
    assert store.message_count(conv["id"]) == 2


def test_rename_conversation(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    got = store.rename_conversation(uid, conv["id"], "  新\n标题  ")
    assert got is not None
    assert got["title"] == "新 标题"          # trim + 换行折叠成空格
    assert store.get_conversation(uid, conv["id"])[0]["title"] == "新 标题"
    assert store.rename_conversation(uid, "c_missing", "x") is None


def test_delete_conversation(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    _append_pair(store, uid, conv["id"], "hi", [1])
    assert store.delete_conversation(uid, conv["id"]) is True
    assert store.get_conversation(uid, conv["id"]) is None
    assert store.delete_conversation(uid, conv["id"]) is False


# --------------------------------------------------------------------------- 消息 / 历史 / 预览


def test_message_count_and_preview(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    store.append_message(uid, conv["id"], "user", "第一行\n第二行")
    listed = store.list_conversations(uid)[0]
    assert listed["message_count"] == 1
    assert listed["preview"] == "第一行 第二行", "换行→空格"

    store.append_message(uid, conv["id"], "assistant", "最后一条", reply_ids=[])
    listed = store.list_conversations(uid)[0]
    assert listed["message_count"] == 2
    assert listed["preview"] == "最后一条", "preview = 最后一条消息"


def test_preview_truncated_to_60_chars(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    long = "一二三四五六七八九十" * 10      # 100 字
    store.append_message(uid, conv["id"], "user", long)
    preview = store.list_conversations(uid)[0]["preview"]
    assert preview == long[:60]
    assert len(preview) == 60


def test_append_message_content_truncated_to_8000(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    store.append_message(uid, conv["id"], "user", "x" * 9000)
    msg = store.get_conversation(uid, conv["id"])[1][0]
    assert len(msg["content"]) == 8000


@pytest.mark.parametrize("role", ["system", "tool", "", "USER", "assistant "])
def test_append_message_invalid_role(store, role):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    with pytest.raises(StoreError) as ei:
        store.append_message(uid, conv["id"], role, "x")
    assert ei.value.code == "invalid"


def test_append_message_stores_system(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    store.append_message(uid, conv["id"], "user", "hi", system="  简洁回答  ")
    got = store.get_conversation(uid, conv["id"])[0]
    assert got["system"] == "简洁回答"
    # system=None 不覆盖已存值
    store.append_message(uid, conv["id"], "assistant", "ok", reply_ids=[1], system=None)
    assert store.get_conversation(uid, conv["id"])[0]["system"] == "简洁回答"


def test_append_message_system_trimmed_and_clamped(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    store.append_message(uid, conv["id"], "user", "hi", system="设" * 1300)
    assert len(store.get_conversation(uid, conv["id"])[0]["system"]) == 1200


# --------------------------------------------------------------------------- 每轮 meta


def test_append_message_meta_roundtrip(db_path: Path, store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    meta = {"system": "简洁作答", "context": 2048,
            "params": {"temperature": 0.7, "top_p": 0.9, "top_k": 40}}
    msg = store.append_message(uid, conv["id"], "assistant", "hi", reply_ids=[1, 2],
                               meta=meta)
    assert msg is not None and msg["meta"] == meta
    got = store.get_conversation(uid, conv["id"])[1][0]
    assert got["meta"] == meta
    # DB 里 meta 是 JSON 文本，不是 Python repr
    row = _db_rows(db_path, "SELECT meta FROM messages ORDER BY id DESC LIMIT 1")[0]
    assert json.loads(row["meta"]) == meta


def test_append_message_meta_size_invariant(db_path: Path, store):
    """契约：meta 序列化后 ≤4000 字符 —— 超限只能被拒绝或夹紧，不能原样入库。"""
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    huge = {"blob": "x" * 5000}
    try:
        msg = store.append_message(uid, conv["id"], "assistant", "hi",
                                   reply_ids=[1], meta=huge)
    except StoreError as exc:
        assert exc.code == "invalid"
        return
    assert msg is not None
    stored = store.get_conversation(uid, conv["id"])[1][0]
    serialized = json.dumps(stored["meta"], ensure_ascii=False)
    assert stored["meta"] is None or len(serialized) <= 4000


def test_append_message_non_dict_meta_safe(db_path: Path, store):
    """append 的 meta 契约只写「dict 存 JSON」；非 dict 至少不能被原样写入。"""
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    try:
        msg = store.append_message(uid, conv["id"], "assistant", "hi",
                                   reply_ids=[1], meta=["not", "a", "dict"])
    except StoreError as exc:
        assert exc.code == "invalid"
        return
    assert msg is None or msg["meta"] is None
    stored = store.get_conversation(uid, conv["id"])[1][0]
    assert stored["meta"] is None


# --------------------------------------------------------------------------- 导入 (import_conversation)


def _export_messages(messages: list[dict]) -> list[dict]:
    """把 store 的 message dict 转成导出数据格式的消息列表（客户端就是这么建的）。"""
    out = []
    for m in messages:
        item = {"role": m["role"], "content": m["content"],
                "created_at": m["created_at"]}
        if m["role"] == "assistant":
            item["reply_ids"] = m["reply_ids"]
        if m["meta"] is not None:
            item["meta"] = m["meta"]
        out.append(item)
    return out


def _assert_imported_equal(src: tuple[dict, list[dict]], new: tuple[dict, list[dict]],
                           uid: int) -> None:
    src_conv, src_msgs = src
    new_conv, new_msgs = new
    assert new_conv["id"] != src_conv["id"], "导入必须创建新会话"
    assert new_conv["title"] == src_conv["title"]
    assert new_conv["title_status"] == "done"
    assert new_conv["system"] == src_conv["system"]
    assert new_conv["message_count"] == len(src_msgs)
    assert [(m["role"], m["content"]) for m in new_msgs] == \
           [(m["role"], m["content"]) for m in src_msgs]
    for a, b in zip(src_msgs, new_msgs):
        assert b["reply_ids"] == a["reply_ids"]
        assert b["meta"] == a["meta"]
        assert b["created_at"] == pytest.approx(a["created_at"], abs=1e-6)
    # 预览 = 最后一条消息
    assert new_conv["preview"] == src_conv["preview"]


def test_import_conversation_round_trip(store):
    uid = _user_id(store)
    src = store.create_conversation(uid, system="你是一个简洁的助手")
    src_id = src["id"]
    store.append_message(uid, src_id, "user", "帮我写个快速排序",
                         system="你是一个简洁的助手",
                         meta={"system": "你是一个简洁的助手", "context": 2048})
    store.append_message(uid, src_id, "assistant", "好的，这是实现……",
                         reply_ids=[101, 102, 103],
                         meta={"model": "chat_main_v211_replay", "context": 2048,
                               "stop_reason": "turn", "gen_tokens": 3})
    store.append_message(uid, src_id, "user", "谢谢")
    store.append_message(uid, src_id, "assistant", "不客气", reply_ids=[201],
                         meta={"stop_reason": "eos", "gen_tokens": 1})
    store.set_title(src_id, "快速排序实现")
    source = store.get_conversation(uid, src_id)
    msgs = _export_messages(source[1])

    conv, messages = store.import_conversation(uid, "快速排序实现",
                                               "你是一个简洁的助手", msgs)
    _assert_imported_equal(source, (conv, messages), uid)
    # 独立再读一次
    got = store.get_conversation(uid, conv["id"])
    _assert_imported_equal(source, got, uid)
    # 原会话不受影响
    assert store.get_conversation(uid, src_id)[1] == source[1]


def test_import_conversation_without_title_and_system(store):
    uid = _user_id(store)
    conv, messages = store.import_conversation(
        uid, None, None,
        [{"role": "user", "content": "hi", "created_at": 1762900000.0},
         {"role": "assistant", "content": "hello", "reply_ids": [5],
          "created_at": 1762900001.0}])
    assert conv["title"] is None
    assert conv["title_status"] == "none"
    assert conv["system"] is None
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["reply_ids"] == [5]


def test_import_conversation_clamps_title_and_system(store):
    uid = _user_id(store)
    conv, _ = store.import_conversation(
        uid, "  超长标题\n" + "长" * 60, "设" * 1300,
        [{"role": "user", "content": "hi", "created_at": 1.0}])
    assert conv["title"] is not None and len(conv["title"]) <= 40
    assert "\n" not in conv["title"]
    assert conv["title_status"] == "done"
    assert len(conv["system"]) == 1200


def test_import_conversation_order_preserved(store):
    uid = _user_id(store)
    msgs = [{"role": "user", "content": f"u{i}", "created_at": 1000.0 + i}
            for i in range(6)]
    conv, stored = store.import_conversation(uid, None, None, msgs)
    assert [m["content"] for m in stored] == [f"u{i}" for i in range(6)]
    assert [m["created_at"] for m in stored] == [1000.0 + i for i in range(6)]


@pytest.mark.parametrize("hostile", [
    {"role": "system", "content": "x"},                       # 非法 role
    {"role": "user"},                                          # 缺 content
    {"content": "x"},                                          # 缺 role
    {"role": "user", "content": 123},                          # content 非 str
    {"role": "assistant", "content": "x", "reply_ids": "1,2,3"},  # reply_ids 非 list
    {"role": "assistant", "content": "x", "reply_ids": ["a"]},    # 非 int
    {"role": "assistant", "content": "x", "reply_ids": [1, "2"]},
    {"role": "assistant", "content": "x", "meta": ["not", "dict"]},  # meta 非 dict
    {"role": "user", "content": "x", "meta": "not-a-dict"},
    "not-a-dict",                                              # message 本身非 dict
    42,
    None,
])
def test_import_conversation_hostile_items_raise_invalid(store, hostile):
    """裁定（Lead）：恶意 message item → StoreError(code="invalid")，不能静默吞。"""
    uid = _user_id(store)
    with pytest.raises(StoreError) as ei:
        store.import_conversation(uid, None, None, [hostile])
    assert ei.value.code == "invalid"


@pytest.mark.parametrize("bad_messages", [None, "nope", 42, {"role": "user"}, {"a": 1}])
def test_import_conversation_messages_must_be_list(store, bad_messages):
    uid = _user_id(store)
    with pytest.raises(StoreError) as ei:
        store.import_conversation(uid, None, None, bad_messages)
    assert ei.value.code == "invalid"


def test_import_conversation_too_many_messages_invalid(store):
    uid = _user_id(store)
    msgs = [{"role": "user", "content": f"m{i}", "created_at": 1.0 + i}
            for i in range(1001)]
    with pytest.raises(StoreError) as ei:
        store.import_conversation(uid, None, None, msgs)
    assert ei.value.code == "invalid"
    assert store.list_conversations(uid) == [], "硬上限失败不得留下半截会话"


def test_import_conversation_drops_oversized_meta(store):
    """裁定（Lead）：合法但序列化 >4000 的 meta 静默丢弃，导入仍成功。"""
    uid = _user_id(store)
    conv, messages = store.import_conversation(
        uid, None, None,
        [{"role": "assistant", "content": "hi", "reply_ids": [1],
          "meta": {"blob": "x" * 5000}, "created_at": 1.0}])
    assert messages[0]["meta"] is None
    assert store.get_conversation(uid, conv["id"])[1][0]["meta"] is None


def test_import_conversation_never_raises_sql_on_weird_title(store):
    uid = _user_id(store)
    for title in ("'; DROP TABLE conversations; --", None, "x' OR '1'='1"):
        try:
            store.import_conversation(uid, title, "'); --",
                                      [{"role": "user", "content": "hi",
                                        "created_at": 1.0}])
        except StoreError as exc:
            assert exc.code == "invalid"
    assert store.count_users() == 1  # 表还在


def test_history_for_returns_complete_pairs_chronological(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    _append_pair(store, uid, conv["id"], "u1", [1, 2], "a1")
    _append_pair(store, uid, conv["id"], "u2", [3], "a2")
    _append_pair(store, uid, conv["id"], "u3", [4, 5], "a3")
    hist = store.history_for(uid, conv["id"])
    assert hist == [("u1", [1, 2]), ("u2", [3]), ("u3", [4, 5])]


def test_history_for_max_turns_keeps_most_recent_chronological(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    for i in range(1, 6):
        _append_pair(store, uid, conv["id"], f"u{i}", [i], f"a{i}")
    hist = store.history_for(uid, conv["id"], max_turns=2)
    assert hist == [("u4", [4]), ("u5", [5])]


def test_history_for_skips_incomplete_pairs(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    _append_pair(store, uid, conv["id"], "u1", [1])
    # 有 user 没 assistant / assistant 无 reply_ids 的都不能进 history
    store.append_message(uid, conv["id"], "user", "孤儿问题")
    store.append_message(uid, conv["id"], "assistant", "无 ids 回复", reply_ids=None)
    store.append_message(uid, conv["id"], "user", "u3")
    store.append_message(uid, conv["id"], "assistant", "a3", reply_ids=[9])
    hist = store.history_for(uid, conv["id"])
    assert hist == [("u1", [1]), ("u3", [9])]


# --------------------------------------------------------------------------- 标题状态


def test_set_title_done(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    assert store.set_title(conv["id"], "模型生成标题") is True
    got = store.get_conversation(uid, conv["id"])[0]
    assert got["title"] == "模型生成标题"
    assert got["title_status"] == "done"


def test_set_title_sanitizes(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    store.set_title(conv["id"], "  第一行\n第二行  ")
    assert store.get_conversation(uid, conv["id"])[0]["title"] == "第一行 第二行"
    store.set_title(conv["id"], "长" * 60)
    assert len(store.get_conversation(uid, conv["id"])[0]["title"]) == 40


@pytest.mark.parametrize("status", ["done", "fallback", "failed", "none"])
def test_set_title_allowed_statuses(store, status):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    assert store.set_title(conv["id"], None if status == "none" else "t", status) is True
    assert store.get_conversation(uid, conv["id"])[0]["title_status"] == status


@pytest.mark.parametrize("status", ["pending", "bogus", "", None])
def test_set_title_invalid_status(store, status):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    with pytest.raises(StoreError) as ei:
        store.set_title(conv["id"], "t", status)
    assert ei.value.code == "invalid"


def test_set_title_missing_conversation(store):
    assert store.set_title("c_missing", "t") is False


def test_title_status_transitions(store):
    uid = _user_id(store)
    conv = store.create_conversation(uid)
    assert store.get_conversation(uid, conv["id"])[0]["title_status"] == "none"

    assert store.mark_title_pending(conv["id"]) is True
    assert store.get_conversation(uid, conv["id"])[0]["title_status"] == "pending"
    assert store.mark_title_pending("c_missing") is False

    assert store.set_title(conv["id"], "标题", "done") is True
    got = store.get_conversation(uid, conv["id"])[0]
    assert (got["title"], got["title_status"]) == ("标题", "done")

    # fallback：标题为回退文本（首条用户消息前 20 字），状态 fallback
    assert store.set_title(conv["id"], "首条用户消息", "fallback") is True
    got = store.get_conversation(uid, conv["id"])[0]
    assert got["title"] == "首条用户消息" and got["title_status"] == "fallback"

    # failed：生成异常 → 无标题
    assert store.set_title(conv["id"], None, "failed") is True
    got = store.get_conversation(uid, conv["id"])[0]
    assert got["title"] is None and got["title_status"] == "failed"


# --------------------------------------------------------------------------- 持久化


def test_persistence_across_close_and_reopen(tmp_path: Path):
    path = tmp_path / "persist.db"
    st = PlayStore(str(path))
    try:
        user = st.register("alice", PW)
        conv = st.create_conversation(user["id"])
        _append_pair(st, user["id"], conv["id"], "持久化问题", [11, 12], "持久化回答")
        st.set_title(conv["id"], "持久化标题")
        _login(st)
    finally:
        st.close()

    st2 = PlayStore(str(path))
    try:
        user2, token2 = st2.login("alice", PW)     # 未过期 session 也应在新进程可用
        assert user2["id"] == user["id"]
        assert st2.authenticate(token2)["username"] == "alice"
        got = st2.get_conversation(user2["id"], conv["id"])
        assert got is not None
        conv2, messages = got
        assert conv2["title"] == "持久化标题"
        assert conv2["title_status"] == "done"
        assert [m["content"] for m in messages] == ["持久化问题", "持久化回答"]
        assert messages[1]["reply_ids"] == [11, 12]
        assert st2.history_for(user2["id"], conv["id"]) == [("持久化问题", [11, 12])]
        assert st2.count_users() == 1
    finally:
        st2.close()


# =========================================================================== HTTP 层
#
# 用 TestClient 直接挂内层 app（契约：路由挂在裸路径的 api app 上），accounts DB
# 指到 tmp_path。只走 401/404/400 早退路径与 import（纯 DB），不触发模型生成。
#
# 运行时注入点（Lead 指定）：先设 ``serve.retnet_play_server.ARGS``，再调
# ``init_store(<tmp db>)``。限流是进程内内存状态，每个测试前清空 ``_auth_hits``，
# 避免多个测试的尝试次数互相污染；429 测试自身用默认阈值 20。

_COUNTER = {"n": 0}


def _unique_ip() -> str:
    _COUNTER["n"] += 1
    n = _COUNTER["n"]
    return f"10.99.{n // 250}.{n % 250 + 1}"


def _make_args(db: Path) -> SimpleNamespace:
    return SimpleNamespace(
        accounts_db=str(db),
        auth_max_attempts=20,
        model_dir="checkpoints/posttrain/chat_main_v211_replay",
        tokenizer=str(ROOT / "data_cache/chat_pack_v13/bpe_tokenizer.json"),
        host="127.0.0.1",
        port=8077,
        root_path="/",
        dtype="bf16",
        device="cpu",
        context=2048,
        workers=1,
        max_waiting=8,
        min_interval=0.0,
        token=None,
        warmup=False,
        _params=0,
    )


def _server_store_attrs(mod) -> list[str]:
    """找出 server 模块里指向 PlayStore 实例的全局名（用于测试间重置/关闭）。"""
    return [name for name, val in vars(mod).items() if isinstance(val, PlayStore)]


def _close_module_stores(mod) -> None:
    for name in _server_store_attrs(mod):
        try:
            getattr(mod, name).close()
        except Exception:                               # noqa: BLE001
            pass
        try:
            setattr(mod, name, None)
        except Exception:                               # noqa: BLE001
            pass


def _reset_auth_limiter(mod) -> None:
    for name in ("_auth_hits", "_AUTH_HITS"):
        hits = getattr(mod, name, None)
        if isinstance(hits, dict):
            hits.clear()


def _select_app(mod):
    candidates = [getattr(mod, "api", None), getattr(mod, "app", None)]
    for cand in candidates:
        if cand is None:
            continue
        paths = {getattr(r, "path", None) for r in getattr(cand, "routes", [])}
        if "/api/auth/me" in paths or "/api/health" in paths:
            return cand
    return candidates[0]


@pytest.fixture()
def http_app(tmp_path: Path, monkeypatch):
    mod = pytest.importorskip("serve.retnet_play_server")
    db = tmp_path / "http_accounts.db"
    args = _make_args(db)
    monkeypatch.setattr(mod, "ARGS", args, raising=False)
    _close_module_stores(mod)          # 上一轮测试的 store 指向旧 tmp DB，必须重置
    init = getattr(mod, "init_store", None)
    assert callable(init), "server 模块必须暴露 init_store(path)（Lead 指定的测试注入点）"
    init(str(db))
    _reset_auth_limiter(mod)
    app = _select_app(mod)
    assert app is not None, "server 模块必须暴露 api/app"
    try:
        yield app
    finally:
        _close_module_stores(mod)
        _reset_auth_limiter(mod)


@pytest.fixture()
def make_client(http_app):
    from fastapi.testclient import TestClient

    clients = []

    def _make(ip: str | None = None) -> "TestClient":
        c = TestClient(http_app, base_url="http://testserver",
                       client=(ip or _unique_ip(), 50000))
        clients.append(c)
        return c

    try:
        yield _make
    finally:
        for c in clients:
            try:
                c.close()
            except Exception:                           # noqa: BLE001
                pass


def _reg(client, username: str = "alice_http", password: str = PW):
    r = client.post("/api/auth/register", json={"username": username, "password": password})
    return r


def _login_http(client, username: str = "alice_http", password: str = PW):
    return client.post("/api/auth/login", json={"username": username, "password": password})


def _sid(client) -> str | None:
    return client.cookies.get("retnet_sid")


def _set_cookie_headers(resp) -> list[str]:
    return [h for h in resp.headers.get_list("set-cookie")
            if h.lower().startswith("retnet_sid=")]


def _cookie_attrs(header: str) -> dict[str, str]:
    attrs = {}
    for part in header.split(";")[1:]:
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            attrs[k.strip().lower()] = v.strip()
        else:
            attrs[part.strip().lower()] = ""
    return attrs


# --------------------------------------------------------------------------- auth HTTP


def test_http_me_anonymous(make_client):
    c = make_client()
    r = c.get("/api/auth/me")
    assert r.status_code == 200
    assert r.json() == {"accounts": True, "user": None}


def test_http_register_sets_httponly_cookie(make_client, tmp_path):
    c = make_client()
    r = _reg(c)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["accounts"] is True
    user = body["user"]
    assert user["username"] == "alice_http"
    assert set(user) == {"id", "username", "created_at"}
    blob = json.dumps(body).lower()
    assert "password" not in blob and "hash" not in blob

    headers = _set_cookie_headers(r)
    assert len(headers) == 1, f"应只设置一个 retnet_sid cookie: {headers}"
    header = headers[0]
    attrs = _cookie_attrs(header)
    assert "httponly" in attrs
    assert attrs.get("samesite", "").lower() == "lax"
    assert attrs.get("path") == "/"
    assert attrs.get("max-age") == "2592000"
    assert "secure" not in attrs, "本地 http 请求不该带 Secure"

    raw_token = _sid(c)
    assert raw_token and len(raw_token) >= 40
    # cookie 值绝不能是数据库里存的明文 token_hash
    lower = header.lower()
    assert raw_token in header
    assert not lower.startswith("retnet_sid=" + hashlib.sha256(raw_token.encode()).hexdigest())


def test_http_register_duplicate_409(make_client):
    c = make_client()
    assert _reg(c, "dup_user").status_code == 200
    r = _reg(c, "DUP_USER")          # 大小写不敏感
    assert r.status_code == 409
    assert "error" in r.json()


@pytest.mark.parametrize("payload", [
    {"username": "ab", "password": PW},          # 用户名过短
    {"username": "a" * 25, "password": PW},      # 用户名过长
    {"username": "bad name", "password": PW},    # 非法字符
    {"username": "alice_ok", "password": "123"},  # 密码过短
    {"username": "alice_ok"},                    # 缺 password
    {"password": PW},                            # 缺 username
])
def test_http_register_bad_body_400(make_client, payload):
    c = make_client()
    r = c.post("/api/auth/register", json=payload)
    assert r.status_code == 400, r.text
    assert "error" in r.json()


def test_http_register_malformed_json_400(make_client):
    c = make_client()
    r = c.post("/api/auth/register", content=b"{not json",
               headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_http_login_wrong_password_401_generic(make_client):
    c = make_client()
    assert _reg(c, "login_user").status_code == 200
    c.cookies.clear()
    r = _login_http(c, "login_user", "wrongpass")
    assert r.status_code == 401
    assert r.json() == {"error": "用户名或密码不对"}
    r2 = _login_http(c, "no_such_user", PW)
    assert r2.status_code == 401
    assert r2.json() == {"error": "用户名或密码不对"}, "不得枚举用户名"


def test_http_login_malformed_json_400(make_client):
    c = make_client()
    r = c.post("/api/auth/login", content=b"xxx",
               headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_http_logout_clears_cookie(make_client):
    c = make_client()
    assert _reg(c).status_code == 200
    token = _sid(c)
    assert token
    r = c.post("/api/auth/logout")
    assert r.status_code == 200
    assert r.json().get("ok") is True
    headers = _set_cookie_headers(r)
    assert headers, "logout 必须清 cookie"
    attrs = _cookie_attrs(headers[0])
    assert attrs.get("max-age") in ("0", "-1") or "expires" in attrs
    assert c.get("/api/auth/me").json()["user"] is None

    # 旧 cookie 值必须已失效（不是只靠浏览器删 cookie）
    c2 = make_client()
    c2.cookies.set("retnet_sid", token)
    assert c2.get("/api/auth/me").json()["user"] is None


# --------------------------------------------------------------------------- conversations HTTP


def test_http_health_accounts_flag(make_client):
    c = make_client()
    r = c.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    # v2 字段仍在（匿名聊天不受影响）
    for key in ("ok", "model", "device", "dtype", "params", "workers",
                "queue", "generating", "context_max"):
        assert key in j, f"health 缺 v2 字段 {key}"
    assert j["accounts"] is True
    assert isinstance(j["titles_generated"], int)
    text = r.text.lower()
    for secret in ("password", "pbkdf2", "token_hash", "retnet_sid"):
        assert secret not in text, f"health 泄露凭据材料: {secret}"


def test_http_health_does_not_expose_internal_path(make_client, tmp_path):
    """契约 health = v2 字段 + accounts + titles_generated；不应把本地 DB 绝对路径暴露给公网。"""
    c = make_client()
    r = c.get("/api/health")
    text = r.text.lower()
    assert "accounts_db" not in text, f"health 暴露了 accounts_db 字段: {text}"
    assert str(tmp_path).lower() not in text, "health 暴露了本地数据库路径"


@pytest.mark.parametrize("method,path,payload", [
    ("get", "/api/conversations", None),
    ("post", "/api/conversations", {"system": None}),
    ("get", "/api/conversations/c_x", None),
    ("patch", "/api/conversations/c_x", {"title": "t"}),
    ("delete", "/api/conversations/c_x", None),
])
def test_http_conversations_require_login(make_client, method, path, payload):
    c = make_client()
    r = getattr(c, method)(path, json=payload) if payload is not None else getattr(c, method)(path)
    assert r.status_code == 401, r.text
    assert r.json() == {"error": "请先登录"}


def test_http_conversation_crud(make_client):
    c = make_client()
    assert _reg(c).status_code == 200

    r = c.post("/api/conversations", json={"system": "简洁作答"})
    assert r.status_code == 200, r.text
    conv = r.json()["conversation"]
    assert set(conv) >= {"id", "title", "title_status", "system", "created_at",
                         "updated_at", "message_count", "preview"}
    assert conv["title_status"] == "none"
    assert conv["system"] == "简洁作答"
    cid = conv["id"]

    r = c.get("/api/conversations")
    assert r.status_code == 200
    listed = r.json()["conversations"]
    assert [x["id"] for x in listed] == [cid]

    r = c.get(f"/api/conversations/{cid}")
    assert r.status_code == 200
    detail = r.json()
    assert detail["conversation"]["id"] == cid
    assert detail["messages"] == []

    r = c.patch(f"/api/conversations/{cid}", json={"title": "改过的标题"})
    assert r.status_code == 200, r.text
    assert r.json()["conversation"]["title"] == "改过的标题"

    r = c.delete(f"/api/conversations/{cid}")
    assert r.status_code == 200 and r.json().get("ok") is True
    assert c.get(f"/api/conversations/{cid}").status_code == 404
    assert c.patch(f"/api/conversations/{cid}", json={"title": "x"}).status_code == 404
    assert c.delete(f"/api/conversations/{cid}").status_code == 404


def test_http_title_status_field_present(make_client):
    c = make_client()
    assert _reg(c).status_code == 200
    conv = c.post("/api/conversations", json={}).json()["conversation"]
    for item in (conv, c.get("/api/conversations").json()["conversations"][0]):
        assert "title_status" in item
        assert item["title"] is None


def test_http_rename_invalid_400(make_client):
    c = make_client()
    assert _reg(c).status_code == 200
    cid = c.post("/api/conversations", json={}).json()["conversation"]["id"]
    for payload in ({"title": ""}, {"title": "   "}, {}, {"title": 123}):
        r = c.patch(f"/api/conversations/{cid}", json=payload)
        assert r.status_code == 400, f"payload={payload!r} -> {r.status_code} {r.text}"


def test_http_cross_user_404(make_client):
    a = make_client()
    assert _reg(a, "alice_a").status_code == 200
    cid = a.post("/api/conversations", json={}).json()["conversation"]["id"]

    b = make_client()
    assert _reg(b, "bob_b").status_code == 200
    assert b.get("/api/conversations").json()["conversations"] == []
    assert b.get(f"/api/conversations/{cid}").status_code == 404
    assert b.patch(f"/api/conversations/{cid}", json={"title": "steal"}).status_code == 404
    assert b.delete(f"/api/conversations/{cid}").status_code == 404
    # A 的数据没被动过
    assert a.get(f"/api/conversations/{cid}").status_code == 200


def test_http_chat_with_conversation_id_requires_login(make_client):
    c = make_client()
    r = c.post("/api/chat", json={"prompt": "你好", "conversation_id": "c_whatever"})
    assert r.status_code == 401, r.text
    assert r.json() == {"error": "请先登录"}


def test_http_chat_other_users_conversation_404(make_client):
    a = make_client()
    assert _reg(a, "chat_a").status_code == 200
    cid = a.post("/api/conversations", json={}).json()["conversation"]["id"]

    b = make_client()
    assert _reg(b, "chat_b").status_code == 200
    r = b.post("/api/chat", json={"prompt": "你好", "conversation_id": cid},
               headers={"accept": "text/event-stream"})
    assert r.status_code == 404, r.text


def test_http_anonymous_chat_still_reaches_parse_body(make_client):
    """匿名（无 cookie）chat 不得被 401 挡住；空 prompt 应在解析层得到 400。"""
    c = make_client()
    r = c.post("/api/chat", json={"prompt": ""})
    assert r.status_code == 400, r.text
    r = c.post("/api/chat", content=b"not-json",
               headers={"content-type": "application/json"})
    assert r.status_code == 400


# F1 回归：畸形字段必须是 400，不能 500（且不得进入 worker/模型队列）
@pytest.mark.parametrize("payload", [
    {"prompt": 123},
    {"prompt": "x", "max_new_tokens": "abc"},
    {"prompt": "x", "temperature": {}},
    {"prompt": "x", "history": "bad"},
    {"prompt": "x", "context": "abc"},
    {"prompt": "x", "top_p": "bad"},
    {"prompt": "x", "top_k": []},
])
def test_http_chat_malformed_fields_400_not_500(make_client, payload):
    c = make_client()
    r = c.post("/api/chat", json=payload)
    assert r.status_code == 400, f"{r.status_code} {r.text[:300]}"
    assert isinstance(r.json().get("error"), str)


# F3 回归：FastAPI 默认 openapi.json 必须关掉（app 与 api 两层）
def test_http_openapi_disabled(make_client):
    from fastapi.testclient import TestClient

    mod = pytest.importorskip("serve.retnet_play_server")
    c = make_client()
    for path in ("/openapi.json", "/api/openapi.json", "/docs", "/redoc"):
        r = c.get(path)
        assert r.status_code == 404, f"inner api {path} -> {r.status_code}"
    outer = getattr(mod, "app", None)
    if outer is not None:
        oc = TestClient(outer)
        try:
            assert oc.get("/openapi.json").status_code == 404
            assert oc.get("/docs").status_code == 404
        finally:
            oc.close()


def test_http_auth_rate_limit_429(make_client):
    c = make_client(ip="10.250.250.1")
    codes = []
    for i in range(21):
        r = c.post("/api/auth/login",
                   json={"username": f"rl_user_{i}", "password": PW})
        codes.append(r.status_code)
    assert 429 not in codes[:20], f"前 20 次不应限流: {codes}"
    assert codes[20] == 429, f"第 21 次应 429: {codes}"
    assert c.post("/api/auth/login",
                  json={"username": "rl_user_0", "password": PW}).json() == {
        "error": "尝试太频繁，请稍后再试"}
    # 429 对 register 同样生效（共享计数）
    assert c.post("/api/auth/register",
                  json={"username": "rl_new_user", "password": PW}).status_code == 429


def test_http_logout_does_not_break_me_anonymous(make_client):
    c = make_client()
    assert c.post("/api/auth/logout").status_code == 200
    assert c.get("/api/auth/me").json() == {"accounts": True, "user": None}


# --------------------------------------------------------------------------- export / import HTTP


def _export_payload(title: str | None = "导入标题", system: str | None = "简洁作答",
                    messages: list | None = None) -> dict:
    if messages is None:
        messages = [
            {"role": "user", "content": "你好", "created_at": 1762900000.0,
             "meta": {"system": "简洁作答", "context": 2048,
                      "params": {"temperature": 0.7, "top_p": 0.9, "top_k": 40}}},
            {"role": "assistant", "content": "你好呀", "reply_ids": [12, 34, 56],
             "created_at": 1762900005.0,
             "meta": {"model": "checkpoints/posttrain/chat_main_v211_replay",
                      "context": 2048, "system": "简洁作答",
                      "params": {"temperature": 0.7, "top_p": 0.9, "top_k": 40},
                      "stop_reason": "turn", "gen_tokens": 3, "prompt_tokens": 20,
                      "seconds": 0.5, "tok_per_s": 6.0, "finished": True,
                      "cancelled": False, "think_open": False}},
        ]
    return {
        "format": "retnet-play-conversation",
        "version": 1,
        "exported_at": "2026-11-12T23:59:59+08:00",
        "model": "checkpoints/posttrain/chat_main_v211_replay",
        "conversation": {"title": title, "system": system,
                         "created_at": 1762900000.0, "updated_at": 1762900100.0},
        "params": {"context": 2048, "temperature": 0.7, "top_p": 0.9, "top_k": 40,
                   "max_new_tokens": 384, "repetition_penalty": 1.1,
                   "no_repeat_ngram_size": 4},
        "messages": messages,
    }


def test_http_import_requires_login(make_client):
    c = make_client()
    r = c.post("/api/conversations/import", json=_export_payload())
    assert r.status_code == 401, r.text
    assert r.json() == {"error": "请先登录"}


def test_http_import_round_trip(make_client):
    c = make_client()
    assert _reg(c, "import_user").status_code == 200
    payload = _export_payload()
    r = c.post("/api/conversations/import", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    conv = body["conversation"]
    msgs = body["messages"]
    assert conv["title"] == "导入标题"
    assert conv["title_status"] == "done"
    assert conv["system"] == "简洁作答"
    assert conv["message_count"] == 2
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert [m["content"] for m in msgs] == ["你好", "你好呀"]
    assert msgs[0]["meta"] == payload["messages"][0]["meta"]
    assert msgs[1]["meta"] == payload["messages"][1]["meta"]
    assert msgs[1]["reply_ids"] == [12, 34, 56]
    assert msgs[0]["created_at"] == pytest.approx(1762900000.0)
    assert msgs[1]["created_at"] == pytest.approx(1762900005.0)

    # 新会话独立存在且列表可见
    r = c.get("/api/conversations")
    listed = r.json()["conversations"]
    assert any(x["id"] == conv["id"] for x in listed)
    # GET 详情与 import 返回一致
    detail = c.get(f"/api/conversations/{conv['id']}").json()
    assert detail["conversation"]["id"] == conv["id"]
    assert [m["content"] for m in detail["messages"]] == ["你好", "你好呀"]
    assert detail["messages"][1]["reply_ids"] == [12, 34, 56]
    assert detail["messages"][1]["meta"] == payload["messages"][1]["meta"]


def test_http_import_ownership_isolation(make_client):
    a = make_client()
    assert _reg(a, "import_a").status_code == 200
    cid = a.post("/api/conversations/import", json=_export_payload()).json()["conversation"]["id"]

    b = make_client()
    assert _reg(b, "import_b").status_code == 200
    assert b.get(f"/api/conversations/{cid}").status_code == 404
    assert b.delete(f"/api/conversations/{cid}").status_code == 404


def test_http_import_clamps_title_and_system(make_client):
    c = make_client()
    assert _reg(c, "import_clamp").status_code == 200
    payload = _export_payload(title="  超长标题\n" + "长" * 60, system="设" * 1300)
    r = c.post("/api/conversations/import", json=payload)
    assert r.status_code == 200, r.text
    conv = r.json()["conversation"]
    assert conv["title"] is not None and len(conv["title"]) <= 40
    assert "\n" not in conv["title"]
    assert conv["title_status"] == "done"
    assert len(conv["system"]) == 1200


def test_http_import_without_title(make_client):
    c = make_client()
    assert _reg(c, "import_notitle").status_code == 200
    payload = _export_payload(title=None, system=None)
    r = c.post("/api/conversations/import", json=payload)
    assert r.status_code == 200, r.text
    conv = r.json()["conversation"]
    assert conv["title"] is None
    assert conv["title_status"] == "none"


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(format="wrong-format"),
    lambda p: p.update(version=2),
    lambda p: p.pop("version"),
    lambda p: p.update(version="1"),                              # 非整数 version
    lambda p: p.pop("format"),
    lambda p: p.pop("messages"),
    lambda p: p.update(messages="用户：你好\n助手：你好呀"),        # 纯文本不是数据格式
    lambda p: p.update(messages=[{"role": "system", "content": "x"}]),
    lambda p: p.update(messages=[{"role": "user"}]),              # 缺 content
    lambda p: p.update(messages=[{"role": "user", "content": 123}]),
    lambda p: p.update(messages=[{"role": "user", "content": "x",
                                  "reply_ids": "1,2"}]),          # reply_ids 非 list
    lambda p: p.update(messages=[{"role": "assistant", "content": "x",
                                  "meta": ["x"]}]),               # meta 非 dict
    lambda p: p.update(messages=[{"role": "user", "content": "x",
                                  "meta": "not-a-dict"}]),
    lambda p: p.update(conversation={"title": 123, "system": None}),
    lambda p: p.update(conversation={"title": None, "system": 123}),
    lambda p: p.update(conversation="not-a-dict"),
    lambda p: p.update(messages=None),
])
def test_http_import_hostile_400(make_client, mutate):
    c = make_client()
    assert _reg(c, "import_bad").status_code == 200
    payload = _export_payload()
    mutate(payload)
    r = c.post("/api/conversations/import", json=payload)
    assert r.status_code == 400, f"{r.status_code} {r.text}"
    assert "error" in r.json()
    # 失败导入不得留下半截会话
    assert c.get("/api/conversations").json()["conversations"] == []


def test_http_import_plain_text_body_400(make_client):
    c = make_client()
    assert _reg(c, "import_plain").status_code == 200
    r = c.post("/api/conversations/import",
               content="用户：你好\n\n助手：你好呀\n".encode("utf-8"),
               headers={"content-type": "application/json"})
    assert r.status_code == 400
    r = c.post("/api/conversations/import", content=b"{}",
               headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_http_import_too_many_messages_400(make_client):
    """裁定（Lead）：messages > 1000 条 → 硬上限 400，不做部分导入。"""
    c = make_client()
    assert _reg(c, "import_toomany").status_code == 200
    payload = _export_payload()
    payload["messages"] = [{"role": "user", "content": f"m{i}",
                            "created_at": 1762900000.0 + i}
                           for i in range(1001)]
    r = c.post("/api/conversations/import", json=payload)
    assert r.status_code == 400, f"{r.status_code} {r.text}"
    assert c.get("/api/conversations").json()["conversations"] == []


def test_http_import_content_clamped_200(make_client):
    """裁定（Lead）：单条 content >8000 → 夹到 8000，导入成功。"""
    c = make_client()
    assert _reg(c, "import_long").status_code == 200
    payload = _export_payload()
    payload["messages"] = [{"role": "user", "content": "x" * 9000,
                            "created_at": 1762900000.0}]
    r = c.post("/api/conversations/import", json=payload)
    assert r.status_code == 200, r.text
    msgs = r.json()["messages"]
    assert len(msgs) == 1
    assert len(msgs[0]["content"]) == 8000, "内容超限应夹紧到 8000 而不是拒绝/原样入库"
