"""RetNet-0.5B & SWA-RetNet-v2 (Tide) 本地双模型聊天服务：FastAPI + SSE 流式输出。

    # 启动（见 serve/DEPLOY.md 与 docs/DEPLOY.md）
    python serve/retnet_play_server.py \
        --v2_model_dir <path-to-tide> --v2_tokenizer <path-to-tokenizer_32k.json> --port 8077 --dtype bf16 --root_path /play

访问：``http://127.0.0.1:8077/play/``（公网经 cloudflared 隧道映射到 ``your-demo-host.example/play/``）

## 架构：为什么是「单 worker + FIFO 任务队列」而不是信号量

第一版用 ``Semaphore(1)`` + 在 SSE 生成器里 ``acquire/release``。实测踩到：
**客户端一断开（刷新页面、关标签页），生成器被取消，``finally`` 里的 release 不一定执行
→ 锁永久泄漏**，此后所有请求都卡在队列里（``/api/health`` 会显示 ``busy:true, queue:1``
却没有任何人在生成）。这是「资源所有权放在会被取消的协程里」的经典错误。

现在改成：**一个后台 worker 线程**按 FIFO 消费任务，每个任务自带一个事件队列；
``acquire/release`` 的所有权在 worker 线程里（它一定会跑完，因为生成被
``max_new_tokens`` 硬上限约束），HTTP 侧只负责读事件。
附带好处：排队位置天然公平（``qsize``）、队列有上限（满了直接 503）、
客户端断开后可以把**还没开始**的任务标记取消，不白烧 GPU。

## 账号 / 聊天记录 / 自动标题（serve v3）

* 匿名用户的行为与 v2 完全一致：前端回传 ``history``，服务端无会话状态。
* 注册 / 登录走 ``/api/auth/*``：密码 PBKDF2 加盐，会话是 HttpOnly cookie（库里只存
  token 的 sha256），30 天滑动过期。账号/对话/消息存 SQLite（``serve/play_store.py``，
  默认 ``logs/play_accounts.db``）。
* 已登录用户发 ``/api/chat`` 时带上 ``conversation_id``：服务端**从库里重建多轮上下文**
  （不信前端 history），生成结束后由 **worker 线程**把本轮问答落库 —— 即使客户端中途断开
  也不丢记录。消息里的 ``reply_ids`` 存原始 token id（词表里 ``<``/``>``/``/`` 是独立特殊
  token，文本往返不保真），多轮回灌与 ``play_v2`` 的训练切分一致。
* 新对话第一轮结束后，同一个 worker 接着跑一个很小的 **标题任务**：用**同一个已加载的
  模型**（``serve/play_titles.py``）生成不超过 24 token 的标题并写回对话；模型输出不可用时
  退化为用户首句前 20 字（``title_status=fallback``）。前端收到 ``done.title_pending`` 后
  轮询会话列表拿标题。

## 多用户与并发（按"流量不大"设计）

* 并发度 = worker 数（默认 1）。3070 上并发生成只会让所有人一起变慢，所以默认 1。
* 每个浏览器的多轮上下文由**前端自己回传**（匿名），登录用户由服务端从库里重建；
  任务自带 ``context`` / ``system`` / 采样参数，全部在服务端夹紧，不信任前端。
* 每 IP 最小间隔 + 全局排队上限 + 单次 token 上限，三道闸；登录/注册另有单独的
  按 IP 限流（默认 20 次 / 5 分钟）。
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
SERVE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SERVE_DIR))

from play_v2 import encode_prompt_ids  # noqa: E402  （与终端脚本共用同一套提示词编码）
from play_store import (  # noqa: E402
    MAX_IMPORT_MESSAGES,
    SESSION_TTL_S,
    PlayStore,
    StoreError,
    clean_title,
)
from v2_runtime import (  # noqa: E402
    THINK_MODES,
    TIDE_DEFAULT_SYSTEM,
    V2_DEFAULT_SYSTEM,
    V2_STOP_TEXTS,
    RetNetV2TokenizerAdapter,
    encode_v2_prompt_ids,
    extract_prev_assistant_ids,
    generate_v2,
    generate_v2_title,
    load_v2_model,
    normalize_thinking_mode,
)

# 标题生成模块由并行开发者在 serve/play_titles.py 里实现；缺失时服务仍然可用，
# 标题退化为用户首句前 20 字（title_status=fallback）。启动时会在日志里提示。
try:  # pragma: no cover - 正常部署一定存在
    from play_titles import TITLE_MAX_NEW as _TITLE_MAX_NEW
    from play_titles import generate_title as _generate_title
except Exception:  # noqa: BLE001
    _generate_title = None
    _TITLE_MAX_NEW = 24

# 模块级默认值：让 ``import serve.retnet_play_server`` 后路由可被测试调用（main() 会用 argparse 覆盖）。
ARGS = SimpleNamespace(
    model_dir="",
    tokenizer="",
    v2_model_dir="",
    v2_tokenizer="",
    v2_context=4096,
    default_model="auto",
    host="127.0.0.1",
    port=8077,
    root_path="",
    dtype="bf16",
    device="cpu",
    context=2048,
    workers=1,
    max_waiting=8,
    min_interval=1.0,
    token=None,
    warmup=False,
    accounts_db=str(ROOT / "logs" / "play_accounts.db"),
    auth_max_attempts=20,
    auth_window=300.0,
    _params=0,
)
STORE: PlayStore | None = None
S = {
    "model": None,
    "tok": None,
    "models": {},
    "default_model": "v21",
    "served": 0,
    "rejected": 0,
    "cancelled": 0,
    "titles": 0,
    "last_tps": 0.0,
    "started": time.time(),
    "running_since": 0.0,
    "worker_busy": False,
}
JOBS: "queue.Queue[Job]" = queue.Queue()
_JOBS_BY_ID: dict[str, "Job"] = {}
_JOBS_LOCK = threading.Lock()
_last_hit: dict[str, float] = {}
_hit_lock = threading.Lock()

STOPS = ("\n用户：", "\n助手：", "\n用户:", "\n助手:")
MAX_NEW_HARD = 2048
MAX_PROMPT_CHARS = 4000
MAX_SYSTEM_CHARS = 1500
MAX_TITLE_CHARS = 40
MIN_INTERVAL_S = 1.0        # 默认值；实际用 --min_interval

SESSION_COOKIE = "retnet_sid"

# 登录/注册按 IP 的滑动窗口限流（防暴力破解；不要影响正常多用户）
_auth_hits: dict[str, deque[float]] = {}
_auth_lock = threading.Lock()


def find_stop(text: str) -> int:
    best = -1
    for m in STOPS:
        i = text.find(m)
        if i != -1 and (best == -1 or i < best):
            best = i
    return best


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _fallback_title(text: str) -> str:
    """标题模型的兜底：用户首句压成一行、截 20 字。"""
    return " ".join(str(text or "").split())[:20]


V1_DEFAULT_SYSTEM = "你是一个说话简短直接的助手：每次回答控制在两句话内，先给结论，不解释推理过程，不列清单。"


@dataclass
class ModelSlot:
    id: str
    label: str
    kind: str                         # "v1" | "v2"
    model: object
    tok: object
    model_dir: str
    params: int
    context_max: int
    default_system: str
    description: str = ""
    supports_thinking: bool = False

    def public_info(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "model": self.model_dir,
            "params": int(self.params),
            "context_max": int(self.context_max),
            "default_system": self.default_system,
            "description": self.description,
            "supports_thinking": bool(self.supports_thinking),
        }


def _fallback_v1_slot() -> ModelSlot:
    return ModelSlot(
        id="v21",
        label="v21.3-chat (0.5B · 2k 旧版)",
        kind="v1",
        model=S.get("model"),
        tok=S.get("tok"),
        model_dir=str(getattr(ARGS, "model_dir", "") or ""),
        params=int(getattr(ARGS, "_params", 0) or 0),
        context_max=int(getattr(ARGS, "context", 2048) or 2048),
        default_system=V1_DEFAULT_SYSTEM,
        description="旧版 504M 标量 RetNet（2k 上下文，角色扮演/闲聊向）。",
    )


def _active_models() -> dict[str, ModelSlot]:
    models = S.get("models")
    if isinstance(models, dict) and models:
        return models
    return {"v21": _fallback_v1_slot()}


def _default_model_id() -> str:
    models = _active_models()
    d = str(S.get("default_model") or "")
    if d in models:
        return d
    return next(iter(models.keys()))


def _resolve_slot(requested: str | None) -> ModelSlot | None:
    models = _active_models()
    if not requested:
        return models[_default_model_id()]
    req = str(requested).strip()
    if req in models:
        return models[req]
    # Also match by model_dir or basename for imported JSON conversations
    for slot in models.values():
        if req == slot.model_dir or req == Path(slot.model_dir).name:
            return slot
    return None


@dataclass
class Job:
    prompt: str
    system: str | None
    history: list
    gen: dict
    context: int
    model_id: str | None = None
    kind: str = "chat"                 # "chat" | "title"
    user_id: int | None = None         # 登录用户；None = 匿名（不落库）
    conv_id: str | None = None         # 有值时把本轮问答写进该对话
    context_text: str | None = None    # 标题任务用：本轮助手回复
    q: "queue.Queue[tuple[str, object]]" = field(default_factory=queue.Queue)
    enqueued: float = field(default_factory=time.time)
    cancelled: bool = False
    done: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def mark_cancelled(self) -> bool:
        """线程安全地把任务标记为取消；返回是否是第一次取消（用于计数）。"""
        if self.cancelled:
            return False
        self.cancelled = True
        S["cancelled"] += 1
        return True


# --------------------------------------------------------------------------- 账号/会话

def init_store(path: str | Path | None = None) -> PlayStore:
    """初始化（或切换）账号库。测试可以直接调用，指向临时目录。"""
    global STORE
    target = str(path or getattr(ARGS, "accounts_db", "") or (ROOT / "logs" / "play_accounts.db"))
    if STORE is not None:
        STORE.close()
    STORE = PlayStore(target)
    return STORE


def _client_key(request: Request) -> str:
    """登录/注册限流用的客户端标识。

    公网流量经 cloudflared 隧道进来时，``request.client.host`` 全是 127.0.0.1；
    这时优先用 Cloudflare / 代理写好的 ``CF-Connecting-IP`` / ``X-Forwarded-For``，
    否则所有公网用户会共享同一个限流桶。只在本机回环连接时才信任这些头。
    """
    host = request.client.host if request.client else "?"
    if host in ("127.0.0.1", "::1", "localhost"):
        for name in ("cf-connecting-ip", "x-forwarded-for"):
            raw = request.headers.get(name)
            if raw:
                return raw.split(",")[0].strip()[:64] or host
    return host


def _auth_rate_ok(client: str) -> bool:
    window = float(getattr(ARGS, "auth_window", 300.0) or 300.0)
    limit = int(getattr(ARGS, "auth_max_attempts", 20) or 20)
    now = time.time()
    with _auth_lock:
        hits = _auth_hits.setdefault(client, deque())
        while hits and now - hits[0] > window:
            hits.popleft()
        allowed = len(hits) < limit
        hits.append(now)
        if len(_auth_hits) > 4096:            # 防御性：不让半开连接/伪造头把内存撑大
            for key in list(_auth_hits)[:2048]:
                if key != client:
                    _auth_hits.pop(key, None)
    return allowed


def _is_https(request: Request) -> bool:
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"


def _cookie_path() -> str:
    # 站点只服务这一个应用（/play 与根路径 302 都指向它），cookie 用 host 级 Path=/：
    # 本地 127.0.0.1:8077 与公网 /play 下都生效，测试用内层 app（/api/...）时 cookie 也能带上。
    return "/"


def _set_session_cookie(response: JSONResponse, request: Request, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=int(SESSION_TTL_S),
        path=_cookie_path(),
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
    )


def _clear_session_cookie(response: JSONResponse, request: Request) -> None:
    response.delete_cookie(
        SESSION_COOKIE,
        path=_cookie_path(),
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
    )


def _current_user(request: Request) -> dict | None:
    if STORE is None:
        return None
    return STORE.authenticate(request.cookies.get(SESSION_COOKIE))


def _require_user(request: Request) -> tuple[dict | None, JSONResponse | None]:
    user = _current_user(request)
    if user is None:
        return None, JSONResponse({"error": "请先登录"}, status_code=401)
    return user, None


def _store_error_response(exc: StoreError) -> JSONResponse:
    status = {
        "invalid": 400,
        "exists": 409,
        "bad_credentials": 401,
        "not_found": 404,
    }.get(exc.code, 400)
    return JSONResponse({"error": exc.message}, status_code=status)


def _account_unavailable() -> JSONResponse:
    return JSONResponse({"error": "账号服务未启用"}, status_code=503)


async def _read_json(request: Request) -> tuple[dict | None, JSONResponse | None]:
    try:
        body = await request.json()
    except Exception:                                           # noqa: BLE001
        return None, JSONResponse({"error": "请求体不是合法 JSON"}, status_code=400)
    if not isinstance(body, dict):
        return None, JSONResponse({"error": "请求体必须是 JSON 对象"}, status_code=400)
    return body, None


# --------------------------------------------------------------------------- 生成

def _turn_meta(job: Job, stats: dict | None = None) -> dict | None:
    """逐轮参数/统计，导出数据版时用（"所有的对话参数"）。

    每轮都存：模型标识/目录、上下文长度、当时的 system、采样参数；助手回复额外存结束原因与
    token/耗时统计。体积很小（< 1 KB），``play_store`` 会再夹一次 4000 字符上限。
    """
    slot = _resolve_slot(job.model_id)
    meta = {
        "model": str(slot.model_dir if slot else (getattr(ARGS, "model_dir", "") or "")),
        "model_id": str(slot.id if slot else (job.model_id or _default_model_id())),
        "model_label": str(slot.label if slot else ""),
        "context": int(job.context),
        "system": job.system,
        "params": dict(job.gen),
    }
    if stats:
        meta.update({
            "stop_reason": stats.get("stop_reason"),
            "gen_tokens": stats.get("gen_tokens"),
            "prompt_tokens": stats.get("prompt_tokens"),
            "seconds": stats.get("seconds"),
            "tok_per_s": stats.get("tok_per_s"),
            "finished": stats.get("finished"),
            "cancelled": stats.get("cancelled"),
            "think_open": stats.get("think_open"),
        })
    return meta


def _save_exchange(job: Job, assistant_text: str, reply_ids: list[int],
                   stats: dict | None = None) -> tuple[bool, bool]:
    """把本轮问答写进对话；返回 ``(saved, title_pending)``。

    在 **worker 线程**里调用（不是 SSE 生成器），所以客户端断流也能落库。
    只有对话的第一次问答会排一个标题任务。
    """
    if STORE is None or job.conv_id is None or job.user_id is None:
        return False, False
    try:
        first = STORE.message_count(job.conv_id) == 0
        user_meta = _turn_meta(job)
        assistant_meta = _turn_meta(job, stats)
        if STORE.append_message(job.user_id, job.conv_id, "user", job.prompt,
                                system=job.system, meta=user_meta) is None:
            return False, False
        if STORE.append_message(job.user_id, job.conv_id, "assistant", assistant_text,
                                reply_ids=list(reply_ids), meta=assistant_meta) is None:
            return False, False
        title_pending = False
        if first and STORE.mark_title_pending(job.conv_id):
            _enqueue_title_job(job, assistant_text)
            title_pending = True
        return True, title_pending
    except Exception as exc:                                    # noqa: BLE001
        print(f"[serve] 保存对话失败 {job.conv_id}: {type(exc).__name__}: {exc}", flush=True)
        return False, False


def _enqueue_title_job(parent: Job, assistant_text: str) -> None:
    """在同一个 FIFO worker 队列里排一个很小的标题任务（同一份权重，不另起模型）。"""
    gen = {
        "max_new_tokens": min(int(_TITLE_MAX_NEW or 24), 32),
        "temperature": 0.4,
        "top_p": 0.9,
        "top_k": 40,
        "repetition_penalty": 1.05,
        "no_repeat_ngram_size": 3,
    }
    job = Job(
        prompt=parent.prompt,
        system=None,
        history=[],
        gen=gen,
        context=parent.context,
        model_id=parent.model_id,
        kind="title",
        user_id=parent.user_id,
        conv_id=parent.conv_id,
        context_text=assistant_text,
    )
    with _JOBS_LOCK:
        _JOBS_BY_ID[job.id] = job
    JOBS.put(job)


def _run_title_job(job: Job) -> None:
    """标题任务：用当前会话所用模型生成短标题并写回对话。"""
    slot = _resolve_slot(job.model_id)
    model = slot.model if slot else S["model"]
    tok = slot.tok if slot else S["tok"]
    S["worker_busy"] = True
    S["running_since"] = time.time()
    title, status = "", "failed"
    try:
        if model is None or tok is None:
            raise RuntimeError("模型不可用")
        if slot is not None and slot.kind == "v2":
            res = generate_v2_title(
                model, tok, job.prompt, job.context_text or "",
                device=getattr(ARGS, "device", "cpu"), context=job.context,
                max_new_tokens=int(job.gen.get("max_new_tokens", 20)),
            )
        else:
            if _generate_title is None:
                raise RuntimeError("标题生成模块不可用")
            res = _generate_title(
                model, tok, job.prompt, job.context_text or "",
                device=getattr(ARGS, "device", "cpu"), context=job.context, gen=job.gen,
            )
        title = clean_title(res.get("title") or "")
        if title:
            status = "fallback" if res.get("used_fallback") else "done"
    except Exception as exc:                                    # noqa: BLE001
        print(f"[serve] 标题生成失败 {job.conv_id}: {type(exc).__name__}: {exc}", flush=True)
    try:
        if STORE is not None and job.conv_id:
            if title:
                STORE.set_title(job.conv_id, title, status)
                S["titles"] += 1
            else:
                fallback = _fallback_title(job.prompt)
                if fallback:
                    STORE.set_title(job.conv_id, fallback, "fallback")
                else:
                    STORE.set_title(job.conv_id, None, "failed")
    except Exception as exc:                                    # noqa: BLE001
        print(f"[serve] 标题写库失败 {job.conv_id}: {type(exc).__name__}: {exc}", flush=True)
    finally:
        S["worker_busy"] = False
        job.done = True
        job.q.put(("__eof__", None))


def _find_stop_markers(text: str, markers: tuple[str, ...]) -> int:
    best = -1
    for m in markers:
        i = text.find(m)
        if i != -1 and (best == -1 or i < best):
            best = i
    return best


def _v1_history_pairs(history: list, tok, slot_id: str) -> list[tuple[str, list[int]]]:
    """Convert mixed-format history turns into v1 (user_text, reply_ids) pairs safely."""
    pairs: list[tuple[str, list[int]]] = []
    for item in history:
        if isinstance(item, dict):
            u = str(item.get("user") or "").strip()
            a_text = item.get("assistant")
            r_ids = item.get("reply_ids")
            src_model = item.get("model")
            if not u:
                continue
            if r_ids and (src_model in (None, "", slot_id) or str(src_model).endswith("chat_main_v211_replay")):
                pairs.append((u, [int(i) for i in r_ids]))
            elif isinstance(a_text, str) and a_text.strip():
                pairs.append((u, list(tok.encode(a_text.strip()))))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            pairs.append((str(item[0]), [int(i) for i in item[1]]))
    return pairs


def _run_job(job: Job) -> None:
    """在 worker 线程里跑一次生成，把事件推进 ``job.q``。

    事件：``delta``（新增可见文本）/ ``done`` / ``error``。结束一定发 ``__eof__``。
    """
    if job.kind == "title":
        _run_title_job(job)
        return

    slot = _resolve_slot(job.model_id)
    if slot is None or slot.model is None or slot.tok is None:
        job.done = True
        job.q.put(("error", f"模型不可用：{job.model_id or _default_model_id()}"))
        job.q.put(("__eof__", None))
        return
    model, tok = slot.model, slot.tok
    is_v2 = slot.kind == "v2"
    stop_markers = V2_STOP_TEXTS if is_v2 else STOPS
    S["worker_busy"] = True
    S["running_since"] = time.time()
    try:
        budget = job.context - job.gen["max_new_tokens"]
        if budget < 64:
            budget = 64

        if is_v2:
            think_mode = normalize_thinking_mode(job.gen.get("thinking_mode", "auto"))
            ids_in, _ = encode_v2_prompt_ids(
                tok, job.history, job.prompt,
                system=job.system, budget=budget, model_id=slot.id,
                thinking_mode=think_mode,
                append_think_directive=bool(slot.supports_thinking),
            )
        else:
            hist_pairs = _v1_history_pairs(job.history, tok, slot.id)
            ids_in = encode_prompt_ids(tok, hist_pairs, job.prompt, system=job.system)
            if len(ids_in) > budget:
                # 2026-10-28 fix: drop oldest history turns first; keep <bos> + system + current turn.
                while hist_pairs and len(ids_in) > budget:
                    hist_pairs.pop(0)
                    ids_in = encode_prompt_ids(tok, hist_pairs, job.prompt, system=job.system)
                if len(ids_in) > budget:
                    ids_in = ids_in[-budget:]

        produced: list[int] = []
        state = {"visible": "", "sent": "", "cut": None, "texts": []}
        HOLDBACK = 4

        def on_token(tid: int) -> bool:
            if job.cancelled:          # 2026-10-29: 客户端点了停止 / 断开 —— 立刻收手
                return True
            produced.append(tid)
            cur = tok.decode(list(produced), skip_special_tokens=is_v2)
            state["texts"].append(cur)
            cut = _find_stop_markers(cur, stop_markers)
            visible = cur if cut == -1 else cur[:cut]
            while cut == -1 and visible.endswith("\ufffd"):
                visible = visible[:-1]
            if cut != -1:
                safe = visible
            elif len(visible) > HOLDBACK:
                safe = visible[:-HOLDBACK]
            else:
                safe = ""
            if len(safe) > len(state["sent"]):
                job.q.put(("delta", safe[len(state["sent"]):]))
                state["sent"] = safe
            state["visible"] = visible
            if cut != -1:
                state["cut"] = cut
                return True
            return False

        t0 = time.time()
        v2_stop = None
        if is_v2:
            prev_asst = extract_prev_assistant_ids(tok, job.history, model_id=slot.id, max_recent=4)
            cur_user_ids = tok.encode(job.prompt)
            think_mode = normalize_thinking_mode(job.gen.get("thinking_mode", "auto"))
            _, v2_stop = generate_v2(
                model,
                torch.tensor([ids_in], device=ARGS.device, dtype=torch.long),
                max_new_tokens=job.gen["max_new_tokens"],
                temperature=job.gen["temperature"],
                top_k=job.gen["top_k"],
                top_p=job.gen["top_p"],
                repetition_penalty=job.gen["repetition_penalty"],
                no_repeat_ngram_size=job.gen["no_repeat_ngram_size"],
                penalize_prompt=False,
                prev_assistant_turns=prev_asst,
                current_user_ids=cur_user_ids,
                thinking_mode=think_mode,
                has_native_think_tokens=bool(getattr(tok, "has_native_think_tokens", False)),
                device=ARGS.device,
                on_token=on_token,
            )
        else:
            model.generate(
                torch.tensor([ids_in], device=ARGS.device, dtype=torch.long),
                max_new_tokens=job.gen["max_new_tokens"],
                temperature=job.gen["temperature"],
                top_k=job.gen["top_k"],
                top_p=job.gen["top_p"],
                repetition_penalty=job.gen["repetition_penalty"],
                no_repeat_ngram_size=job.gen["no_repeat_ngram_size"],
                penalize_prompt=False,
                eos_id=tok.eos_id,
                device=ARGS.device,
                on_token=on_token,
            )
        dt = max(time.time() - t0, 1e-6)
        S["last_tps"] = len(produced) / dt
        S["served"] += 1

        if state["cut"] is None:
            keep = list(produced)
        else:
            keep = []
            for i, s in enumerate(state["texts"]):
                if len(s) <= state["cut"]:
                    keep = produced[:i + 1]
                else:
                    break

        if state["cut"] is not None:
            stop_reason = "turn"
        elif job.cancelled:
            stop_reason = "cancelled"
        elif (v2_stop == "eos") or (tok.eos_id in produced) or (len(produced) < job.gen["max_new_tokens"]):
            stop_reason = "eos"
        else:
            stop_reason = "max_tokens"
        think_open = ("<think>" in state["visible"]) and ("</think>" not in state["visible"])
        stats = {
            "gen_tokens": len(produced),
            "seconds": round(dt, 2),
            "tok_per_s": round(len(produced) / dt, 1),
            "prompt_tokens": len(ids_in),
            "finished": state["cut"] is not None,
            "cancelled": bool(job.cancelled),
            "stop_reason": stop_reason,
            "think_open": think_open,
            "model_id": slot.id,
            "model_label": slot.label,
        }

        saved, title_pending = _save_exchange(job, state["visible"], keep, stats)

        job.q.put(("done", {
            **stats,
            "text": state["visible"],
            "reply_ids": keep,
            "meta": _turn_meta(job, stats),
            "conversation_id": job.conv_id,
            "saved": bool(saved),
            "title_pending": bool(title_pending),
        }))
        job.done = True
    except Exception as exc:                                    # noqa: BLE001
        job.done = True
        job.q.put(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        S["worker_busy"] = False
        job.q.put(("__eof__", None))


def worker_loop(idx: int) -> None:
    while True:
        job = JOBS.get()
        try:
            if not job.cancelled:
                _run_job(job)
        finally:
            with _JOBS_LOCK:
                _JOBS_BY_ID.pop(job.id, None)
            JOBS.task_done()


# --------------------------------------------------------------------------- HTTP

app = FastAPI(title="RetNet 0.5B play", docs_url=None, redoc_url=None, openapi_url=None)
# 路由都挂在**内层 app**（裸路径）上，由 main() 按 --root_path 挂载到外层。
# 为什么不在装饰器里直接用 --root_path：装饰器在 **import 时**执行，
# 而 argparse 要等 main() —— 第一版就是这么炸的：
#   AttributeError: 'NoneType' object has no attribute 'root_path'
api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@api.get("/api/health")
def health():
    store = STORE
    models = _active_models()
    def_id = _default_model_id()
    def_slot = models[def_id]
    return {
        "ok": True,
        "model": def_slot.model_dir or str(getattr(ARGS, "model_dir", "")),
        "default_model": def_id,
        "models": [slot.public_info() for slot in models.values()],
        "device": getattr(ARGS, "device", "?"),
        "dtype": getattr(ARGS, "dtype", "?"),
        "params": int(def_slot.params or getattr(ARGS, "_params", 0) or 0),
        "workers": int(getattr(ARGS, "workers", 1) or 1),
        "queue": JOBS.qsize(),
        "generating": S["worker_busy"],
        "generating_for_s": round(time.time() - S["running_since"], 1) if S["worker_busy"] else 0,
        "served": S["served"],
        "rejected": S["rejected"],
        "cancelled": S["cancelled"],
        "titles_generated": S["titles"],
        "accounts": store is not None,
        "last_tok_per_s": round(S["last_tps"], 1),
        "uptime_s": round(time.time() - S["started"], 1),
        "context_max": int(def_slot.context_max or getattr(ARGS, "context", 2048) or 2048),
    }


# ---- 账号 -----------------------------------------------------------------

@api.get("/api/auth/me")
def auth_me(request: Request):
    return {"accounts": STORE is not None, "user": _current_user(request)}


@api.post("/api/auth/register")
async def auth_register(request: Request):
    if not _auth_rate_ok(_client_key(request)):
        S["rejected"] += 1
        return JSONResponse({"error": "尝试太频繁，请稍后再试"}, status_code=429)
    body, err = await _read_json(request)
    if err is not None:
        return err
    if STORE is None:
        return _account_unavailable()
    username = body.get("username")
    password = body.get("password")
    try:
        STORE.register(username, password)
        user, token = STORE.login(str(username).strip(), password)
    except StoreError as exc:
        S["rejected"] += 1
        return _store_error_response(exc)
    response = JSONResponse({"accounts": True, "user": user})
    _set_session_cookie(response, request, token)
    return response


@api.post("/api/auth/login")
async def auth_login(request: Request):
    if not _auth_rate_ok(_client_key(request)):
        S["rejected"] += 1
        return JSONResponse({"error": "尝试太频繁，请稍后再试"}, status_code=429)
    body, err = await _read_json(request)
    if err is not None:
        return err
    if STORE is None:
        return _account_unavailable()
    try:
        user, token = STORE.login(body.get("username"), body.get("password"))
    except StoreError as exc:
        S["rejected"] += 1
        return _store_error_response(exc)
    response = JSONResponse({"accounts": True, "user": user})
    _set_session_cookie(response, request, token)
    return response


@api.post("/api/auth/logout")
async def auth_logout(request: Request):
    if STORE is not None:
        STORE.logout(request.cookies.get(SESSION_COOKIE))
    response = JSONResponse({"ok": True})
    _clear_session_cookie(response, request)
    return response


# ---- 对话（需登录） --------------------------------------------------------

@api.get("/api/conversations")
def list_conversations(request: Request):
    user, err = _require_user(request)
    if err is not None:
        return err
    if STORE is None:
        return _account_unavailable()
    return {"conversations": STORE.list_conversations(user["id"])}


@api.post("/api/conversations")
async def create_conversation(request: Request):
    user, err = _require_user(request)
    if err is not None:
        return err
    if STORE is None:
        return _account_unavailable()
    body, err = await _read_json(request)
    if err is not None:
        return err
    system = body.get("system")
    if system is not None and not isinstance(system, str):
        return JSONResponse({"error": "system 必须是字符串"}, status_code=400)
    conv = STORE.create_conversation(user["id"], system=system)
    return {"conversation": conv}


@api.get("/api/conversations/{cid}")
def get_conversation(cid: str, request: Request):
    user, err = _require_user(request)
    if err is not None:
        return err
    if STORE is None:
        return _account_unavailable()
    got = STORE.get_conversation(user["id"], cid)
    if got is None:
        return JSONResponse({"error": "对话不存在"}, status_code=404)
    conv, messages = got
    return {"conversation": conv, "messages": messages}


@api.post("/api/conversations/import")
async def import_conversation(request: Request):
    """从「数据版」对话记录文件恢复一个新对话（见 docs/DEPLOY.md 的导出格式）。

    只接受 JSON 数据版（纯文本导出只用于阅读，不能恢复）。服务端只做校验 + 落库；
    顶层 ``params`` / ``model`` 由前端读出来套用到设置面板。
    """
    user, err = _require_user(request)
    if err is not None:
        return err
    if STORE is None:
        return _account_unavailable()
    body, err = await _read_json(request)
    if err is not None:
        return err
    if body.get("format") != "retnet-play-conversation":
        return JSONResponse({"error": "不是数据版对话记录文件（缺少 format 标记）"}, status_code=400)
    try:
        raw_version = body.get("version")
        if not isinstance(raw_version, int) or isinstance(raw_version, bool):
            raise ValueError
        version = raw_version
    except (TypeError, ValueError):
        return JSONResponse({"error": "数据版对话记录缺少 version"}, status_code=400)
    if version != 1:
        return JSONResponse({"error": f"不支持的数据版版本：{version}"}, status_code=400)
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list):
        return JSONResponse({"error": "缺少 messages 数组"}, status_code=400)
    if len(raw_messages) > MAX_IMPORT_MESSAGES:
        return JSONResponse({"error": f"对话记录太长（最多 {MAX_IMPORT_MESSAGES} 条消息）"}, status_code=400)
    conv_meta = body.get("conversation")
    if conv_meta is None:
        conv_meta = {}
    if not isinstance(conv_meta, dict):
        return JSONResponse({"error": "conversation 必须是 JSON 对象"}, status_code=400)
    title = conv_meta.get("title")
    system = conv_meta.get("system")
    if title is not None and not isinstance(title, str):
        return JSONResponse({"error": "title 必须是字符串"}, status_code=400)
    if system is not None and not isinstance(system, str):
        return JSONResponse({"error": "system 必须是字符串"}, status_code=400)
    try:
        conv, messages = STORE.import_conversation(user["id"], title, system, raw_messages)
    except StoreError as exc:
        S["rejected"] += 1
        return _store_error_response(exc)
    return {"conversation": conv, "messages": messages}


@api.patch("/api/conversations/{cid}")
async def patch_conversation(cid: str, request: Request):
    user, err = _require_user(request)
    if err is not None:
        return err
    if STORE is None:
        return _account_unavailable()
    body, err = await _read_json(request)
    if err is not None:
        return err
    raw = body.get("title")
    if not isinstance(raw, str):
        return JSONResponse({"error": "title 必须是字符串"}, status_code=400)
    title = clean_title(raw)
    if not title:
        return JSONResponse({"error": "标题不能为空"}, status_code=400)
    conv = STORE.rename_conversation(user["id"], cid, title)
    if conv is None:
        return JSONResponse({"error": "对话不存在"}, status_code=404)
    return {"conversation": conv}


@api.delete("/api/conversations/{cid}")
def delete_conversation(cid: str, request: Request):
    user, err = _require_user(request)
    if err is not None:
        return err
    if STORE is None:
        return _account_unavailable()
    if not STORE.delete_conversation(user["id"], cid):
        return JSONResponse({"error": "对话不存在"}, status_code=404)
    return {"ok": True}


# ---- 聊天 -----------------------------------------------------------------

def _check_token(request: Request) -> None:
    if not getattr(ARGS, "token", None):
        return
    got = request.query_params.get("t") or request.headers.get("x-auth-token") or ""
    if got != ARGS.token:
        S["rejected"] += 1
        raise PermissionError("口令不对")


def _num(body: dict, key: str, default, cast, lo, hi):
    """从请求体里安全取一个数字参数：缺省/空串用默认值，显式给了但类型不对 → 400。

    公网端点会收到各种垃圾 JSON（字符串、对象、数组塞进数字字段）；这里统一挡成 400，
    绝不能让 ``int()`` / ``float()`` 在 async 路由里冒成 500。
    """
    value = body.get(key)
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{key} 必须是数字")
    try:
        return cast(_clamp(cast(value), lo, hi))
    except (TypeError, ValueError):
        raise ValueError(f"{key} 必须是数字") from None


def _parse_body(
    body: dict,
    *,
    conv: dict | None = None,
    user_id: int | None = None,
    db_history: list | None = None,
) -> tuple[Job | None, JSONResponse | None]:
    prompt = body.get("prompt")
    prompt = prompt.strip()[:MAX_PROMPT_CHARS] if isinstance(prompt, str) else ""
    if not prompt:
        return None, JSONResponse({"error": "prompt 为空"}, status_code=400)

    system_raw = body.get("system")
    if system_raw is not None and not isinstance(system_raw, (str, int, float)):
        return None, JSONResponse({"error": "system 必须是字符串"}, status_code=400)
    system = str(system_raw or "").strip()[:MAX_SYSTEM_CHARS] or None

    model_raw = body.get("model")
    if model_raw is not None and not isinstance(model_raw, str):
        return None, JSONResponse({"error": "model 必须是字符串"}, status_code=400)
    requested_model = (model_raw or "").strip() or None
    slot = _resolve_slot(requested_model)
    if slot is None:
        return None, JSONResponse({"error": f"未知模型：{requested_model}"}, status_code=400)

    if conv is not None:
        # 登录用户：多轮上下文由服务端从库里重建，不信任前端回传的 history
        history = list(db_history or [])
    else:
        history = []
        raw_history = body.get("history")
        if raw_history is not None and not isinstance(raw_history, list):
            return None, JSONResponse({"error": "history 必须是数组"}, status_code=400)
        # 取消旧版 8 轮硬截断：放宽到 64 轮，由服务端按 2k/4k token 预算动态裁剪
        for h in (raw_history or [])[-64:]:
            if not isinstance(h, dict):
                continue                       # 历史只是可选上下文：坏条目跳过，不拒绝整轮
            u_text = h.get("user")
            ids = h.get("reply_ids")
            a_text = h.get("assistant")
            h_model = h.get("model")
            if not isinstance(u_text, str) or not u_text.strip():
                continue
            clean_ids = None
            if isinstance(ids, list) and ids:
                try:
                    clean_ids = [int(i) for i in ids][:4096]
                except (TypeError, ValueError):
                    clean_ids = None
            clean_a = a_text[:4096] if isinstance(a_text, str) and a_text.strip() else None
            if not clean_ids and not clean_a:
                continue
            history.append({
                "user": u_text[:MAX_PROMPT_CHARS],
                "assistant": clean_a,
                "reply_ids": clean_ids,
                "model": str(h_model) if isinstance(h_model, str) and h_model.strip() else None,
            })

    think_raw = body.get("thinking_mode")
    if think_raw is not None and not isinstance(think_raw, str):
        return None, JSONResponse({"error": "thinking_mode 必须是字符串"}, status_code=400)
    if think_raw is not None and think_raw.strip() and think_raw.strip().lower() not in THINK_MODES:
        return None, JSONResponse({"error": f"无效 thinking_mode：{think_raw}（可选：{'/'.join(THINK_MODES)}）"}, status_code=400)
    thinking_mode = normalize_thinking_mode(think_raw)

    try:
        ctx_max = int(slot.context_max or getattr(ARGS, "context", 2048))
        ctx = _num(body, "context", ctx_max, int, 256, ctx_max)
        default_max_new = 1024 if slot.kind == "v2" else 512
        slot_max_new_hard = MAX_NEW_HARD if slot.kind == "v2" else 1024
        gen = {
            "max_new_tokens": _num(body, "max_new_tokens", default_max_new, int, 16, slot_max_new_hard),
            "temperature": float(_num(body, "temperature", 0.7, float, 0.05, 1.5)),
            "top_p": float(_num(body, "top_p", 0.9, float, 0.05, 1.0)),
            "top_k": _num(body, "top_k", 40, int, 1, 200),
            "repetition_penalty": float(_num(body, "repetition_penalty", 1.1, float, 1.0, 1.5)),
            "no_repeat_ngram_size": _num(body, "no_repeat_ngram_size", 4, int, 0, 12),
            "thinking_mode": thinking_mode,
        }
    except ValueError as exc:
        return None, JSONResponse({"error": str(exc)}, status_code=400)
    if gen["max_new_tokens"] > ctx - 64:
        gen["max_new_tokens"] = max(16, ctx - 64)
    return Job(
        prompt=prompt,
        system=system,
        history=history,
        gen=gen,
        context=ctx,
        model_id=slot.id,
        kind="chat",
        user_id=user_id if conv is not None else None,
        conv_id=conv["id"] if conv is not None else None,
    ), None


@api.post("/api/chat")
async def chat(request: Request):
    try:
        _check_token(request)
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=401)

    # 坏请求体必须挡成 400，不能让它冒成 500 —— 公网端点会收到各种垃圾
    # （实测过一次：客户端 JSON 被 shell 拆碎 → JSONDecodeError → 500）
    body, err = await _read_json(request)
    if err is not None:
        S["rejected"] += 1
        return err

    conv, user_id, db_history = None, None, None
    cid = body.get("conversation_id")
    if cid is not None and not isinstance(cid, str):
        return JSONResponse({"error": "conversation_id 必须是字符串"}, status_code=400)
    if cid:
        if STORE is None:
            return _account_unavailable()
        user, err = _require_user(request)
        if err is not None:
            return err
        got = STORE.get_conversation(user["id"], cid)
        if got is None:
            return JSONResponse({"error": "对话不存在"}, status_code=404)
        conv = got[0]
        user_id = user["id"]
        db_history = STORE.history_turns(user["id"], cid, 64)

    job, err = _parse_body(body, conv=conv, user_id=user_id, db_history=db_history)
    if err is not None:
        return err

    ip = request.client.host if request.client else "?"
    now = time.time()
    with _hit_lock:
        last = _last_hit.get(ip, 0.0)
        if now - last < ARGS.min_interval:
            S["rejected"] += 1
            return JSONResponse({"error": f"太频繁了，{ARGS.min_interval:.1f} 秒内只允许一次"},
                                status_code=429)
        _last_hit[ip] = now

    if JOBS.qsize() >= ARGS.max_waiting:
        S["rejected"] += 1
        return JSONResponse({"error": "排队的人太多了，稍后再试"}, status_code=503)
    # ⚠️ 位置必须在 put **之前**算，而且要算上"正在生成的那个"：
    # worker 取任务极快，put 之后 qsize 常常是 1，于是后到的人总以为自己排第一，
    # 排队提示永远不显示（实测踩到）。ahead = 队列里现有的 + 正在生成的那一个。
    ahead = JOBS.qsize() + (1 if S["worker_busy"] else 0)
    with _JOBS_LOCK:
        _JOBS_BY_ID[job.id] = job
    JOBS.put(job)
    position = ahead + 1          # 1 = 下一个就轮到你

    def event_stream():
        # 客户端拿到 job id 后，点「停止」可以直接调 /api/cancel 让 worker 在下一个 token 收手
        yield _sse({"type": "job", "id": job.id})
        if position > 1:
            yield _sse({"type": "queue", "position": position,
                        "ahead": position - 1,
                        "message": f"前面还有 {position - 1} 位，排队中…"})
        try:
            while True:
                kind, payload = job.q.get()
                if kind == "__eof__":
                    break
                if kind == "delta":
                    yield _sse({"type": "delta", "text": payload})
                elif kind == "done":
                    yield _sse({"type": "done", **payload})
                elif kind == "error":
                    yield _sse({"type": "error", "message": payload})
        finally:
            # 客户端断开/取消：运行中的任务在 on_token 里检查 cancelled，下一个 token 就会停；
            # 还没开始的任务由 worker 直接跳过。正常完成的 job 不要计入 cancelled。
            if not job.cancelled and not job.done:
                job.mark_cancelled()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@api.post("/api/cancel")
async def cancel(request: Request):
    """取消一个正在生成/排队的任务（前端点「停止」或页面关闭时调用）。"""
    try:
        _check_token(request)
    except PermissionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=401)
    body, err = await _read_json(request)
    if err is not None:
        return JSONResponse({"error": "请求体不是合法 JSON"}, status_code=400)
    jid = str(body.get("id") or "")
    if not jid:
        return JSONResponse({"error": "缺少任务 id"}, status_code=400)
    with _JOBS_LOCK:
        job = _JOBS_BY_ID.get(jid)
    if job is None:                       # 已完成/已取消：幂等成功，不报错
        return {"ok": True, "found": False, "id": jid}
    job.mark_cancelled()
    return {"ok": True, "found": True, "id": jid}


def _sse(obj: dict) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


@api.get("/")
def index():
    return HTMLResponse((Path(__file__).parent / "index.html").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- 启动

def main() -> None:
    global ARGS
    ap = argparse.ArgumentParser(description="RetNet 0.5B 聊天服务（支持 v21.3-chat 与 SWA-RetNet-v2 双模型热切换）")
    ap.add_argument("--model_dir", default="checkpoints/posttrain/chat_main_v211_replay")
    ap.add_argument("--tokenizer", default=str(ROOT / "data_cache/chat_pack_v13/bpe_tokenizer.json"))
    ap.add_argument("--v2_model_dir", default="", help="可选：RetNet-v2 (SWA-RetNet) 模型目录，启用双模型切换")
    ap.add_argument("--v2_tokenizer", default="", help="RetNet-v2 的 32k tokenizer_32k.json 路径")
    ap.add_argument("--v2_context", type=int, default=4096, help="RetNet-v2 最大上下文（默认 4096）")
    ap.add_argument("--default_model", default="auto", choices=["auto", "v2", "v21"], help="默认模型（auto 优先 v2）")
    ap.add_argument("--host", default="127.0.0.1", help="默认只监听本机；公网走 cloudflared 隧道")
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--root_path", default="/play", help="应用挂载路径，例如 /play")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--context", type=int, default=2048, help="最大上下文（模型窗口）")
    ap.add_argument("--workers", type=int, default=1, help="并发生成数；3070 上建议 1")
    ap.add_argument("--max_waiting", type=int, default=8, help="排队上限，超过直接 503")
    ap.add_argument("--min_interval", type=float, default=1.0,
                    help="同一 IP 两次请求的最小间隔秒数（防刷；压测时调小）")
    ap.add_argument("--token", default=None, help="设置后 /api/* 需要 ?t= 或 X-Auth-Token")
    ap.add_argument("--warmup", action="store_true", help="启动后跑一次 8 token 生成，报出 tok/s")
    ap.add_argument("--accounts_db", default=str(ROOT / "logs" / "play_accounts.db"),
                    help="账号/聊天记录 SQLite 路径（默认 logs/play_accounts.db）")
    ap.add_argument("--auth_max_attempts", type=int, default=20,
                    help="每个 IP 每个窗口内允许的登录/注册尝试次数")
    ap.add_argument("--auth_window", type=float, default=300.0, help="登录/注册限流窗口（秒）")
    ARGS = ap.parse_args()
    ARGS.root_path = ("/" + ARGS.root_path.strip("/")) if ARGS.root_path.strip("/") else ""

    import os
    if ARGS.token is None:
        ARGS.token = os.environ.get("RETNET_PLAY_TOKEN") or None
    if ARGS.device == "auto":
        ARGS.device = "cuda" if torch.cuda.is_available() else "cpu"

    # 账号库先于模型初始化：路径/权限有问题要立刻报错，而不是等 40 s 模型加载完。
    store = init_store(ARGS.accounts_db)
    print(f"[serve] 账号库 {store.path}", flush=True)

    # 挂载：--root_path /play ⇒ /play/api/chat、/play/ 都在内层 app 上；
    # 同时把根路径 302 到 /play/，否则朋友只输域名会看到 404。
    app.mount(ARGS.root_path or "/", api)
    if ARGS.root_path:
        app.add_api_route("/", lambda: RedirectResponse(url=ARGS.root_path + "/"), methods=["GET"])

    from retnet.tokenizer import BPETokenizer
    from retnet_hf.modeling_retnet import RetNetForCausalLM

    S["models"] = {}
    t0 = time.time()
    # Optional RetNet-v2 (SWA-RetNet 513M, 4k O(1) memory)
    if ARGS.v2_model_dir and Path(ARGS.v2_model_dir).exists() and ARGS.v2_tokenizer and Path(ARGS.v2_tokenizer).exists():
        tv2 = time.time()
        v2_model = load_v2_model(ARGS.v2_model_dir, dtype=ARGS.dtype, device=ARGS.device)
        v2_tok = RetNetV2TokenizerAdapter(ARGS.v2_tokenizer)
        v2_params = sum(p.numel() for p in set(v2_model.parameters()))
        v2_meta_path = Path(ARGS.v2_model_dir) / "sft_meta.json"
        v2_meta = json.loads(v2_meta_path.read_text(encoding="utf-8")) if v2_meta_path.exists() else {}
        v2_is_tide = bool(v2_meta.get("supports_thinking")) or str(v2_meta.get("version", "")).startswith("sft_v3")
        S["models"]["v2"] = ModelSlot(
            id="v2",
            label="汐 / Tide (SWA-RetNet 0.5B · 4k)" if v2_is_tide else "SWA-RetNet-v2 (0.5B · 4k)",
            kind="v2",
            model=v2_model,
            tok=v2_tok,
            model_dir=str(ARGS.v2_model_dir),
            params=v2_params,
            context_max=int(ARGS.v2_context or 4096),
            default_system=TIDE_DEFAULT_SYSTEM if v2_is_tide else V2_DEFAULT_SYSTEM,
            description=(
                "汐 / Tide（513M SWA-RetNet-v2 SFT v3）：4k O(1) 显存，支持 5 档可控思考（关闭/自动/轻/中/深）与轻松幽默朋友感。"
                if v2_is_tide
                else "新版 513M SWA-RetNet（19 层多尺度门控 Delta-Retention + 5 层局部 SWA W=512），严格 O(1) 显存，原生 4k 中英自然对话、信息覆盖与纠错。"
            ),
            supports_thinking=v2_is_tide,
        )
        print(f"[serve] 模型[v2] {ARGS.v2_model_dir}  {v2_params/1e6:.2f}M 参数  "
              f"{ARGS.device}/{ARGS.dtype}  加载 {time.time()-tv2:.1f}s", flush=True)

    # Legacy v21.3-chat (504M RetNet, 2k)
    if ARGS.model_dir and Path(ARGS.model_dir).exists():
        tv1 = time.time()
        model = RetNetForCausalLM.from_pretrained(ARGS.model_dir)
        if ARGS.dtype == "bf16":
            model = model.to(torch.bfloat16)
        if getattr(model.config, "gla_rank", 0):
            from retnet_hf.gla_train_patch import pin_gates_fp32
            pin_gates_fp32(model)
        model = model.to(ARGS.device).eval()
        tok_v1 = BPETokenizer.load(ARGS.tokenizer)
        v1_params = sum(p.numel() for p in set(model.parameters()))
        S["models"]["v21"] = ModelSlot(
            id="v21",
            label="v21.3-chat (0.5B · 2k 旧版)",
            kind="v1",
            model=model,
            tok=tok_v1,
            model_dir=str(ARGS.model_dir),
            params=v1_params,
            context_max=int(ARGS.context or 2048),
            default_system=V1_DEFAULT_SYSTEM,
            description="旧版 504M 标量 RetNet（2k 窗口，仅保留作对照）。",
        )
        S["model"], S["tok"] = model, tok_v1
        ARGS._params = v1_params   # noqa: SLF001
        print(f"[serve] 模型[v21] {ARGS.model_dir}  {v1_params/1e6:.2f}M 参数  "
              f"{ARGS.device}/{ARGS.dtype}  加载 {time.time()-tv1:.1f}s", flush=True)

    if not S["models"]:
        raise RuntimeError("没有可用模型：请检查 --model_dir 或 --v2_model_dir")

    if ARGS.default_model in S["models"]:
        S["default_model"] = ARGS.default_model
    elif "v2" in S["models"]:
        S["default_model"] = "v2"
    else:
        S["default_model"] = next(iter(S["models"].keys()))

    def_slot = S["models"][S["default_model"]]
    if S["model"] is None:
        S["model"], S["tok"] = def_slot.model, def_slot.tok
        ARGS._params = def_slot.params   # noqa: SLF001

    for i in range(ARGS.workers):
        threading.Thread(target=worker_loop, args=(i,), daemon=True).start()

    if _generate_title is None:
        print("[serve] ⚠️ 未找到 serve/play_titles.py：标题将退化为用户首句截断", flush=True)
    print(f"[serve] 就绪（默认={S['default_model']}，已加载={list(S['models'].keys())}，总耗时 {time.time()-t0:.1f}s）", flush=True)
    print(f"[serve] http://{ARGS.host}:{ARGS.port}{ARGS.root_path}/"
          f"  口令={'开' if ARGS.token else '关'}  worker={ARGS.workers}"
          f"  排队上限={ARGS.max_waiting}", flush=True)

    if ARGS.warmup:
        job = Job(prompt="你好", system=None, history=[],
                  gen={"max_new_tokens": 8, "temperature": 0.7, "top_p": 0.9, "top_k": 40,
                       "repetition_penalty": 1.1, "no_repeat_ngram_size": 4},
                  context=ARGS.context)
        JOBS.put(job)
        while True:
            kind, payload = job.q.get()
            if kind == "__eof__":
                break
            if kind == "done":
                print(f"[serve] 预热完成 {payload['tok_per_s']} tok/s", flush=True)
            elif kind == "error":
                print(f"[serve] 预热失败 {payload}", flush=True)

    import uvicorn
    uvicorn.run(app, host=ARGS.host, port=ARGS.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
