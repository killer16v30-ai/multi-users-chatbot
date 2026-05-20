"""멀티유저 RAG 챗봇 — user 테이블 로그인 + Supabase 세션/벡터 저장."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from postgrest.exceptions import APIError
from supabase import Client, create_client

SQL_SETUP_PATH = Path(__file__).resolve().parent / "multi-users-ref.sql"
USER_TABLE = "user"

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"
LOG_DIR = REPO_ROOT / "logs"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
EMBED_BATCH_SIZE = 10
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
RAG_TOP_K = 10
APP_TITLE = "재정경제부 RAG 챗봇"

ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""


def _setup_logging() -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.WARNING)
    stream_handler.setFormatter(fmt)
    root.addHandler(stream_handler)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logging.WARNING)
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError:
        pass  # Streamlit Cloud 등 읽기 전용 환경에서는 파일 로그 생략

    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return logging.getLogger("multiusers")


logger = _setup_logging()


def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _config_value(key: str) -> str:
    """Streamlit Cloud secrets 우선, 없으면 .env / 환경변수."""
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:  # noqa: BLE001
        pass
    return os.getenv(key, "").strip()


def _env_status() -> dict[str, str]:
    return {
        "OPENAI_API_KEY": _config_value("OPENAI_API_KEY"),
        "SUPABASE_URL": _config_value("SUPABASE_URL"),
        "SUPABASE_ANON_KEY": _config_value("SUPABASE_ANON_KEY"),
    }


def _missing_keys(env: dict[str, str]) -> list[str]:
    return [k for k, v in env.items() if not v]


def _get_supabase(env: dict[str, str]) -> Client | None:
    if _missing_keys(env):
        return None
    return create_client(env["SUPABASE_URL"], env["SUPABASE_ANON_KEY"])


def _get_llm(api_key: str, temperature: float = 0.7) -> ChatOpenAI:
    return ChatOpenAI(model=MODEL_NAME, temperature=temperature, api_key=api_key)


def _get_embeddings(api_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(api_key=api_key)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def _verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:  # noqa: BLE001
        return False


def _current_user_id() -> str | None:
    return st.session_state.get("current_user_id")


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if m.get("role") == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def _build_rag_messages(
    question: str,
    context: str,
    memory_text: str,
) -> list[SystemMessage | HumanMessage]:
    sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context}
"""
    return [SystemMessage(content=sys), HumanMessage(content=question)]


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = remove_separators(str(getattr(out, "content", out) or ""))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def _generate_session_title(llm: ChatOpenAI, user_q: str, assistant_a: str) -> str:
    prompt = (
        "다음 첫 질문과 답변을 한 줄로 요약한 세션 제목을 한국어로 작성하세요. "
        "20자 내외, 따옴표나 설명 없이 제목만 출력하세요.\n\n"
        f"질문: {user_q[:500]}\n답변: {assistant_a[:800]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        title = str(getattr(out, "content", out) or "").strip().strip("\"'")
        return title[:80] if title else "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Title generation failed: %s", exc)
        return user_q[:40] or "새 세션"


def _is_schema_missing_error(exc: BaseException) -> bool:
    if not isinstance(exc, APIError):
        return False
    payload = exc.args[0] if exc.args else {}
    if not isinstance(payload, dict):
        return False
    code = str(payload.get("code", ""))
    message = str(payload.get("message", "")).lower()
    return code == "PGRST205" or "could not find the table" in message


def _verify_schema(sb: Client) -> bool:
    try:
        sb.table(USER_TABLE).select("id").limit(1).execute()
        sb.table("chat_sessions").select("id, user_id").limit(1).execute()
        return True
    except APIError as exc:
        if _is_schema_missing_error(exc):
            return False
        raise


def _render_schema_setup_help() -> None:
    st.error(
        "**Supabase DB에 멀티유저 테이블이 없습니다.** "
        "아래 SQL을 Supabase 대시보드에서 한 번 실행해야 앱이 동작합니다."
    )
    st.markdown(
        """
1. [Supabase Dashboard](https://supabase.com/dashboard) → 프로젝트 선택  
2. 왼쪽 **SQL Editor** → **New query**  
3. 아래 SQL 파일 내용을 **전체 복사·붙여넣기** 후 **Run**  
4. 실행 후 **Settings → API → Reload schema** (또는 1~2분 대기)  
5. 이 Streamlit 앱을 **새로고침** (Rerun)
"""
    )
    st.code(f"{SQL_SETUP_PATH}", language="text")
    if SQL_SETUP_PATH.is_file():
        with st.expander("실행할 SQL 미리보기 (multi-users-ref.sql)", expanded=False):
            st.code(SQL_SETUP_PATH.read_text(encoding="utf-8"), language="sql")
    else:
        st.warning(f"SQL 파일을 찾을 수 없습니다: `{SQL_SETUP_PATH}`")


def _session_owned(sb: Client, session_id: str, user_id: str) -> bool:
    resp = (
        sb.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    return bool(resp.data)


def _fetch_sessions(sb: Client, user_id: str) -> list[dict[str, Any]]:
    resp = (
        sb.table("chat_sessions")
        .select("id, title, created_at, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return list(resp.data or [])


def _fetch_messages(sb: Client, session_id: str, user_id: str) -> list[dict[str, str]]:
    resp = (
        sb.table("chat_messages")
        .select("role, content")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .order("message_order")
        .execute()
    )
    return [{"role": r["role"], "content": r["content"]} for r in (resp.data or [])]


def _fetch_vector_file_names(sb: Client, session_id: str) -> list[str]:
    if not _session_owned(sb, session_id, _current_user_id() or ""):
        return []
    resp = (
        sb.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .execute()
    )
    names = sorted({r["file_name"] for r in (resp.data or []) if r.get("file_name")})
    return names


def _delete_messages(sb: Client, session_id: str, user_id: str) -> None:
    sb.table("chat_messages").delete().eq("session_id", session_id).eq(
        "user_id", user_id
    ).execute()


def _insert_messages(
    sb: Client, session_id: str, user_id: str, messages: list[dict[str, str]]
) -> None:
    if not messages:
        return
    rows = [
        {
            "session_id": session_id,
            "user_id": user_id,
            "role": m["role"],
            "content": m["content"],
            "message_order": idx,
        }
        for idx, m in enumerate(messages)
    ]
    sb.table("chat_messages").insert(rows).execute()


def _update_session_timestamp(
    sb: Client, session_id: str, user_id: str, title: str | None = None
) -> None:
    payload: dict[str, Any] = {"updated_at": _utc_now_iso()}
    if title:
        payload["title"] = title
    sb.table("chat_sessions").update(payload).eq("id", session_id).eq(
        "user_id", user_id
    ).execute()


def _copy_vectors_to_session(
    sb: Client,
    source_session_id: str,
    target_session_id: str,
    user_id: str,
) -> None:
    if not _session_owned(sb, source_session_id, user_id):
        return
    resp = (
        sb.table("vector_documents")
        .select("file_name, content, embedding, metadata")
        .eq("session_id", source_session_id)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(
            {
                "session_id": target_session_id,
                "file_name": row["file_name"],
                "content": row["content"],
                "embedding": row["embedding"],
                "metadata": row.get("metadata") or {},
            }
        )
        if len(batch) >= EMBED_BATCH_SIZE:
            sb.table("vector_documents").insert(batch).execute()
            batch = []
    if batch:
        sb.table("vector_documents").insert(batch).execute()


def _store_pdf_vectors(
    sb: Client,
    session_id: str,
    uploaded_files: list[Any],
    api_key: str,
    user_id: str,
) -> list[str]:
    if not _session_owned(sb, session_id, user_id):
        raise ValueError("현재 사용자의 세션이 아닙니다.")

    embeddings = _get_embeddings(api_key)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    processed_names: list[str] = []

    for uf in uploaded_files:
        file_name = Path(uf.name).name
        suffix = Path(uf.name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            docs = PyPDFLoader(tmp_path).load()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not docs:
            continue

        for doc in docs:
            doc.metadata["file_name"] = file_name

        splits = splitter.split_documents(docs)
        if not splits:
            continue

        for i in range(0, len(splits), EMBED_BATCH_SIZE):
            batch_docs = splits[i : i + EMBED_BATCH_SIZE]
            texts = [d.page_content for d in batch_docs]
            vectors = embeddings.embed_documents(texts)
            rows = []
            for doc, vec in zip(batch_docs, vectors, strict=True):
                rows.append(
                    {
                        "session_id": session_id,
                        "file_name": file_name,
                        "content": doc.page_content,
                        "embedding": vec,
                        "metadata": {
                            **(doc.metadata or {}),
                            "file_name": file_name,
                        },
                    }
                )
            sb.table("vector_documents").insert(rows).execute()

        processed_names.append(file_name)

    return processed_names


def _match_documents_rpc(
    sb: Client,
    session_id: str,
    query: str,
    api_key: str,
    user_id: str,
    k: int = RAG_TOP_K,
) -> list[Document]:
    if not _session_owned(sb, session_id, user_id):
        return []

    embeddings = _get_embeddings(api_key)
    query_vec = embeddings.embed_query(query)
    try:
        resp = sb.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_vec,
                "match_count": k,
                "filter_session_id": session_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in resp.data or []:
            docs.append(
                Document(
                    page_content=row.get("content") or "",
                    metadata={
                        "file_name": row.get("file_name"),
                        "similarity": row.get("similarity"),
                        **(row.get("metadata") or {}),
                    },
                )
            )
        return docs
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC match failed, fallback filter: %s", exc)
        return _match_documents_fallback(sb, session_id, query, api_key, user_id, k)


def _match_documents_fallback(
    sb: Client,
    session_id: str,
    query: str,
    api_key: str,
    user_id: str,
    k: int,
) -> list[Document]:
    if not _session_owned(sb, session_id, user_id):
        return []

    resp = (
        sb.table("vector_documents")
        .select("content, file_name, metadata, embedding")
        .eq("session_id", session_id)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return []

    embeddings = _get_embeddings(api_key)
    q_vec = embeddings.embed_query(query)

    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    scored: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        emb = row.get("embedding")
        if isinstance(emb, str):
            continue
        if not emb:
            continue
        score = _cosine(q_vec, emb)
        scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)

    docs: list[Document] = []
    for _, row in scored[:k]:
        docs.append(
            Document(
                page_content=row.get("content") or "",
                metadata={
                    "file_name": row.get("file_name"),
                    **(row.get("metadata") or {}),
                },
            )
        )
    return docs


def _ensure_session_id(sb: Client, user_id: str, llm: ChatOpenAI | None = None) -> str:
    if st.session_state.current_session_id:
        sid = st.session_state.current_session_id
        if _session_owned(sb, sid, user_id):
            return sid
        st.session_state.current_session_id = None

    title = "임시 세션"
    history = st.session_state.chat_history
    if len(history) >= 2 and llm:
        first_user = next((m["content"] for m in history if m["role"] == "user"), "")
        first_asst = next((m["content"] for m in history if m["role"] == "assistant"), "")
        if first_user and first_asst:
            title = _generate_session_title(llm, first_user, first_asst)

    new_id = str(uuid.uuid4())
    sb.table("chat_sessions").insert(
        {
            "id": new_id,
            "user_id": user_id,
            "title": title,
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
        }
    ).execute()
    st.session_state.current_session_id = new_id
    return new_id


def _persist_current_session(
    sb: Client,
    user_id: str,
    *,
    llm: ChatOpenAI | None = None,
    new_title: str | None = None,
) -> str:
    session_id = _ensure_session_id(sb, user_id, llm)
    _delete_messages(sb, session_id, user_id)
    _insert_messages(sb, session_id, user_id, st.session_state.chat_history)
    _update_session_timestamp(sb, session_id, user_id, title=new_title)
    st.session_state.sessions_cache = _fetch_sessions(sb, user_id)
    return session_id


def _insert_new_saved_session(sb: Client, user_id: str, llm: ChatOpenAI) -> str | None:
    history = st.session_state.chat_history
    if len(history) < 2:
        st.sidebar.warning("첫 질문과 답변이 있어야 세션을 저장할 수 있습니다.")
        return None

    first_user = next((m["content"] for m in history if m["role"] == "user"), "")
    first_asst = next((m["content"] for m in history if m["role"] == "assistant"), "")
    if not first_user or not first_asst:
        st.sidebar.warning("첫 질문과 답변을 찾을 수 없습니다.")
        return None

    title = _generate_session_title(llm, first_user, first_asst)
    new_id = str(uuid.uuid4())
    sb.table("chat_sessions").insert(
        {
            "id": new_id,
            "user_id": user_id,
            "title": title,
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
        }
    ).execute()
    _insert_messages(sb, new_id, user_id, history)

    old_id = st.session_state.current_session_id
    if old_id and _session_owned(sb, old_id, user_id):
        _copy_vectors_to_session(sb, old_id, new_id, user_id)
    st.session_state.current_session_id = new_id
    st.session_state.sessions_cache = _fetch_sessions(sb, user_id)
    return new_id


def _load_session_into_ui(sb: Client, session_id: str, user_id: str) -> None:
    if not _session_owned(sb, session_id, user_id):
        st.sidebar.error("선택한 세션에 접근할 수 없습니다.")
        return
    messages = _fetch_messages(sb, session_id, user_id)
    file_names = _fetch_vector_file_names(sb, session_id)
    st.session_state.current_session_id = session_id
    st.session_state.chat_history = messages
    st.session_state.conversation_memory = messages[-50:]
    st.session_state.processed_names = file_names
    st.session_state.selected_session_id = session_id


def _delete_session_from_db(sb: Client, session_id: str, user_id: str) -> None:
    sb.table("chat_sessions").delete().eq("id", session_id).eq("user_id", user_id).execute()


def _clear_screen_state() -> None:
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_names = []
    st.session_state.current_session_id = None
    st.session_state.selected_session_id = None


def _init_session_state() -> None:
    defaults = {
        "chat_history": [],
        "conversation_memory": [],
        "processed_names": [],
        "current_session_id": None,
        "selected_session_id": None,
        "sessions_cache": [],
        "last_dropdown_session": None,
        "current_user_id": None,
        "current_login_id": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_header() -> None:
    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
""",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            f"""
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">재정경제부</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()


def _register_user(sb: Client, login_id: str, password: str) -> tuple[bool, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요."
    if len(password) < 4:
        return False, "비밀번호는 4자 이상이어야 합니다."

    existing = (
        sb.table(USER_TABLE).select("id").eq("login_id", login_id).limit(1).execute()
    )
    if existing.data:
        return False, "이미 사용 중인 아이디입니다."

    try:
        sb.table(USER_TABLE).insert(
            {
                "login_id": login_id,
                "password_hash": _hash_password(password),
            }
        ).execute()
    except APIError as exc:
        logger.warning("회원가입 실패: %s", exc)
        return False, f"회원가입 중 오류가 발생했습니다: {exc}"
    return True, "회원가입이 완료되었습니다. 로그인해 주세요."


def _login_user(sb: Client, login_id: str, password: str) -> tuple[bool, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요."

    resp = (
        sb.table(USER_TABLE)
        .select("id, login_id, password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return False, "아이디 또는 비밀번호가 올바르지 않습니다."

    row = rows[0]
    if not _verify_password(password, row["password_hash"]):
        return False, "아이디 또는 비밀번호가 올바르지 않습니다."

    st.session_state.current_user_id = row["id"]
    st.session_state.current_login_id = row["login_id"]
    _clear_screen_state()
    st.session_state.sessions_cache = []
    st.session_state.last_dropdown_session = None
    return True, f"환영합니다, {row['login_id']}님!"


def _logout_user() -> None:
    st.session_state.current_user_id = None
    st.session_state.current_login_id = None
    _clear_screen_state()
    st.session_state.sessions_cache = []
    st.session_state.last_dropdown_session = None


def _render_auth_screen(sb: Client) -> None:
    st.markdown("### 로그인 / 회원가입")
    tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

    with tab_login:
        login_id = st.text_input("아이디", key="auth_login_id")
        password = st.text_input("비밀번호", type="password", key="auth_login_pw")
        if st.button("로그인", type="primary", key="btn_login"):
            ok, msg = _login_user(sb, login_id, password)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with tab_signup:
        new_id = st.text_input("새 아이디", key="auth_signup_id")
        new_pw = st.text_input("비밀번호", type="password", key="auth_signup_pw")
        new_pw2 = st.text_input("비밀번호 확인", type="password", key="auth_signup_pw2")
        if st.button("회원가입", key="btn_signup"):
            if new_pw != new_pw2:
                st.error("비밀번호 확인이 일치하지 않습니다.")
            else:
                ok, msg = _register_user(sb, new_id, new_pw)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)


def _stream_rag_answer(
    *,
    llm: ChatOpenAI,
    placeholder: Any,
    question: str,
    sb: Client,
    session_id: str,
    user_id: str,
    api_key: str,
    memory_messages: list[dict[str, str]],
    with_followup: bool,
) -> str:
    docs = _match_documents_rpc(sb, session_id, question, api_key, user_id)
    if not docs and not st.session_state.processed_names:
        msg = (
            "# 안내\n\n"
            "RAG를 사용하려면 PDF를 업로드한 뒤 **파일 처리하기**를 눌러 주세요."
        )
        placeholder.markdown(remove_separators(msg))
        return msg

    context = "\n\n".join(d.page_content for d in docs) if docs else "(관련 문서 없음)"
    mem_txt = _format_memory_block(memory_messages)
    messages = _build_rag_messages(question, context, mem_txt)

    acc = ""
    for chunk in llm.stream(messages):
        piece = getattr(chunk, "content", "") or ""
        if piece:
            acc += piece
            placeholder.markdown(remove_separators(acc) + "▌")
    full_answer = remove_separators(acc)
    placeholder.markdown(full_answer)

    if with_followup and full_answer and not full_answer.lstrip().startswith("# 안내"):
        follow = _generate_followup_section(llm, question, full_answer)
        if follow:
            full_answer += follow
            placeholder.markdown(remove_separators(full_answer))
    return full_answer


def _render_chat_app(sb: Client, api_key: str, llm: ChatOpenAI) -> None:
    user_id = _current_user_id()
    if not user_id:
        return

    if not st.session_state.sessions_cache:
        try:
            st.session_state.sessions_cache = _fetch_sessions(sb, user_id)
        except APIError as exc:
            if _is_schema_missing_error(exc):
                _render_schema_setup_help()
                st.stop()
            raise

    sessions = st.session_state.sessions_cache
    id_to_title = {s["id"]: s["title"] for s in sessions}
    options = ["— 세션 선택 —", *list(id_to_title.keys())]

    def _session_label(sid: str) -> str:
        if sid == "— 세션 선택 —":
            return sid
        return id_to_title.get(sid, sid[:8])

    with st.sidebar:
        st.markdown(f"**로그인:** `{st.session_state.current_login_id}`")
        if st.button("로그아웃", use_container_width=True):
            _logout_user()
            st.rerun()

        st.markdown("### 세션 관리")
        if st.session_state.selected_session_id in id_to_title:
            default_idx = options.index(st.session_state.selected_session_id)
        else:
            default_idx = 0

        picked = st.selectbox(
            "저장된 세션",
            options=options,
            index=default_idx,
            format_func=_session_label,
            key="session_dropdown",
        )

        if picked != "— 세션 선택 —" and picked != st.session_state.last_dropdown_session:
            _load_session_into_ui(sb, picked, user_id)
            st.session_state.last_dropdown_session = picked
            st.rerun()

        col1, col2 = st.columns(2)
        with col1:
            if st.button("세션저장", use_container_width=True):
                new_id = _insert_new_saved_session(sb, user_id, llm)
                if new_id:
                    st.session_state.selected_session_id = new_id
                    st.session_state.last_dropdown_session = new_id
                    st.success("세션이 저장되었습니다.")
                    st.rerun()
        with col2:
            if st.button("세션로드", use_container_width=True):
                target = st.session_state.get("session_dropdown", picked)
                if target and target != "— 세션 선택 —":
                    _load_session_into_ui(sb, target, user_id)
                    st.session_state.last_dropdown_session = target
                    st.success("세션을 불러왔습니다.")
                    st.rerun()
                else:
                    st.warning("불러올 세션을 선택해 주세요.")

        col3, col4 = st.columns(2)
        with col3:
            if st.button("세션삭제", use_container_width=True):
                sid = st.session_state.current_session_id or (
                    picked if picked != "— 세션 선택 —" else None
                )
                if not sid:
                    st.warning("삭제할 세션이 없습니다.")
                else:
                    _delete_session_from_db(sb, sid, user_id)
                    st.session_state.sessions_cache = _fetch_sessions(sb, user_id)
                    if st.session_state.current_session_id == sid:
                        _clear_screen_state()
                    st.success("세션이 삭제되었습니다.")
                    st.rerun()
        with col4:
            if st.button("화면초기화", use_container_width=True):
                _clear_screen_state()
                st.session_state.last_dropdown_session = None
                st.rerun()

        if st.button("vectordb", use_container_width=True):
            sid = st.session_state.current_session_id
            if not sid:
                st.info("현재 활성 세션이 없습니다. 세션을 로드하거나 대화를 시작해 주세요.")
            else:
                names = _fetch_vector_file_names(sb, sid)
                if names:
                    st.markdown("**Vector DB 파일 목록**")
                    for name in names:
                        st.text(f"- {name}")
                else:
                    st.info("이 세션에 저장된 벡터 문서가 없습니다.")

        st.markdown("---")
        st.markdown(f"**모델:** `{MODEL_NAME}`")

        uploads = st.file_uploader(
            "PDF 파일 업로드",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("파일 처리하기"):
            if not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            else:
                try:
                    session_id = _ensure_session_id(sb, user_id, llm)
                    names = _store_pdf_vectors(
                        sb, session_id, list(uploads), api_key, user_id
                    )
                    st.session_state.processed_names = sorted(
                        set(st.session_state.processed_names + names)
                    )
                    _persist_current_session(sb, user_id, llm=llm)
                    st.success("PDF 처리 및 자동 저장이 완료되었습니다.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF 처리 실패: %s", exc)
                    st.error(f"PDF 처리 중 오류: {exc}")

        if st.session_state.processed_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.processed_names:
                st.text(f"- {name}")

        sid = st.session_state.current_session_id
        st.caption(
            f"활성 세션: {id_to_title.get(sid, '없음') if sid else '없음'}\n"
            f"대화 수: {len(st.session_state.chat_history)}"
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(remove_separators(msg["content"]))

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    session_id = _ensure_session_id(sb, user_id, llm)
    has_vectors = bool(st.session_state.processed_names)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        try:
            if has_vectors:
                full_answer = _stream_rag_answer(
                    llm=llm,
                    placeholder=placeholder,
                    question=user_input,
                    sb=sb,
                    session_id=session_id,
                    user_id=user_id,
                    api_key=api_key,
                    memory_messages=st.session_state.conversation_memory[:-1],
                    with_followup=True,
                )
            else:
                mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
                sys = f"{ANSWER_STYLE_SYSTEM}\n\n[대화 맥락]\n{mem_txt or '(없음)'}"
                msgs = [SystemMessage(content=sys), HumanMessage(content=user_input)]
                acc = ""
                for chunk in llm.stream(msgs):
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        acc += piece
                        placeholder.markdown(remove_separators(acc) + "▌")
                full_answer = remove_separators(acc)
                placeholder.markdown(full_answer)
        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = f"# 오류\n\n요청 처리 중 문제가 발생했습니다.\n\n`{exc}`"
            placeholder.markdown(remove_separators(full_answer))

    st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
    st.session_state.conversation_memory.append(
        {"role": "assistant", "content": full_answer}
    )
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    try:
        title = None
        if len(st.session_state.chat_history) == 2:
            title = _generate_session_title(
                llm,
                st.session_state.chat_history[0]["content"],
                full_answer,
            )
        _persist_current_session(sb, user_id, llm=llm, new_title=title)
    except Exception as exc:  # noqa: BLE001
        logger.warning("자동 저장 실패: %s", exc)


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📚",
        layout="wide",
    )
    _init_session_state()
    _render_header()

    env = _env_status()
    missing = _missing_keys(env)
    if missing:
        st.error(
            "다음 환경 변수가 설정되지 않았습니다: "
            + ", ".join(missing)
            + "\n\n로컬: `.env` (`"
            + str(ENV_PATH)
            + "`) · Streamlit Cloud: **Secrets**에 동일 키를 추가하세요."
        )
        st.stop()

    sb = _get_supabase(env)
    if sb is None:
        st.error("Supabase 클라이언트를 생성할 수 없습니다.")
        st.stop()

    try:
        if not _verify_schema(sb):
            _render_schema_setup_help()
            st.stop()
    except APIError as exc:
        st.error(f"Supabase 연결 확인 중 오류가 발생했습니다.\n\n`{exc}`")
        st.stop()

    if not _current_user_id():
        _render_auth_screen(sb)
        st.stop()

    api_key = env["OPENAI_API_KEY"]
    llm = _get_llm(api_key)
    _render_chat_app(sb, api_key, llm)


if __name__ == "__main__":
    main()
