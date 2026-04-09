"""
PDF 기반 멀티유저 멀티세션 RAG 챗봇 (Streamlit + Supabase pgvector + 멀티 LLM)
실행: 프로젝트 루트에서 `streamlit run 7.MultiService/code/multi-users-ref.py`

Streamlit Cloud Secrets: SUPABASE_URL, SUPABASE_ANON_KEY (또는 SUPABASE_SERVICE_ROLE_KEY)
LLM/API 키는 사이드바에서 입력 (OpenAI 임베딩 필수, 채팅은 OpenAI / Anthropic / Gemini 선택)
"""

from __future__ import annotations

import hashlib
import os
import secrets
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import streamlit as st
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Supabase 설정: os.getenv 우선 (로컬/CI), Streamlit Cloud Secrets 보조
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT / ".env")


def _supabase_creds() -> tuple[str | None, str | None]:
    # 1) 사이드바 수동 입력값(로컬 테스트용) 우선
    manual_url = (st.session_state.get("supabase_url_input") or "").strip() or None
    manual_key = (st.session_state.get("supabase_key_input") or "").strip() or None
    if manual_url and manual_key:
        return manual_url, manual_key

    # 2) 환경 변수
    url = (
        (os.getenv("SUPABASE_URL") or "").strip()
        or (os.getenv("NEXT_PUBLIC_SUPABASE_URL") or "").strip()
        or None
    )
    key = (
        (os.getenv("SUPABASE_ANON_KEY") or "").strip()
        or (os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
        or (os.getenv("SUPABASE_KEY") or "").strip()
        or (os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY") or "").strip()
        or None
    )
    if url and key:
        return url, key
    try:
        sec = st.secrets
        url = (
            url
            or str(sec.get("SUPABASE_URL", "") or "").strip()
            or str(sec.get("NEXT_PUBLIC_SUPABASE_URL", "") or "").strip()
            or None
        )
        k1 = str(sec.get("SUPABASE_ANON_KEY", "") or "").strip()
        k2 = str(sec.get("SUPABASE_SERVICE_ROLE_KEY", "") or "").strip()
        k3 = str(sec.get("SUPABASE_KEY", "") or "").strip()
        k4 = str(sec.get("NEXT_PUBLIC_SUPABASE_ANON_KEY", "") or "").strip()
        key = key or k1 or k2 or k3 or k4 or None
    except (FileNotFoundError, KeyError, RuntimeError, TypeError):
        pass
    return url, key


# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
VECTOR_BATCH = 10
RETRIEVE_K = 6

MODELS_OPENAI = ["gpt-4o-mini", "gpt-4o"]
MODELS_ANTHROPIC = ["claude-3-5-haiku-20241022", "claude-3-5-sonnet-20241022"]
MODELS_GEMINI = ["gemini-2.0-flash", "gemini-1.5-flash"]

SYSTEM_PROMPT = """너는 문서 기반으로 답하는 친절한 한국어 어시스턴트다.
제공된 문맥에 근거해 답하고, 문맥에 없으면 모른다고 말한다.
답변 마지막에는 반드시 "추가로 해볼 만한 질문" 소제목 아래에 관련 후속 질문을 정확히 3개(번호 목록) 제시한다."""

CONTEXTUALIZE_PROMPT = """채팅 기록이 있을 수 있다. 사용자의 최신 질문만으로 의미가 통하도록
독립적인 한 문장 질문으로 바꿔라. 질문에 답하지 말고 재구성만 해라. 한국어로."""

TITLE_PROMPT = """다음 사용자 질문과 어시스턴트 답변을 1문장(최대 40자) 한국어 세션 제목으로 요약하라.
설명이나 따옴표 없이 제목만 출력하라.

사용자: {q}
어시스턴트: {a}"""


def _require_supabase() -> tuple[str, str]:
    url, key = _supabase_creds()
    if not url or not key:
        st.error(
            "Streamlit Secrets(또는 환경 변수)에 SUPABASE_URL 과 "
            "SUPABASE_ANON_KEY(또는 SUPABASE_SERVICE_ROLE_KEY)를 설정하세요."
        )
        st.stop()
    return url, key


def _sb() -> Client:
    url, key = _require_supabase()
    return create_client(url, key)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 100_000
    )
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, hexd = stored.split("$", 1)
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), 100_000
        )
        return secrets.compare_digest(dk.hex(), hexd)
    except (ValueError, OSError):
        return False


def format_pg_vector(values: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


def _openai_key() -> str:
    return (st.session_state.get("openai_api_key") or "").strip()


def _anthropic_key() -> str:
    return (st.session_state.get("anthropic_api_key") or "").strip()


def _gemini_key() -> str:
    return (st.session_state.get("gemini_api_key") or "").strip()


def embeddings_model() -> OpenAIEmbeddings:
    k = _openai_key()
    if not k:
        st.error("PDF 인덱싱·RAG 검색을 위해 사이드바에 OpenAI API 키를 입력하세요.")
        st.stop()
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=k)


def build_llm(
    provider: str, model: str, streaming: bool
) -> BaseChatModel:
    if provider == "OpenAI":
        k = _openai_key()
        if not k:
            st.error("OpenAI 를 선택했습니다. OpenAI API 키를 입력하세요.")
            st.stop()
        return ChatOpenAI(
            model=model, api_key=k, temperature=0, streaming=streaming
        )
    if provider == "Anthropic":
        k = _anthropic_key()
        if not k:
            st.error("Anthropic 을 선택했습니다. Anthropic API 키를 입력하세요.")
            st.stop()
        return ChatAnthropic(
            model=model, api_key=k, temperature=0, streaming=streaming
        )
    if provider == "Gemini":
        k = _gemini_key()
        if not k:
            st.error("Gemini 를 선택했습니다. Gemini API 키를 입력하세요.")
            st.stop()
        return ChatGoogleGenerativeAI(
            model=model, google_api_key=k, temperature=0, streaming=streaming
        )
    st.error("알 수 없는 LLM 제공자입니다.")
    st.stop()
    raise RuntimeError("unreachable")


def _chunk_text(chunk: Any) -> str:
    c = getattr(chunk, "content", None)
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: list[str] = []
        for p in c:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text", "")))
            elif isinstance(p, str):
                parts.append(p)
        return "".join(parts)
    return str(c)


def _load_pdf_documents(uploaded_files: list) -> list[tuple[str, object]]:
    pairs: list[tuple[str, object]] = []
    for uploaded in uploaded_files:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            fname = getattr(uploaded, "name", None) or "uploaded.pdf"
            pairs.append((fname, docs))
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
    return pairs


def _insert_vectors_batch(supa: Client, rows: list[dict]) -> None:
    for i in range(0, len(rows), VECTOR_BATCH):
        batch = rows[i : i + VECTOR_BATCH]
        supa.table("vector_documents").insert(batch).execute()


def ingest_pdfs_to_session(supa: Client, session_id: str, uploaded_files: list) -> None:
    if not uploaded_files:
        return
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    embed = embeddings_model()
    rows: list[dict] = []
    for file_name, docs in _load_pdf_documents(uploaded_files):
        chunks = splitter.split_documents(docs)
        for ch in chunks:
            ch.metadata = dict(ch.metadata or {})
            ch.metadata["file_name"] = file_name
        texts = [c.page_content for c in chunks]
        embs = embed.embed_documents(texts)
        for ch, vec in zip(chunks, embs, strict=True):
            rows.append(
                {
                    "session_id": session_id,
                    "content": ch.page_content,
                    "embedding": format_pg_vector(vec),
                    "metadata": ch.metadata,
                    "file_name": file_name,
                }
            )
    if rows:
        _insert_vectors_batch(supa, rows)


def rpc_match_documents(
    supa: Client, session_id: str, query: str, k: int = RETRIEVE_K
) -> list[dict]:
    emb = embeddings_model().embed_query(query)
    vec = format_pg_vector(emb)
    try:
        res = supa.rpc(
            "match_vector_documents",
            {
                "query_embedding": vec,
                "match_count": k,
                "filter_session_id": session_id,
            },
        ).execute()
        return list(res.data or [])
    except Exception:
        fb = (
            supa.table("vector_documents")
            .select("id, content, metadata, file_name")
            .eq("session_id", session_id)
            .limit(k)
            .execute()
        )
        return list(fb.data or [])


def contextualize_question(
    llm: BaseChatModel, history: list[dict], question: str
) -> str:
    if not history:
        return question
    lines = []
    for m in history[-6:]:
        role = "사용자" if m["role"] == "user" else "어시스턴트"
        lines.append(f"{role}: {m['content']}")
    ctx = "\n".join(lines)
    out = llm.invoke(
        f"{CONTEXTUALIZE_PROMPT}\n\n기록:\n{ctx}\n\n최신 질문: {question}"
    )
    raw = getattr(out, "content", None)
    if isinstance(raw, str):
        text = raw.strip()
    else:
        text = _chunk_text(out).strip()
    return (text or question).strip() or question


def build_context_snippets(docs: list[dict]) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        fn = d.get("file_name") or ""
        parts.append(f"[{i}] ({fn})\n{d.get('content', '')}")
    return "\n\n".join(parts) if parts else "(문서 없음)"


def stream_rag_answer(
    llm_s: BaseChatModel,
    history: list[dict],
    standalone_q: str,
    context_text: str,
) -> Iterator[str]:
    hist_msgs: list = []
    for m in history[-10:]:
        if m["role"] == "user":
            hist_msgs.append(HumanMessage(content=m["content"]))
        else:
            hist_msgs.append(AIMessage(content=m["content"]))

    sys_content = (
        SYSTEM_PROMPT
        + "\n\n다음 문맥만 참고하라:\n"
        + context_text
        + "\n\n위 문맥과 대화 기록을 바탕으로 사용자 질문에 답하라."
    )
    messages: list = [SystemMessage(content=sys_content)]
    messages.extend(hist_msgs)
    messages.append(HumanMessage(content=standalone_q))
    for chunk in llm_s.stream(messages):
        t = _chunk_text(chunk)
        if t:
            yield t


def list_sessions(supa: Client, user_id: str) -> list[dict]:
    res = (
        supa.table("chat_sessions")
        .select("id, title, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return list(res.data or [])


def create_session_row(supa: Client, user_id: str, title: str = "(작성 중)") -> str:
    sid = str(uuid.uuid4())
    supa.table("chat_sessions").insert(
        {"id": sid, "user_id": user_id, "title": title}
    ).execute()
    return sid


def persist_messages(supa: Client, session_id: str, messages: list[dict]) -> None:
    supa.table("chat_messages").delete().eq("session_id", session_id).execute()
    rows = []
    for i, m in enumerate(messages):
        rows.append(
            {
                "session_id": session_id,
                "role": m["role"],
                "content": m["content"],
                "sort_order": i,
            }
        )
    if rows:
        supa.table("chat_messages").insert(rows).execute()
    supa.table("chat_sessions").update(
        {"updated_at": datetime.now(timezone.utc).isoformat()}
    ).eq("id", session_id).execute()


def load_messages(supa: Client, session_id: str) -> list[dict]:
    res = (
        supa.table("chat_messages")
        .select("role, content, sort_order")
        .eq("session_id", session_id)
        .order("sort_order")
        .execute()
    )
    out = []
    for r in res.data or []:
        out.append({"role": r["role"], "content": r["content"]})
    return out


def session_belongs_to_user(supa: Client, session_id: str, user_id: str) -> bool:
    res = (
        supa.table("chat_sessions")
        .select("id")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )
    return bool(res.data)


def generate_session_title(llm: BaseChatModel, messages: list[dict]) -> str:
    u = next((m["content"] for m in messages if m["role"] == "user"), "")
    a = next((m["content"] for m in messages if m["role"] == "assistant"), "")
    if not u:
        return "새 세션"
    if not a:
        a = "(답변 없음)"
    out = llm.invoke(TITLE_PROMPT.format(q=u[:2000], a=a[:2000]))
    raw = getattr(out, "content", None)
    if isinstance(raw, str):
        title = raw.strip()
    else:
        title = _chunk_text(out).strip()
    return title[:120] if title else "새 세션"


def fork_session_save(
    supa: Client,
    llm: BaseChatModel,
    user_id: str,
    old_session_id: str,
    messages: list[dict],
) -> str:
    if not session_belongs_to_user(supa, old_session_id, user_id):
        raise PermissionError("세션에 접근할 수 없습니다.")
    title = generate_session_title(llm, messages)
    new_id = str(uuid.uuid4())
    supa.table("chat_sessions").insert(
        {"id": new_id, "user_id": user_id, "title": title}
    ).execute()
    rows = []
    for i, m in enumerate(messages):
        rows.append(
            {
                "session_id": new_id,
                "role": m["role"],
                "content": m["content"],
                "sort_order": i,
            }
        )
    if rows:
        supa.table("chat_messages").insert(rows).execute()

    vecs = (
        supa.table("vector_documents")
        .select("content, embedding, metadata, file_name")
        .eq("session_id", old_session_id)
        .execute()
    )
    ins = []
    for r in vecs.data or []:
        emb = r["embedding"]
        if isinstance(emb, list):
            emb = format_pg_vector([float(x) for x in emb])
        ins.append(
            {
                "session_id": new_id,
                "content": r["content"],
                "embedding": emb,
                "metadata": r.get("metadata") or {},
                "file_name": r["file_name"],
            }
        )
    if ins:
        _insert_vectors_batch(supa, ins)
    return new_id


def delete_session(supa: Client, user_id: str, session_id: str) -> None:
    if not session_belongs_to_user(supa, session_id, user_id):
        raise PermissionError("세션에 접근할 수 없습니다.")
    supa.table("chat_sessions").delete().eq("id", session_id).execute()


def list_vector_filenames(supa: Client, session_id: str) -> list[str]:
    res = (
        supa.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .execute()
    )
    names = sorted({r["file_name"] for r in (res.data or []) if r.get("file_name")})
    return names


def reset_ui_state(supa: Client, user_id: str) -> None:
    sid = create_session_row(supa, user_id)
    st.session_state.session_id = sid
    st.session_state.messages = []
    st.session_state.sidebar_session_id = sid


def signup_user(supa: Client, login_id: str, password: str) -> str | None:
    login_id = login_id.strip()
    if not login_id or not password:
        return "아이디와 비밀번호를 입력하세요."
    if len(password) < 4:
        return "비밀번호는 4자 이상으로 설정하세요."
    dup = (
        supa.table("app_users")
        .select("id")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if dup.data:
        return "이미 사용 중인 아이디입니다."
    uid = str(uuid.uuid4())
    supa.table("app_users").insert(
        {
            "id": uid,
            "login_id": login_id,
            "password_hash": hash_password(password),
        }
    ).execute()
    return None


def login_user(supa: Client, login_id: str, password: str) -> dict | str:
    login_id = login_id.strip()
    res = (
        supa.table("app_users")
        .select("id, login_id, password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if not res.data:
        return "아이디 또는 비밀번호가 올바르지 않습니다."
    row = res.data[0]
    if not verify_password(password, row["password_hash"]):
        return "아이디 또는 비밀번호가 올바르지 않습니다."
    return {"id": row["id"], "login_id": row["login_id"]}


def apply_ref_ui() -> None:
    st.set_page_config(
        page_title="PDF 기반 멀티유저 멀티세션 RAG",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
<style>
    .main-header { font-size: 1.75rem; font-weight: 700; color: #1f77b4; margin-bottom: 0.25rem; }
    .sub-header { color: #555; font-size: 0.95rem; margin-bottom: 1rem; }
    .block-container { padding-bottom: 6rem; }
    div[data-testid="stChatInput"] {
        position: fixed; bottom: 1rem; right: 1rem;
        width: min(520px, 44vw); z-index: 999;
    }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%); }
</style>
""",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([0.12, 0.88])
    with c1:
        st.markdown("### 🤖")
    with c2:
        st.markdown(
            '<p class="main-header">PDF 기반 멀티유저 멀티세션 RAG 챗봇</p>'
            '<p class="sub-header">Supabase 로그인 · 세션 저장 · pgvector RAG · 멀티 LLM · 스트리밍 응답</p>',
            unsafe_allow_html=True,
        )


def _init_api_key_state() -> None:
    for k, default in (
        ("openai_api_key", ""),
        ("anthropic_api_key", ""),
        ("gemini_api_key", ""),
    ):
        if k not in st.session_state:
            st.session_state[k] = default


def _init_supabase_state() -> None:
    if "supabase_url_input" not in st.session_state:
        st.session_state.supabase_url_input = ""
    if "supabase_key_input" not in st.session_state:
        st.session_state.supabase_key_input = ""


def main() -> None:
    apply_ref_ui()
    _init_api_key_state()
    _init_supabase_state()

    if "auth_user" not in st.session_state:
        st.session_state.auth_user = None

    with st.sidebar:
        st.markdown("#### Supabase 연결")
        st.caption("배포에서는 Secrets/환경변수 사용, 로컬 테스트 시 아래 입력으로 임시 실행 가능")
        st.text_input(
            "SUPABASE_URL (선택: 로컬 테스트용)",
            key="supabase_url_input",
        )
        st.text_input(
            "SUPABASE_ANON_KEY 또는 SERVICE_ROLE_KEY (선택: 로컬 테스트용)",
            type="password",
            key="supabase_key_input",
        )
        st.divider()

        st.markdown("#### API 키 (브라우저 세션에만 보관)")
        st.text_input(
            "OpenAI API Key (임베딩·OpenAI 채팅)",
            type="password",
            key="openai_api_key",
            help="RAG 임베딩에 필요합니다. OpenAI 채팅 선택 시에도 사용됩니다.",
        )
        st.text_input(
            "Anthropic API Key",
            type="password",
            key="anthropic_api_key",
        )
        st.text_input(
            "Gemini API Key",
            type="password",
            key="gemini_api_key",
        )
        st.divider()

        url, key = _supabase_creds()
        if not url or not key:
            st.error(
                "Supabase 키가 없습니다. Streamlit Secrets 또는 사이드바 Supabase 입력란을 채워주세요."
            )
            st.stop()
        supa = create_client(url, key)

        st.markdown("#### 로그인 / 회원가입")
        if st.session_state.auth_user:
            st.caption(f"로그인: **{st.session_state.auth_user['login_id']}**")
            if st.button("로그아웃", use_container_width=True):
                st.session_state.auth_user = None
                for k in ("session_id", "messages", "sidebar_session_id"):
                    st.session_state.pop(k, None)
                st.rerun()
        else:
            tab_l, tab_s = st.tabs(["로그인", "회원가입"])
            with tab_l:
                lid = st.text_input("로그인 ID", key="login_id_input")
                pw = st.text_input("비밀번호", type="password", key="login_pw_input")
                if st.button("로그인", use_container_width=True, key="btn_login"):
                    result = login_user(supa, lid, pw)
                    if isinstance(result, str):
                        st.error(result)
                    else:
                        st.session_state.auth_user = result
                        st.rerun()
            with tab_s:
                nid = st.text_input("새 로그인 ID", key="signup_id_input")
                npw = st.text_input(
                    "새 비밀번호", type="password", key="signup_pw_input"
                )
                if st.button("회원가입", use_container_width=True, key="btn_signup"):
                    err = signup_user(supa, nid, npw)
                    if err:
                        st.error(err)
                    else:
                        st.success("가입되었습니다. 로그인 탭에서 로그인하세요.")

    user = st.session_state.auth_user
    if not user:
        st.info("사이드바에서 로그인한 뒤 챗봇을 사용할 수 있습니다.")
        st.stop()

    user_id = user["id"]

    if "session_id" not in st.session_state:
        reset_ui_state(supa, user_id)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "sidebar_session_id" not in st.session_state:
        st.session_state.sidebar_session_id = st.session_state.session_id

    sessions = list_sessions(supa, user_id)
    id_to_title = {s["id"]: s["title"] for s in sessions}
    options = [s["id"] for s in sessions]
    if options and st.session_state.session_id not in options:
        reset_ui_state(supa, user_id)
        st.rerun()

    with st.sidebar:
        st.divider()
        st.markdown("#### 세션 관리")
        provider = st.selectbox(
            "LLM 제공자",
            options=["OpenAI", "Anthropic", "Gemini"],
            index=0,
        )
        if provider == "OpenAI":
            model_opts = MODELS_OPENAI
        elif provider == "Anthropic":
            model_opts = MODELS_ANTHROPIC
        else:
            model_opts = MODELS_GEMINI
        model_name = st.selectbox("모델", options=model_opts, index=0)

        llm = build_llm(provider, model_name, streaming=False)
        llm_stream = build_llm(provider, model_name, streaming=True)

        labels = {sid: id_to_title.get(sid, sid[:8]) for sid in options}

        def fmt(sid: str) -> str:
            return labels.get(sid, sid[:8])

        if options:
            default_ix = (
                options.index(st.session_state.session_id)
                if st.session_state.session_id in options
                else 0
            )
        else:
            default_ix = 0

        pick = st.selectbox(
            "세션 선택 (선택 시 자동 로드)",
            options=options or [st.session_state.session_id],
            format_func=fmt if options else lambda x: x[:8],
            index=min(default_ix, max(len(options) - 1, 0)) if options else 0,
            key="session_selectbox",
        )

        if options and pick != st.session_state.session_id:
            if session_belongs_to_user(supa, pick, user_id):
                st.session_state.session_id = pick
                st.session_state.messages = load_messages(supa, pick)
                st.session_state.sidebar_session_id = pick
                st.rerun()

        uploaded = st.file_uploader(
            "PDF 업로드",
            type=["pdf"],
            accept_multiple_files=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("세션저장", use_container_width=True):
                if not st.session_state.messages:
                    st.warning("저장할 대화가 없습니다.")
                else:
                    try:
                        new_sid = fork_session_save(
                            supa,
                            llm,
                            user_id,
                            st.session_state.session_id,
                            st.session_state.messages,
                        )
                        st.session_state.session_id = new_sid
                        st.session_state.sidebar_session_id = new_sid
                        st.success("새 세션으로 저장했습니다.")
                        st.rerun()
                    except PermissionError as e:
                        st.error(str(e))

        with col_b:
            if st.button("세션로드", use_container_width=True):
                target = pick if options else st.session_state.session_id
                if session_belongs_to_user(supa, target, user_id):
                    st.session_state.session_id = target
                    st.session_state.messages = load_messages(supa, target)
                    st.session_state.sidebar_session_id = target
                    st.success("세션을 불러왔습니다.")
                    st.rerun()
                else:
                    st.error("세션에 접근할 수 없습니다.")

        if st.button("세션삭제", use_container_width=True):
            target = st.session_state.session_id
            try:
                delete_session(supa, user_id, target)
                reset_ui_state(supa, user_id)
                st.success("세션을 삭제했습니다.")
                st.rerun()
            except PermissionError as e:
                st.error(str(e))

        if st.button("화면초기화", use_container_width=True):
            reset_ui_state(supa, user_id)
            st.success("새 세션으로 화면을 초기화했습니다.")
            st.rerun()

        if st.button("vectordb", use_container_width=True):
            names = list_vector_filenames(supa, st.session_state.session_id)
            if names:
                st.info("현재 세션 벡터에 포함된 파일:\n- " + "\n- ".join(names))
            else:
                st.info("현재 세션에 인덱싱된 파일이 없습니다.")

        if uploaded and st.button("문서 인덱싱", use_container_width=True):
            with st.spinner("PDF 처리 및 임베딩 저장 중…"):
                ingest_pdfs_to_session(
                    supa, st.session_state.session_id, uploaded
                )
                persist_messages(
                    supa, st.session_state.session_id, st.session_state.messages
                )
            st.success("문서가 벡터 DB에 저장되었습니다. (자동 세션 저장 완료)")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    chat_in = st.chat_input("질문을 입력하세요…")
    if chat_in:
        if not _openai_key():
            st.warning("RAG 검색을 위해 OpenAI API 키를 사이드바에 입력하세요.")
        else:
            st.session_state.messages.append({"role": "user", "content": chat_in})
            with st.chat_message("user"):
                st.markdown(chat_in)

            standalone = contextualize_question(
                llm, st.session_state.messages[:-1], chat_in
            )
            docs = rpc_match_documents(
                supa, st.session_state.session_id, standalone
            )
            ctx = build_context_snippets(docs)

            with st.chat_message("assistant"):
                full = st.write_stream(
                    stream_rag_answer(
                        llm_stream,
                        st.session_state.messages[:-1],
                        standalone,
                        ctx,
                    )
                )

            st.session_state.messages.append(
                {"role": "assistant", "content": full}
            )
            persist_messages(
                supa, st.session_state.session_id, st.session_state.messages
            )


if __name__ == "__main__":
    main()
