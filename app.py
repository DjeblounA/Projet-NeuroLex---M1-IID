from typing import Any

import httpx
import streamlit as st

from analysis import render_analysis
from chat_history import ChatHistoryStore

DEFAULT_API_URL = "http://127.0.0.1:8000"
CHAT_TIMEOUT_SECONDS = 180.0
CORPUS_THEME = "IA générative et droit d’auteur"
CORPUS_SCOPE = "Arts visuels et musique · cadre français et européen"


class ChatAPIError(Exception):
    pass


def _response_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text.strip() or response.reason_phrase

    if isinstance(body, dict) and body.get("detail") is not None:
        return str(body["detail"])
    return response.text.strip() or response.reason_phrase


def request_chat(
    question: str,
    k: int,
) -> tuple[str, list[dict[str, Any]]]:
    try:
        response = httpx.post(
            f"{DEFAULT_API_URL}/chat",
            json={"question": question, "k": k},
            timeout=CHAT_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        detail = _response_detail(error.response)
        raise ChatAPIError(
            f"L'API a répondu HTTP {error.response.status_code} : {detail}"
        ) from error
    except httpx.RequestError as error:
        raise ChatAPIError(
            "L'API est inaccessible. Vérifie que `uvicorn api:app --reload` "
            f"fonctionne à l'adresse {DEFAULT_API_URL}. Détail : {error}"
        ) from error

    try:
        payload = response.json()
    except ValueError as error:
        raise ChatAPIError("L'API a renvoyé une réponse JSON invalide.") from error

    if not isinstance(payload, dict):
        raise ChatAPIError("La réponse de l'API n'a pas le format attendu.")

    answer = payload.get("reponse")
    sources = payload.get("sources")
    if not isinstance(answer, str) or not isinstance(sources, list):
        raise ChatAPIError("La réponse de l'API ne contient pas réponse et sources.")

    for source in sources:
        if not isinstance(source, dict):
            raise ChatAPIError("Une source renvoyée par l'API est invalide.")
        if (
            not isinstance(source.get("citation"), int)
            or isinstance(source.get("citation"), bool)
            or not isinstance(source.get("source"), str)
            or not isinstance(source.get("texte"), str)
            or not isinstance(source.get("score"), (int, float))
            or not isinstance(source.get("metadata"), dict)
        ):
            raise ChatAPIError("Une source renvoyée par l'API est incomplète.")

    return answer, sources


def render_assistant_message(message: dict[str, Any]) -> None:
    if message.get("error"):
        st.error(message["content"])
        return

    st.markdown(message["content"])
    sources = message.get("sources", [])
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            citation = source["citation"]
            st.markdown(f"**[{citation}] {source['source']}**")
            st.caption(f"Proximité : {source['score']:.3f}")
            metadata = source["metadata"]
            page = metadata.get("page")
            if page is not None:
                page_end = metadata.get("page_end")
                if page_end is not None and str(page_end) != str(page):
                    st.caption(f"Pages : {page}–{page_end}")
                else:
                    st.caption(f"Page : {page}")
            st.text(source["texte"])


st.set_page_config(
    page_title=f"NeuroLex — {CORPUS_THEME}",
    page_icon="N",
    layout="wide",
)
st.markdown(
    """
    <style>
    :root {
        --ink: #121613;
        --panel: #191f1b;
        --panel-raised: #202722;
        --line: #343d36;
        --text: #e8e4d9;
        --muted: #a4aa9e;
        --accent: #c4a875;
        --sage: #879687;
    }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {
        background: var(--ink);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stMain"] .block-container {
        max-width: 1120px;
        padding-top: 3.2rem;
        padding-bottom: 5rem;
    }
    [data-testid="stSidebar"] {
        background: #171c19;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }
    [data-testid="stSidebar"] * {
        color: var(--text);
    }
    .neurolex-kicker {
        color: var(--accent);
        font-family: "Consolas", "Courier New", monospace;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }
    .neurolex-scope {
        color: var(--muted);
        font-size: 0.96rem;
        letter-spacing: 0.015em;
        margin-top: -0.4rem;
        padding-bottom: 1.4rem;
        border-bottom: 1px solid var(--line);
    }
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4 {
        color: var(--text) !important;
        font-family: "Georgia", "Times New Roman", serif !important;
        font-weight: 400 !important;
        letter-spacing: -0.025em;
    }
    [data-testid="stMarkdownContainer"] h1 {
        font-size: clamp(2.2rem, 4vw, 3.35rem) !important;
        line-height: 1.05 !important;
    }
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4 {
        letter-spacing: -0.01em;
    }
    p, label, [data-testid="stMarkdownContainer"] {
        color: var(--text);
    }
    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }
    [data-testid="stChatMessage"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 5px;
        padding: 1.2rem 1.35rem;
        margin: 0.8rem 0;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #1b211d;
        border-left: 2px solid var(--sage);
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        border-left: 2px solid var(--accent);
    }
    [data-testid="stChatInput"] textarea {
        background: var(--panel);
        color: var(--text);
        border: 1px solid var(--line);
        border-radius: 4px;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 1px var(--accent);
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 1.5rem;
        border-bottom: 1px solid var(--line);
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: var(--muted);
        font-size: 0.9rem;
        padding: 0.8rem 0.15rem;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: var(--accent);
    }
    [data-testid="stTabs"] button[role="tab"] p {
        font-family: "Consolas", "Courier New", monospace;
        letter-spacing: 0.06em;
        text-transform: uppercase !important;
        font-size: 0.76rem;
    }
    [data-testid="stExpander"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 4px;
    }
    [data-testid="stExpander"] summary {
        color: var(--accent);
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stTextInput"] input {
        background: var(--panel-raised);
        border-color: var(--line);
        color: var(--text);
        border-radius: 4px;
    }
    [data-testid="stSlider"] [role="slider"] {
        background: var(--accent);
        border-color: var(--accent);
    }
    div.stButton > button {
        color: var(--text);
        background: var(--panel-raised);
        border: 1px solid var(--line);
        border-radius: 4px;
        transition: border-color 120ms ease, background 120ms ease;
    }
    div.stButton > button:hover {
        color: var(--text);
        background: #29312b;
        border-color: var(--accent);
    }
    [data-testid="stAlert"] {
        background: var(--panel);
        border: 1px solid var(--line);
    }
    [data-testid="stPlotlyChart"] {
        border: 1px solid var(--line);
        border-radius: 4px;
        padding: 0.35rem;
        background: var(--panel);
    }
    hr {
        border-color: var(--line);
    }
    @media (max-width: 700px) {
        [data-testid="stMain"] .block-container {
            padding: 2rem 1rem 4rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state["messages"] = []

history_store = ChatHistoryStore()
conversations = history_store.list_conversations()
if not conversations:
    history_store.create_conversation()
    conversations = history_store.list_conversations()

conversation_lookup = {item["id"]: item for item in conversations}
current_conversation_id = st.session_state.get("current_conversation_id")
if current_conversation_id not in conversation_lookup:
    current_conversation_id = conversations[0]["id"]
    st.session_state["current_conversation_id"] = current_conversation_id
    st.session_state["conversation_selector"] = current_conversation_id

if st.session_state.get("loaded_conversation_id") != current_conversation_id:
    st.session_state["messages"] = history_store.load_messages(
        current_conversation_id
    )
    st.session_state["loaded_conversation_id"] = current_conversation_id

with st.sidebar:
    st.markdown("## NeuroLex")
    st.markdown(f"**{CORPUS_THEME}**")
    st.caption(CORPUS_SCOPE)
    st.divider()

    st.markdown("### Historique")
    if st.button("＋ Nouvelle conversation", use_container_width=True):
        new_conversation_id = history_store.create_conversation()
        st.session_state["current_conversation_id"] = new_conversation_id
        st.session_state["conversation_selector"] = new_conversation_id
        st.session_state["loaded_conversation_id"] = new_conversation_id
        st.session_state["messages"] = []
        st.rerun()

    conversation_ids = [item["id"] for item in conversations]
    if st.session_state.get("conversation_selector") not in conversation_lookup:
        st.session_state["conversation_selector"] = current_conversation_id

    selected_conversation_id = st.selectbox(
        "Conversations enregistrées",
        options=conversation_ids,
        key="conversation_selector",
        format_func=lambda item_id: conversation_lookup[item_id]["title"],
    )
    if selected_conversation_id != current_conversation_id:
        current_conversation_id = selected_conversation_id
        st.session_state["current_conversation_id"] = current_conversation_id
        st.session_state["messages"] = history_store.load_messages(
            current_conversation_id
        )
        st.session_state["loaded_conversation_id"] = current_conversation_id

    st.caption("Historique conservé localement dans le projet.")
    st.divider()
    k = st.slider(
        "Passages à fournir (k)",
        min_value=1,
        max_value=10,
        value=4,
    )

st.markdown(
    '<div class="neurolex-kicker">NeuroLex / dossier de recherche 01</div>',
    unsafe_allow_html=True,
)
st.title(CORPUS_THEME)
st.markdown(f'<div class="neurolex-scope">{CORPUS_SCOPE}</div>', unsafe_allow_html=True)

tab_conversation, tab_analysis = st.tabs(["Conversation", "Analyse"])

with tab_conversation:
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_assistant_message(message)
            else:
                st.markdown(message["content"])

    question = st.chat_input("Pose une question sur le corpus NeuroLex")
    if question is not None:
        question = question.strip()
        if not question:
            st.warning("Saisis une question avant de l'envoyer.")
        else:
            st.session_state["messages"].append(
                {"role": "user", "content": question}
            )
            history_store.save_message(
                current_conversation_id,
                {"role": "user", "content": question},
            )
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Recherche dans les documents et génération de la réponse..."):
                    try:
                        answer, sources = request_chat(question, k)
                        assistant_message = {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    except ChatAPIError as error:
                        assistant_message = {
                            "role": "assistant",
                            "content": str(error),
                            "error": True,
                            "sources": [],
                        }
                history_store.save_message(
                    current_conversation_id, assistant_message
                )
                render_assistant_message(assistant_message)

            st.session_state["messages"].append(assistant_message)

with tab_analysis:
    render_analysis()
