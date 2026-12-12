import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

st.set_page_config(page_title="RSR Agent", page_icon="◆", layout="wide")

DARK_CSS = """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0b0d12 0%, #11151d 100%);
    color: #ffffff;
}
[data-testid="stHeader"] { background: rgba(0, 0, 0, 0); }
[data-testid="stSidebar"] { background: #090b10; border-right: 1px solid #242936; }
html, body, [class*="css"] { color: #ffffff; }
.block-container { max-width: 980px; padding-top: 2.5rem; }
.hero { text-align: center; margin-bottom: 1.6rem; }
.brand { font-size: 4.4rem; line-height: 1; font-weight: 800; letter-spacing: 0.16em; color: #ffffff; }
.tagline { margin: 0.7rem auto 0; max-width: 760px; color: #c9ced8; font-size: 1.05rem; }
.status-pill { display: inline-block; margin-top: 1rem; padding: 0.38rem 0.8rem; border: 1px solid #303849; border-radius: 999px; color: #dfe3ec; background: #151922; }
[data-testid="stChatMessage"] { background: #151922; border: 1px solid #252b38; border-radius: 14px; }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li, [data-testid="stChatMessage"] span { color: #ffffff; }
.stTextInput input { background: #151922 !important; color: #ffffff !important; border: 1px solid #343c4d !important; border-radius: 12px !important; height: 3.2rem; }
.stTextInput input::placeholder { color: #8f96a6 !important; }
.stButton button { width: 100%; height: 3rem; border-radius: 10px; border: 1px solid #3b4354; background: #1b202b; color: #ffffff; font-weight: 650; }
.stButton button:hover { border-color: #7887a5; background: #232938; color: #ffffff; }
div[data-testid="stForm"] { border: 0; padding: 0; }
footer { visibility: hidden; }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

if "session_active" not in st.session_state:
    st.session_state.session_active = False
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown("""
<div class="hero">
  <div class="brand">RSR</div>
  <p class="tagline">A research and support agent for questions about ABC Company, current web topics, and academic papers.</p>
  <span class="status-pill">● {} session</span>
</div>
""".format("Active" if st.session_state.session_active else "Ready"), unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("▶ Start Session", use_container_width=True, disabled=st.session_state.session_active):
        st.session_state.session_active = True
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.rerun()
with col2:
    if st.button("■ End Session", use_container_width=True, disabled=not st.session_state.session_active):
        st.session_state.session_active = False
        st.success("Session ended. Start a new session whenever you're ready.")
        st.rerun()
with col3:
    if st.button("＋ Ask Another Question", use_container_width=True, disabled=not st.session_state.session_active):
        st.session_state.ask_another = True
        st.rerun()

if st.session_state.session_id:
    st.caption(f"Session: {st.session_state.session_id}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

@st.cache_resource(show_spinner=False)
def create_rsr_agent():
    from langchain.agents import create_agent
    from langchain_core.tools import tool
    from langchain_groq import ChatGroq

    groq_api_key = os.getenv("GROQ_API_KEY")
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to a project .env file.")

    vectorstore = None
    if gemini_api_key:
        try:
            from langchain_chroma import Chroma
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            base_dir = Path(__file__).resolve().parent
            persist_directory = base_dir / "agent" / "chroma_db"
            vectorstore = Chroma(
                persist_directory=str(persist_directory),
                collection_name="abc_company",
                embedding_function=GoogleGenerativeAIEmbeddings(
                    model="gemini-embedding-001",
                    google_api_key=gemini_api_key,
                ),
            )
        except Exception:
            vectorstore = None

    @tool
    def rag_search(question: str) -> str:
        """Always call this first for questions about ABC Company, internal company docs, or ABC_Company_RAG_Learning_Document.pdf."""
        if vectorstore is None:
            return "The company knowledge index is unavailable. Check GEMINI_API_KEY and the Chroma database."
        results = vectorstore.similarity_search(question, k=3)
        return "\n\n".join(doc.page_content for doc in results)

    @tool
    def web_search(query: str) -> str:
        """Search the web for general or current information."""
        try:
            from ddgs import DDGS
            results = DDGS().text(query, max_results=5)
            return "\n\n".join(
                f"Title: {item.get('title', '')}\nURL: {item.get('href', '')}\nDescription: {item.get('body', '')}"
                for item in results
            )
        except Exception as error:
            return f"Web search failed: {error}"

    @tool
    def arxiv_search(query: str) -> str:
        """Search arXiv for academic research papers."""
        try:
            import arxiv
            search = arxiv.Search(query=query, max_results=5, sort_by=arxiv.SortCriterion.Relevance)
            output = []
            for paper in arxiv.Client().results(search):
                authors = ", ".join(author.name for author in paper.authors)
                output.append(
                    f"Title: {paper.title}\nAuthors: {authors}\nURL: {paper.entry_id}\nSummary: {paper.summary}"
                )
            return "\n\n".join(output) if output else "No research papers were found."
        except Exception as error:
            return f"arXiv search failed: {error}"

    tools = [rag_search, web_search, arxiv_search]
    llm = ChatGroq(model="openai/gpt-oss-20b", api_key=groq_api_key, temperature=0)
    return create_agent(llm.bind_tools(tools), tools)


def invoke_agent(question: str) -> str:
    agent = create_rsr_agent()
    history = []
    for message in st.session_state.messages:
        history.append({"role": message["role"], "content": message["content"]})
    history.append({"role": "user", "content": question})

    result = agent.invoke({
        "messages": [
            {"role": "system", "content": "You are RSR, a concise and helpful research and support agent. Use RAG for ABC Company questions, web search for current/general topics, and arXiv for academic papers. Remember and use information from earlier messages in this session."},
            *history,
        ]
    })
    return result["messages"][-1].content


if st.session_state.session_active:
    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "",
            placeholder="Ask RSR anything...",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Send question", use_container_width=True)

    if submitted and question.strip():
        st.session_state.messages.append({"role": "user", "content": question.strip()})
        with st.spinner("RSR is thinking..."):
            try:
                answer = invoke_agent(question.strip())
            except Exception as error:
                answer = f"I couldn't complete that request: {error}"
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
else:
    st.info("Start a session to begin asking RSR questions.")
