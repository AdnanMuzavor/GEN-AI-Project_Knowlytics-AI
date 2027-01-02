
import sqlite3
from pathlib import Path

import streamlit as st
import uuid

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATABASE_DIR = PROJECT_ROOT / "data" / "databases"

from knowlytics_ai.services.chat_service import ask_assistant

from knowlytics_ai.services.document_service import (
    index_uploaded_document,
    delete_indexed_document,
    get_document_id,
)
from knowlytics_ai.services.rag_service import ask_documents

DATABASE_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Knowlytics AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Give this conversation a unique identifier.
#
# setdefault creates the ID only if it does not already exist.
# Therefore, ordinary Streamlit reruns retain the same conversation.
st.session_state.setdefault(
    "chat_thread_id",
    str(uuid.uuid4()),
)


# ============================================================
# 2. SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "active_page": "Overview",
    "documents": [],
    "database_connected": False,
    "database_path": None,
    "database_name": None,
    "database_tables": [],
    "chat_history": [],
    "query_history": [],
    "upload_widget_version": 0,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 3. CUSTOM THEME AND CSS
# ============================================================

st.markdown(
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    /* ---------------- GLOBAL ---------------- */

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #0B1120;
    }

    [data-testid="stHeader"] {
        background-color: #0B1120;
    }

    /* ---------------- SIDEBAR ---------------- */

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263244;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #CBD5E1 !important;
    }

    /* ---------------- TEXT ---------------- */

    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li {
        color: #E2E8F0;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #F8FAFC !important;
    }

    label,
    [data-testid="stWidgetLabel"] p {
        color: #CBD5E1 !important;
    }

    .brand {
        font-size: 25px;
        font-weight: 800;
        color: #F8FAFC;
        margin-bottom: 0;
    }

    .brand-accent {
        color: #38BDF8;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 13px;
    }

    .section-title {
        font-size: 26px;
        font-weight: 700;
        color: #F8FAFC;
    }

    .section-description {
        color: #94A3B8;
        margin-bottom: 25px;
    }

    .small-muted {
        font-size: 12px;
        color: #94A3B8;
    }

    /* ---------------- BUTTONS ---------------- */

    .stButton > button,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"] {
        background-color: #1E293B !important;
        color: #E2E8F0 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background-color: #334155 !important;
        color: #FFFFFF !important;
        border-color: #38BDF8 !important;
    }

    .stButton > button:focus:not(:active) {
        color: #FFFFFF !important;
        border-color: #38BDF8 !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2) !important;
    }

    /* Primary buttons */

    .stButton > button[kind="primary"],
    [data-testid="stBaseButton-primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #3B82F6 !important;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
    }

    /* Disabled buttons */

    .stButton > button:disabled {
        background-color: #1E293B !important;
        color: #64748B !important;
        border-color: #334155 !important;
        cursor: not-allowed;
    }

    /* ---------------- CARDS ---------------- */

    .metric-card {
        background-color: #172235 !important;
        border: 1px solid #28364A;
        border-radius: 12px;
        padding: 20px;
    }

    .metric-label {
        font-size: 13px;
        color: #94A3B8 !important;
    }

    .metric-value {
        font-size: 27px;
        font-weight: 700;
        color: #F8FAFC !important;
        margin-top: 8px;
    }

    .metric-icon {
        font-size: 23px;
    }

    .info-card {
        background-color: #172235 !important;
        border: 1px solid #28364A;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
        color: #E2E8F0 !important;
    }

    .info-card h3,
    .info-card h4 {
        color: #F8FAFC !important;
    }

    .info-card p {
        color: #CBD5E1 !important;
    }

    /* ---------------- INPUTS ---------------- */

    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] {
        background-color: #172235 !important;
        color: #F8FAFC !important;
        border-color: #334155 !important;
    }

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder {
        color: #64748B !important;
    }

    /* ---------------- FILE UPLOADER ---------------- */

    [data-testid="stFileUploader"] {
        background-color: #172235;
        border: 1px dashed #475569;
        border-radius: 12px;
        padding: 12px;
    }

    [data-testid="stFileUploader"] section {
        background-color: #172235 !important;
    }

    [data-testid="stFileUploader"] button {
        background-color: #1E293B !important;
        color: #E2E8F0 !important;
        border: 1px solid #475569 !important;
    }

    /* ---------------- CHAT ---------------- */

    [data-testid="stChatMessage"] {
        background-color: #172235 !important;
        border: 1px solid #28364A !important;
        border-radius: 12px;
    }

    [data-testid="stChatMessage"] p {
        color: #E2E8F0 !important;
    }

    [data-testid="stChatInput"] textarea {
        background-color: #172235 !important;
        color: #F8FAFC !important;
    }

    [data-testid="stChatInput"] {
        border-color: #334155 !important;
    }

    /* ---------------- EXPANDERS ---------------- */

    [data-testid="stExpander"] {
        background-color: #172235 !important;
        border: 1px solid #28364A !important;
        border-radius: 10px;
    }

    [data-testid="stExpander"] summary {
        color: #F8FAFC !important;
    }

    /* ---------------- TABLES ---------------- */

    [data-testid="stDataFrame"] {
        border: 1px solid #28364A;
        border-radius: 8px;
    }

    /* ---------------- DIVIDERS ---------------- */

    hr {
        border-color: #28364A !important;
    }

    /* ---------------- AI ASSISTANT ---------------- */

    /* Keep the chat workspace visually consistent. */
    [data-testid="stChatMessage"] {
        background: #172235 !important;
        border: 1px solid #28364A !important;
        border-radius: 14px !important;
        padding: 16px 20px !important;
        margin-bottom: 14px !important;
    }

    /* Assistant and user messages */
    [data-testid="stChatMessage"] p {
        color: #E2E8F0 !important;
        line-height: 1.7 !important;
    }

    /* Fixed bottom area behind chat input */
    [data-testid="stBottom"] {
        background: #0B1120 !important;
        border-top: 1px solid #263244 !important;
    }

    /* Chat input container */
    [data-testid="stChatInput"] {
        background: #172235 !important;
        border: 1px solid #334155 !important;
        border-radius: 14px !important;
        padding: 5px !important;
    }

    /* Actual text input */
    [data-testid="stChatInput"] textarea {
        background: #172235 !important;
        color: #F8FAFC !important;
        border: none !important;
        caret-color: #38BDF8 !important;
    }

    /* Placeholder */
    [data-testid="stChatInput"] textarea::placeholder {
        color: #94A3B8 !important;
    }

    /* Focus state */
    [data-testid="stChatInput"]:focus-within {
        border-color: #38BDF8 !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.12) !important;
    }

    /* Source selection area */
    .source-panel {
        background: #172235;
        border: 1px solid #28364A;
        border-radius: 12px;
        padding: 16px 18px;
        margin: 15px 0 25px 0;
    }

    .source-heading {
        color: #F8FAFC;
        font-size: 14px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .source-description {
        color: #94A3B8;
        font-size: 12px;
    }

    /* Empty conversation state */
    .chat-welcome {
        background: linear-gradient(
            135deg,
            #172235,
            #111C2E
        );
        border: 1px solid #28364A;
        border-radius: 16px;
        padding: 28px;
        margin: 22px 0;
    }

    .chat-welcome h3 {
        color: #F8FAFC !important;
        margin-bottom: 8px;
    }

    .chat-welcome p {
        color: #94A3B8 !important;
        font-size: 14px;
        line-height: 1.7;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. REUSABLE UI HELPERS
# ============================================================

def page_header(title, description):
    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-description">{description}</div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, icon):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def navigate_to(page):
    st.session_state.active_page = page


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            🧠 Knowlytics<span class="brand-accent"> AI</span>
        </div>
        <div class="subtitle">
            Enterprise Knowledge & Analytics
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.caption("WORKSPACE")

    pages = [
        "Overview",
        "Knowledge Base",
        "Database Connections",
        "AI Assistant",
        "Query History",
    ]

    selected_page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed",
        key="active_page",
    )

    st.divider()

    st.caption("CONNECTED SOURCES")

    if st.session_state.documents:
        st.success(
            f"{len(st.session_state.documents)} documents uploaded"
        )
    else:
        st.caption("No documents uploaded")

    if st.session_state.database_connected:
        st.success("SQLite connected")
    else:
        st.caption("No database connected")

    st.divider()

    st.markdown(
        """
        <div class="small-muted">
            Knowlytics AI v0.1.0<br>
            Powered by LangChain + Groq
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 6. OVERVIEW PAGE
# ============================================================

def show_overview():

    page_header(
        "Welcome to Knowlytics AI 👋",
        "Your intelligent workspace for documents and database analytics.",
    )

    total_documents = len(st.session_state.documents)

    database_status = (
        "Connected"
        if st.session_state.database_connected
        else "Not connected"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card("Documents Uploaded", total_documents, "📄")

    with col2:
        metric_card("Database Status", database_status, "🗄️")

    with col3:
        metric_card(
            "Questions Asked",
            len(st.session_state.query_history),
            "💬",
        )

    st.write("")
    st.subheader("Get started")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h3>📚 Knowledge Intelligence</h3>
                <p>
                    Upload your PDFs and documents.
                    Ask questions and extract valuable
                    information using AI.
                </p>
                <p class="small-muted">
                    Powered by RAG and vector search.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button(
            "Explore Knowledge Base",
            use_container_width=True,
            on_click=navigate_to,
            args=("Knowledge Base",),
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h3>📊 Database Intelligence</h3>
                <p>
                    Connect your SQL database and
                    discover insights using natural
                    language questions.
                </p>
                <p class="small-muted">
                    Powered by LangChain SQL capabilities.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button(
            "Connect Database",
            use_container_width=True,
            on_click=navigate_to,
            args=("Database Connections",),
        )

    st.write("")
    st.subheader("Recent activity")

    if not st.session_state.query_history:
        st.info("Your recent queries will appear here.")
    else:
        for item in reversed(st.session_state.query_history[-5:]):
            st.write(f"💬 {item}")


# ============================================================
# 7. KNOWLEDGE BASE PAGE
# ============================================================



def show_knowledge_base():

    page_header(
        "Knowledge Base",
        "Upload documents and build your own searchable knowledge base.",
    )

    st.subheader("Upload documents")

    # Changing the widget key after processing resets the uploader.
    uploader_key = (
        f"document_uploader_{st.session_state.upload_widget_version}"
    )

    uploaded_files = st.file_uploader(
        "Drag and drop your documents here",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=uploader_key,
        help="Supported formats: PDF, DOCX and TXT",
    )

    if uploaded_files:

        if st.button(
            "Add documents",
            type="primary",
            key="add_documents_button",
        ):

            indexed_count = 0
            duplicate_count = 0
            failed_count = 0

            for uploaded_file in uploaded_files:

                try:
                    file_bytes = uploaded_file.getvalue()

                    # Check identity before doing expensive indexing.
                    document_id = get_document_id(
                        uploaded_file.name,
                        file_bytes,
                    )

                    existing_ids = {
                        doc["document_id"]
                        for doc in st.session_state.documents
                    }

                    if document_id in existing_ids:
                        duplicate_count += 1
                        continue

                    with st.spinner(
                        f"Indexing {uploaded_file.name}..."
                    ):

                        result = index_uploaded_document(
                            filename=uploaded_file.name,
                            file_bytes=file_bytes,
                        )

                    st.session_state.documents.append({
                        "document_id": result["document_id"],
                        "content_hash": result["content_hash"],
                        "name": result["filename"],
                        "stored_path": result["stored_path"],
                        "size": uploaded_file.size,
                        "status": "Indexed",
                        "chunk_count": result["chunk_count"],
                        "type": (
                            uploaded_file.name
                            .rsplit(".", 1)[-1]
                            .upper()
                        ),
                    })

                    indexed_count += 1

                except Exception as error:

                    failed_count += 1

                    st.error(
                        f"Failed to index {uploaded_file.name}: {error}"
                    )

            if indexed_count:
                st.success(
                    f"Successfully indexed {indexed_count} document(s)."
                )

            if duplicate_count:
                st.info(
                    f"Skipped {duplicate_count} duplicate file(s). "
                    "They were already indexed."
                )

            if failed_count:
                st.warning(
                    f"Failed to index {failed_count} document(s)."
                )

            # Give the uploader a new widget identity.
            # This clears the previously selected files.
            st.session_state.upload_widget_version += 1

            st.rerun()

    st.divider()

    st.subheader("Your documents")

    if not st.session_state.documents:

        st.info(
            "No documents indexed yet. Upload your first document above."
        )

    else:

        for document in st.session_state.documents:

            with st.container(border=True):

                col1, col2, col3 = st.columns([4, 1.5, 0.7])

                with col1:

                    st.markdown(
                        f"**📄 {document['name']}**"
                    )

                    st.caption(
                        f"{document['type']} · "
                        f"{document['size'] / 1024:.1f} KB · "
                        f"{document['chunk_count']} chunks"
                    )

                with col2:
                    st.success("Indexed")

                with col3:

                    if st.button(
                        "🗑️",
                        key=f"delete_{document['document_id']}",
                        help="Delete this document",
                    ):

                        try:

                            delete_indexed_document(document)

                            st.session_state.documents = [
                                doc
                                for doc in st.session_state.documents
                                if doc["document_id"]
                                != document["document_id"]
                            ]

                            st.success(
                                f"{document['name']} deleted successfully."
                            )

                            st.rerun()

                        except Exception as error:

                            st.error(
                                f"Could not delete "
                                f"{document['name']}: {error}"
                            )

    st.divider()

    st.caption(
        "Documents are processed and indexed in ChromaDB "
        "for retrieval-augmented question answering."
    )


# ============================================================
# 8. DATABASE CONNECTION PAGE
# ============================================================

def test_sqlite_connection(database_path):

    path = Path(database_path).expanduser()

    if not path.is_file():
        raise FileNotFoundError(
            f"Database file not found: {path}"
        )

    if path.suffix.lower() not in [".db", ".sqlite", ".sqlite3"]:
        raise ValueError("Please provide a SQLite database file.")

    uri = path.resolve().as_uri() + "?mode=ro"

    connection = sqlite3.connect(
        uri,
        uri=True,
        timeout=5,
    )

    try:
        cursor = connection.cursor()
        cursor.execute("PRAGMA query_only = ON")

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """)

        tables = [row[0] for row in cursor.fetchall()]

        return tables

    finally:
        connection.close()


def show_database_connections():

    page_header(
        "Database Connections",
        "Connect your structured data sources to unlock AI-powered analytics.",
    )

    st.subheader("Add a connection")

    database_type = st.selectbox(
        "Select database type",
        ["SQLite", "PostgreSQL (Coming Soon)", "MySQL (Coming Soon)"],
    )

    if database_type != "SQLite":
        st.info(
            f"{database_type} support will be added in a future version."
        )
        return

    st.markdown(
        """
        <div class="info-card">
            <h4>🗄️ SQLite Database</h4>
            <p class="small-muted">
                Provide the path to an existing SQLite database
                on the machine running Knowlytics AI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    database_path = st.text_input(
        "Database file path",
        placeholder="C:\\databases\\company.db",
        help="Enter the path to an existing .db, .sqlite or .sqlite3 file.",
    )

    if st.button("Test Connection", type="primary"):

        if not database_path.strip():
            st.error("Please enter a database path.")

        else:

            try:
                tables = test_sqlite_connection(database_path)

                st.session_state.database_connected = True
                st.session_state.database_path = str(
                    Path(database_path).expanduser().resolve()
                )
                st.session_state.database_name = (
                    Path(database_path).name
                )
                st.session_state.database_tables = tables

                st.success(
                    "Database connection successful! 🎉"
                )

            except (sqlite3.Error, OSError, ValueError) as error:

                st.session_state.database_connected = False
                st.session_state.database_path = None
                st.session_state.database_name = None
                st.session_state.database_tables = []

                st.error(f"Connection failed: {error}")

    if st.session_state.database_connected:

        st.divider()
        st.subheader("Connected database")

        st.success(
            f"Connected: {st.session_state.database_name}"
        )

        st.caption(st.session_state.database_path)

        st.metric(
            "Tables discovered",
            len(st.session_state.database_tables),
        )

        if st.session_state.database_tables:

            st.subheader("Database schema overview")

            for table in st.session_state.database_tables:

                with st.expander(f"📋 {table}"):

                    connection = sqlite3.connect(
                        Path(
                            st.session_state.database_path
                        ).resolve().as_uri() + "?mode=ro",
                        uri=True,
                    )

                    try:
                        cursor = connection.cursor()

                        safe_table = table.replace('"', '""')

                        cursor.execute(
                            f'PRAGMA table_info("{safe_table}")'
                        )

                        columns = cursor.fetchall()

                        st.dataframe(
                            [
                                {
                                    "Column": col[1],
                                    "Data Type": col[2],
                                    "Primary Key": bool(col[5]),
                                }
                                for col in columns
                            ],
                            use_container_width=True,
                            hide_index=True,
                        )

                    finally:
                        connection.close()

        else:
            st.warning("The connected database has no user tables.")

        if st.button("Disconnect Database"):
            st.session_state.database_connected = False
            st.session_state.database_path = None
            st.session_state.database_name = None
            st.session_state.database_tables = []
            st.rerun()


# ============================================================
# 9. AI ASSISTANT PAGE
# ============================================================


def show_assistant():

    page_header(
        "AI Assistant",
        "Your intelligent workspace for document-based "
        "question answering and database analytics.",
    )

    # --------------------------------------------------
    # SOURCE SELECTION
    # --------------------------------------------------

    st.markdown(
        """
        <div class="source-panel">
            <div class="source-heading">
                CONNECTED KNOWLEDGE SOURCES
            </div>
            <div class="source-description">
                Choose which information sources Knowlytics AI
                should use to answer your question.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:

        use_documents = st.checkbox(
            "📚 Knowledge Base",
            value=bool(st.session_state.documents),
            disabled=not bool(st.session_state.documents),
            help="Search your indexed PDF, DOCX and TXT documents.",
        )

        if st.session_state.documents:
            st.caption(
                f"{len(st.session_state.documents)} "
                "indexed document(s) available"
            )
        else:
            st.caption("Upload documents to enable this source.")

    with col2:

        use_database = st.checkbox(
            "🗄️ Connected Database",
            value=st.session_state.database_connected,
            disabled=not st.session_state.database_connected,
            help="Query your connected SQL database.",
        )

        if st.session_state.database_connected:
            st.caption(
                f"Connected: {st.session_state.database_name}"
            )
        else:
            st.caption("Connect a database to enable this source.")

    st.divider()

    # --------------------------------------------------
    # CONVERSATION
    # --------------------------------------------------

    if not st.session_state.chat_history:

        st.markdown(
            """
            <div class="chat-welcome">
                <h3>👋 Welcome to Knowlytics AI</h3>
                <p>
                    Ask questions, explore your documents and
                    discover insights from your connected data.
                    Select a knowledge source above and start
                    your conversation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Things you can ask:**")

        example_col1, example_col2 = st.columns(2)

        with example_col1:
            st.markdown(
                """
                - Summarise the uploaded document.
                - What are the key findings?
                """
            )

        with example_col2:
            st.markdown(
                """
                - Find important information about a topic.
                - Compare information across documents.
                """
            )

    else:

        st.caption("CONVERSATION")

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                sources = message.get("sources", [])

                if sources:

                    with st.expander(
                        f"📚 View {len(sources)} retrieved source(s)"
                    ):

                        for source in sources:

                            page = source.get("page")

                            st.markdown(
                                f"**[{source['label']}] "
                                f"{source['source']}**"
                            )

                            if page is not None:
                                st.caption(f"Page: {page}")

                            st.write(source["content"])
                            st.divider()

    # --------------------------------------------------
    # USER QUESTION
    # --------------------------------------------------

    question = st.chat_input(
        "Ask Knowlytics AI anything..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question,
        })

        st.session_state.query_history.append(question)

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    sources = []

                    if use_documents and use_database:

                        response = (
                            "Using documents and databases together "
                            "is not supported yet. Please select "
                            "one source at a time."
                        )

                    elif use_documents:

                        result = ask_documents(question)

                        response = result["answer"]
                        sources = result["sources"]

                    elif use_database:

                        response = (
                            "Database question answering will be "
                            "available in the upcoming SQL "
                            "intelligence milestone."
                        )

                    else:

                        response = ask_assistant(
                            question=question,
                            thread_id=st.session_state.chat_thread_id,
                        )

                    st.markdown(response)

                    if sources:

                        with st.expander(
                            f"📚 View {len(sources)} retrieved source(s)"
                        ):

                            for source in sources:

                                st.markdown(
                                    f"**[{source['label']}] "
                                    f"{source['source']}**"
                                )

                                if source.get("page") is not None:
                                    st.caption(
                                        f"Page: {source['page']}"
                                    )

                                st.write(source["content"])
                                st.divider()

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response,
                        "sources": sources,
                    })

                except Exception:

                    st.error(
                        "Unable to generate a response. "
                        "Please check the application logs."
                    )

                    st.exception(Exception)

        


# ============================================================
# 10. QUERY HISTORY PAGE
# ============================================================

def show_history():

    page_header(
        "Query History",
        "Review questions previously asked in Knowlytics AI.",
    )

    if not st.session_state.query_history:

        st.info("No query history available yet.")

    else:

        for index, question in enumerate(
            reversed(st.session_state.query_history),
            start=1,
        ):

            with st.expander(
                f"Query {index}: {question}"
            ):
                st.write(question)

    if st.session_state.query_history:

        st.button(
            "Clear query history",
            type="secondary",
            on_click=lambda: st.session_state.update(
                query_history=[]
            ),
        )


# ============================================================
# 11. APPLICATION ROUTER
# ============================================================

PAGE_FUNCTIONS = {
    "Overview": show_overview,
    "Knowledge Base": show_knowledge_base,
    "Database Connections": show_database_connections,
    "AI Assistant": show_assistant,
    "Query History": show_history,
}

PAGE_FUNCTIONS[selected_page]()
