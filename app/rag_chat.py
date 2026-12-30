import pandas as pd
import streamlit as st

from app.guardrails import redact_pii, sanitize_chunks
from app.llm_client import chat_text
from app.answer_eval import evaluate_rag_answers, parse_qa_cases
from app.rag_chunker import chunk_text_with_metadata
from app.rag_embeddings import create_embeddings, create_query_embedding
from app.rag_eval import compare_modes, parse_cases
from app.rag_llm import ask_with_context
from app.rag_loader import extract_text_from_pdf, get_pdf_metadata
from app.rag_query import rewrite_query
from app.rag_rerank import cross_encoder_scores
from app.rag_retriever import HybridRetriever
from app.rag_vectorstore import VectorStore
from app.usage_panel import show_usage_panel

MODE_LABELS = {
    "Hybrid (recommended)": "hybrid",
    "Vector only": "vector",
    "Keyword only": "keyword",
}

RAG_KEYS = [
    "rag_file_id", "rag_vectorstore", "rag_retriever", "rag_metadata",
    "rag_chunk_count", "rag_chat_history",
]


def _llm_for_rewrite(messages):

    return chat_text(messages, temperature=0.0, max_tokens=120)


def _judge(messages):

    return chat_text(messages, temperature=0.0, max_tokens=20)


MAX_JUDGED_CASES = 6


def _show_sources(sources):

    for src in sources:

        found_by = " + ".join(src.get("matched_by", [])) or "vector"

        st.markdown(
            f"**Page {src['page']}** · chunk {src['chunk_id']} · found by {found_by}"
        )

        st.caption(src["text"][:350] + ("..." if len(src["text"]) > 350 else ""))


def _evaluation_panel(retriever, top_k, use_reranker):

    with st.expander("Evaluate retrieval (compare search methods)"):

        st.caption(
            "Write test questions and the page that contains each answer, one per "
            "line, like:  What is the refund period? | 3 . We then measure how often "
            "each search method finds the right page."
        )

        text = st.text_area("Test questions", key="rag_eval_cases", height=140)

        if st.button("Run retrieval evaluation"):

            cases = parse_cases(text)

            if len(cases) < 2:

                st.warning("Add at least 2 lines in the format: question | page")

                return

            with st.spinner("Evaluating..."):

                table = compare_modes(retriever, cases, k=top_k, include_reranker=use_reranker)

            shown = table.copy()

            for col in ["Hit@K", "Precision@K", "Recall@K", "MRR"]:

                shown[col] = shown[col].map(lambda v: f"{v:.2f}")

            st.dataframe(shown, width="stretch", hide_index=True)

            st.caption(
                f"Top {top_k} chunks per question. Hit@K = right page found. "
                "MRR = how high the first right chunk is ranked."
            )

    with st.expander("Evaluate answer quality (LLM as a judge)"):

        st.caption(
            "One question per line:  question | page | reference answer (optional). "
            f"For each, the AI answers and a second AI call grades it on faithfulness "
            f"(no made-up facts), relevance and, if you gave a reference, correctness. "
            f"Uses several LLM calls per question, so at most {MAX_JUDGED_CASES} are run."
        )

        qa_text = st.text_area("Test cases", key="rag_qa_cases", height=120)

        if st.button("Run answer evaluation"):

            cases = parse_qa_cases(qa_text)[:MAX_JUDGED_CASES]

            if not cases:

                st.warning("Add at least one line in the format: question | page | reference")

                return

            with st.spinner("Answering and grading..."):

                table, summary = evaluate_rag_answers(
                    cases,
                    retrieve_fn=lambda q, k: retriever.search(q, top_k=k),
                    answer_fn=lambda q, chunks: ask_with_context(q, chunks),
                    judge=_judge,
                    k=top_k,
                )

            st.dataframe(table, width="stretch", hide_index=True)

            st.write({k: (None if v is None else round(v, 2)) for k, v in summary.items()})

            st.caption("A judge model can be wrong or biased: use the scores as a signal, not proof.")


def show_rag_chat():

    st.title("Chat With Your PDF")

    st.markdown("---")

    # =====================================================
    # Upload
    # =====================================================

    st.subheader("Upload PDF")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        key="rag_pdf_uploader"
    )

    if uploaded_file is not None:

        current_file_id = f"{uploaded_file.name}_{uploaded_file.size}"

        if st.session_state.get("rag_file_id") != current_file_id:

            with st.spinner("Reading PDF and building search index..."):

                try:

                    metadata = get_pdf_metadata(uploaded_file)

                    full_text, page_texts = extract_text_from_pdf(uploaded_file)

                    if not full_text or not full_text.strip():

                        st.error("No extractable text found in this PDF. It may be scanned/image-based.")

                        return

                    chunks_with_meta = chunk_text_with_metadata(
                        page_texts,
                        chunk_size=500,
                        chunk_overlap=50
                    )

                    for chunk in chunks_with_meta:

                        chunk["source"] = uploaded_file.name

                    chunk_texts_only = [c["text"] for c in chunks_with_meta]

                    embeddings = create_embeddings(chunk_texts_only)

                    if embeddings is None or len(embeddings) == 0:

                        st.error("Failed to create embeddings for this document.")

                        return

                    store = VectorStore(embedding_dim=embeddings.shape[1])

                    store.add(embeddings, chunks_with_meta)

                    st.session_state["rag_file_id"] = current_file_id
                    st.session_state["rag_vectorstore"] = store
                    st.session_state["rag_retriever"] = HybridRetriever(
                        store, create_query_embedding, reranker=cross_encoder_scores
                    )
                    st.session_state["rag_metadata"] = metadata
                    st.session_state["rag_chunk_count"] = len(chunks_with_meta)
                    st.session_state["rag_chat_history"] = []

                except Exception as e:

                    st.error(f"❌ Failed to process PDF: {e}")

                    return

        st.success("PDF Loaded Successfully")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric("Pages", st.session_state["rag_metadata"]["page_count"])

        with col2:

            st.metric("Chunks Created", st.session_state["rag_chunk_count"])

        with col3:

            st.metric("File Size", f"{st.session_state['rag_metadata']['file_size_kb']} KB")

        st.caption("Embedding Model: **all-MiniLM-L6-v2** | Vector Store: **FAISS** | Keyword Search: **BM25**")

    # =====================================================
    # Chat
    # =====================================================

    retriever = st.session_state.get("rag_retriever")

    if retriever is None or st.session_state["rag_vectorstore"].is_empty():

        st.info("Upload a PDF above to start asking questions.")

        return

    st.markdown("---")

    st.subheader("Ask a Question")

    with st.expander("Search settings"):

        mode_label = st.radio(
            "Search method", list(MODE_LABELS), key="rag_mode",
            help="Hybrid combines meaning-based (vector) and exact-word (keyword) search.",
        )

        top_k = st.slider("Passages to use", 2, 8, 4, key="rag_top_k")

        rewrite = st.checkbox(
            "Rewrite follow-up questions using the chat history", value=True, key="rag_rewrite"
        )

        mask_pii = st.checkbox(
            "Mask personal data (emails, phone numbers, card numbers) before sending text to the AI",
            value=True, key="rag_mask_pii",
        )

        use_reranker = st.checkbox(
            "Rerank results with a cross-encoder (more accurate, slower, downloads a ~90 MB model on first use)",
            value=False, key="rag_rerank",
        )

    if "rag_chat_history" not in st.session_state:

        st.session_state["rag_chat_history"] = []

    for turn in st.session_state["rag_chat_history"]:

        with st.chat_message(turn["role"]):

            st.markdown(turn["content"])

            if turn["role"] == "assistant":

                if turn.get("search_query"):

                    st.caption(f"Searched for: {turn['search_query']}")

                if turn.get("sources"):

                    with st.expander("Sources Used"):

                        _show_sources(turn["sources"])

    user_question = st.chat_input("Ask something about this PDF...")

    if user_question:

        history_before = list(st.session_state["rag_chat_history"])

        st.session_state["rag_chat_history"].append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            search_query = user_question

            with st.spinner("Searching document and thinking..."):

                try:

                    if rewrite:

                        search_query = rewrite_query(
                            user_question, history_before, _llm_for_rewrite
                        )

                    retrieved_chunks = retriever.search(
                        search_query,
                        top_k=top_k,
                        mode=MODE_LABELS[mode_label],
                        use_reranker=use_reranker,
                    )

                    # Guardrails: remove instructions hidden in the PDF and
                    # (optionally) mask personal data before the AI sees the text
                    retrieved_chunks = sanitize_chunks(retrieved_chunks)

                    masked_total = 0

                    if mask_pii:

                        for chunk in retrieved_chunks:

                            chunk["text"], counts = redact_pii(chunk["text"])

                            masked_total += sum(counts.values())

                    removed_total = sum(c["injection_removed"] for c in retrieved_chunks)

                    answer = ask_with_context(
                        question=user_question,
                        retrieved_chunks=retrieved_chunks,
                        chat_history=history_before
                    )

                except Exception as e:

                    answer = f"❌ Something went wrong: {e}"

                    retrieved_chunks = []
                    removed_total = 0
                    masked_total = 0

            st.markdown(answer)

            if removed_total:

                st.warning(
                    f"🛡️ {removed_total} sentence(s) in the document looked like instructions "
                    "to the AI and were removed before answering."
                )

            if masked_total:

                st.caption(f"🔒 {masked_total} personal data item(s) were masked before sending.")

            if search_query != user_question:

                st.caption(f"Searched for: {search_query}")

            if retrieved_chunks:

                with st.expander("Sources Used"):

                    _show_sources(retrieved_chunks)

        st.session_state["rag_chat_history"].append({
            "role": "assistant",
            "content": answer,
            "sources": retrieved_chunks,
            "search_query": search_query if search_query != user_question else "",
        })

    # =====================================================
    # Evaluate retrieval
    # =====================================================

    st.markdown("---")

    _evaluation_panel(retriever, top_k, use_reranker)

    show_usage_panel()

    # =====================================================
    # Clear
    # =====================================================

    st.markdown("---")

    if st.button("Clear PDF & Chat"):

        for key in RAG_KEYS:

            if key in st.session_state:

                del st.session_state[key]

        st.rerun()
