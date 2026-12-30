"""
Evaluate answer quality on a PDF with the REAL models (needs GROQ_API_KEY).

    python -m evals.run_rag_eval report.pdf cases.txt

cases.txt, one per line:   question | page | reference answer (optional)
"""

import argparse
import io

from app.answer_eval import evaluate_rag_answers, parse_qa_cases
from app.llm_client import chat_text
from app.rag_chunker import chunk_text_with_metadata
from app.rag_embeddings import create_embeddings, create_query_embedding
from app.rag_llm import ask_with_context
from app.rag_loader import extract_text_from_pdf
from app.rag_retriever import HybridRetriever
from app.rag_vectorstore import VectorStore


def build_parser():

    parser = argparse.ArgumentParser(description="Evaluate DataMind AI RAG answers")
    parser.add_argument("pdf")
    parser.add_argument("cases")
    parser.add_argument("-k", type=int, default=4)

    return parser


def main(argv=None):

    args = build_parser().parse_args(argv)

    with open(args.pdf, "rb") as handle:

        _, pages = extract_text_from_pdf(io.BytesIO(handle.read()))

    chunks = chunk_text_with_metadata(pages, chunk_size=500, chunk_overlap=50)

    embeddings = create_embeddings([c["text"] for c in chunks])

    store = VectorStore(embedding_dim=embeddings.shape[1])
    store.add(embeddings, chunks)

    retriever = HybridRetriever(store, create_query_embedding)

    with open(args.cases, encoding="utf-8") as handle:

        cases = parse_qa_cases(handle.read())

    table, summary = evaluate_rag_answers(
        cases,
        retrieve_fn=lambda q, k: retriever.search(q, top_k=k),
        answer_fn=lambda q, c: ask_with_context(q, c),
        judge=lambda messages: chat_text(messages, temperature=0, max_tokens=20),
        k=args.k,
    )

    print(table.drop(columns=["Answer"]).to_string(index=False))
    print("\nAverages:", {k: (None if v is None else round(v, 2)) for k, v in summary.items()})

    return summary


if __name__ == "__main__":

    main()
