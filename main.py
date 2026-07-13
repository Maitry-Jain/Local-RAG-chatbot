import os
from langchain_ollama import ChatOllama
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from vector_store import VectorStoreManager

def build_rag_chain(retriever):
    """Builds the modern LangChain LCEL RAG chain pipeline with explicit few-shot examples."""
    llm = ChatOllama(model="llama3.1", temperature=0)

    system_prompt = (
        "You are an expert document assistant. Answer ONLY using the retrieved "
        "context below — never use your own general knowledge, even if you "
        "recognize the topic. If the context is empty, or doesn't actually "
        "cover what the question is asking, you MUST start your response with "
        "the exact tag [NOT_FOUND] and say so — do not partially answer from "
        "memory afterward. Do not blend outside knowledge with the context "
        "under any circumstances.\n\n"
        "Example of a failure case:\n"
        "User: How many leaves can I take?\n"
        "Context: (Some slides about Iris flowers)\n"
        "Your Response: [NOT_FOUND] There is no mention of employee leaves in the provided context.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)


def extract_and_display_sources(context_docs, answer):
    """Parses retrieved context fragments to format unique source citations,
    with a multi-layer filter to suppress sources on refusal answers."""

    # Defense in depth: if retrieval (e.g. a score_threshold retriever) found
    # nothing relevant, there's nothing to cite — regardless of what the LLM
    # says, since the LLM can hedge in prose without using the [NOT_FOUND] tag.
    if not context_docs:
        print("\n Sources Used:\n- No relevant sources found for this query in the documents.")
        print("-" * 60)
        return

    # Trust the explicit [NOT_FOUND] tag from the prompt as the next signal.
    # A keyword net (matching phrases like "not mentioned") sounds safer but
    # actually cuts both ways: it will also fire on genuine answers that
    # happen to contain those words (e.g. summarizing a document that itself
    # says something wasn't mentioned in a meeting), wrongly hiding real sources.
    has_not_found_tag = "[not_found]" in answer.lower()

    if has_not_found_tag:
        print("\n Sources Used:\n- No relevant sources found for this query in the documents.")
        print("-" * 60)
        return

    # Normal source printing if it's a real answer
    print("\n Sources Used:")
    seen_sources = set()
    has_sources = False

    for doc in context_docs:
        source_path = doc.metadata.get("source", "Unknown Document")
        filename = os.path.basename(source_path)
        page = doc.metadata.get("page", 0) + 1
        
        citation = f"- {filename} (Page {page})"
        if citation not in seen_sources:
            print(citation)
            seen_sources.add(citation)
            has_sources = True

    if not has_sources:
        print("- No verifiable document sources identified for this answer.")
    print("-" * 60)

def main():
    print(" Initializing Chat-With-Documents RAG System...")

    # Initialize the vector store component
    vstore_manager = VectorStoreManager()

    # score_threshold filters out irrelevant chunks BEFORE the LLM sees them,
    # so the LLM can't accidentally cite something unrelated. The right cutoff
    # depends on your embedding model (mxbai-embed-large here) — start with
    # SCORE_THRESHOLD = None (off), run a query you know should fail (like
    # "difference between random forest and decision tree" against docs that
    # don't cover it), then call:
    #   vstore_manager.get_relevant_docs_with_scores("your query")
    # to see the actual scores and pick a cutoff between "clearly relevant"
    # and "clearly not" results.
    SCORE_THRESHOLD = None
    retriever = vstore_manager.get_retriever(score_threshold=SCORE_THRESHOLD)

    # Build RAG Chain
    rag_chain = build_rag_chain(retriever)
    print(" RAG system ready. Type 'exit' or 'quit' to close.")

    # Interactive User Loop
    while True:
        try:
            query = input("\n Ask a question about your documents: ")
            if query.strip().lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
            if not query.strip():
                continue

            print(" Processing...")
            response = rag_chain.invoke({"input": query})
            
            raw_answer = response["answer"]
            
            # Clean up the tag for a pristine user experience
            clean_answer = raw_answer.replace("[NOT_FOUND]", "").strip()

            print(f"\n Answer:\n{clean_answer}")
            
            # We still pass the raw_answer to the source extractor so it can look for the tag
            extract_and_display_sources(response["context"], raw_answer)

        except Exception as e:
            # Print the full traceback while developing so real bugs (typos,
            # Ollama not running, bad PDFs) don't get flattened into one vague
            # line. Swap this for a clean user-facing message once the app is
            # stable and you've handled the specific errors you expect.
            import traceback
            print(f" An error occurred: {e}")
            traceback.print_exc()

if __name__ == "__main__":
    main()