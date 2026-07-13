from langchain_core.documents import Document
from vector_store import VectorStoreManager
from main import build_rag_chain

def test_metadata_preservation():
    """Validates that document splitting maintains essential source metadata properties."""
    # Create mock document structure mirroring loader output
    mock_doc = Document(
        page_content="The quarterly revenue figures spiked by 15% due to enterprise integrations.",
        metadata={"source": "/path/to/docs/financials.pdf", "page": 2}
    )
    
    # Instantiate manager elements
    vstore = VectorStoreManager()
    
    # Test text_splitter behavior under isolation via patching or direct logic checks
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=0)
    splits = splitter.split_documents([mock_doc])
    
    assert len(splits) > 0
    # Ensure every single broken down fragment retains tracking indices
    for split in splits:
        assert "source" in split.metadata
        assert "page" in split.metadata
        assert split.metadata["source"] == "/path/to/docs/financials.pdf"

def test_rag_chain_structure():
    """Asserts that the built RAG chain correctly references context and response outputs."""
    # Setup a dummy/mock retriever that outputs predefined text blocks
    class MockRetriever:
        def invoke(self, query, **kwargs):
            return [
                Document(
                    page_content="Mock reference documentation.", 
                    metadata={"source": "test.pdf", "page": 0}
                )
            ]
        
        # Backward compatibility for older LangChain structure calls if invoked
        def get_relevant_documents(self, query):
            return self.invoke(query)

    mock_retriever = MockRetriever()
    chain = build_rag_chain(mock_retriever)
    
    # Verify input keys are validated by components correctly
    assert chain.input_keys == ["input"]
    assert "context" in chain.output_keys
    assert "answer" in chain.output_keys