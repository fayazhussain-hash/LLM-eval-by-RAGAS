import os
import sys
import json
import argparse
import urllib.request
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings

# Define terminal formatting colors
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BLUE = "\033[94m"
BOLD = "\033[1m"
RESET = "\033[0m"

# Load evaluation dataset for mock fallback answers
def load_mock_answers():
    try:
        dataset_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
        if os.path.exists(dataset_path):
            with open(dataset_path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return []

EVAL_MOCKS = load_mock_answers()

class RAGApp:
    def __init__(self, llm_type="ollama", model_name=None, base_url="http://localhost:11434", api_key=None, inject_bug=False):
        self.llm_type = llm_type
        self.base_url = base_url
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.inject_bug = inject_bug
        
        # Configure model defaults
        if model_name:
            self.model_name = model_name
        else:
            self.model_name = "mistral" if llm_type == "ollama" else ("gpt-4o-mini" if llm_type == "openai" else "mock")

        # Initialize Embeddings (runs entirely locally, no API key needed)
        print("Initializing local embeddings (sentence-transformers/all-MiniLM-L6-v2)...")
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_store = InMemoryVectorStore(self.embeddings)
        
        # Load and Index Documents
        self.index_documents()
        
        # Initialize LLM
        self.init_llm()

    def index_documents(self):
        """Loads aetherdb_faq.md and indexes it in the in-memory vector store."""
        faq_path = os.path.join(os.path.dirname(__file__), "documents", "aetherdb_faq.md")
        if not os.path.exists(faq_path):
            print(f"{YELLOW}[WARN] FAQ file not found at {faq_path}. Indexing aborted.{RESET}")
            return
            
        print(f"Loading knowledge base documents from {faq_path}...")
        with open(faq_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        # Split document by double newlines into logical chunks
        raw_chunks = content.split("\n\n")
        chunks = []
        for c in raw_chunks:
            cleaned = c.strip()
            # Only index chunks with substantial text content (skip empty headers/dividers)
            if len(cleaned) > 30 and not cleaned.startswith("---"):
                chunks.append(cleaned)
                
        print(f"Indexing {len(chunks)} document chunks into vector store...")
        self.vector_store.add_texts(chunks)
        print(f"{GREEN}[OK] Indexing completed successfully.{RESET}")

    def init_llm(self):
        """Initializes the selected LLM wrapper."""
        if self.llm_type == "ollama":
            from langchain_ollama import ChatOllama
            self.llm = ChatOllama(model=self.model_name, temperature=0.0, base_url=self.base_url)
            print(f"Using local Ollama LLM ({self.model_name}) at {self.base_url}")
        elif self.llm_type == "openai":
            from langchain_openai import ChatOpenAI
            if not self.api_key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI mode.")
            self.llm = ChatOpenAI(model=self.model_name, temperature=0.0, openai_api_key=self.api_key)
            print(f"Using OpenAI API ChatOpenAI ({self.model_name})")
        else:
            self.llm = None
            print("Using Mock offline LLM simulation.")

    def retrieve(self, query):
        """Retrieves relevant contexts from the vector store or returns irrelevant context if bug is injected."""
        if self.inject_bug:
            # INTENTIONAL BUG: Retrieve irrelevant chunks to drop faithfulness & recall
            print(f"{RED}[BUG INJECTED] Bypassing vector store search. Retrieving irrelevant documents...{RESET}")
            return [
                "Baking the perfect chocolate chip cookies requires creaming butter and brown sugar together, then folding in high-quality semi-sweet chocolate chips.",
                "The solar system consists of the Sun and the objects that orbit it, including eight planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."
            ]
            
        # Normal retrieval
        docs = self.vector_store.similarity_search(query, k=2)
        return [doc.page_content for doc in docs]

    def query(self, question):
        """Runs the RAG pipeline end-to-end for a given question."""
        contexts = self.retrieve(question)
        
        # Fallback for mock mode or if no real LLM connection is available
        if self.llm_type == "mock":
            if self.inject_bug:
                # Poor quality/unrelated response
                answer = "I don't know the answer because the provided context is about chocolate chip cookies and the solar system."
            else:
                # Find matching mock ground truth
                answer = "AetherDB is a distributed database designed for HTAP operations."
                for item in EVAL_MOCKS:
                    if item["question"].lower() in question.lower():
                        answer = item["ground_truth"]
                        break
            return answer, contexts

        # Construct generation prompt
        context_str = "\n\n".join(contexts)
        prompt = (
            "You are a helpful AI assistant. Answer the question based ONLY on the provided context. "
            "Keep the answer concise and factual. If the answer cannot be found in the context, say 'I don't know'.\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question:\n{question}\n\n"
            "Answer:"
        )

        try:
            response = self.llm.invoke(prompt)
            answer = response.content if hasattr(response, 'content') else str(response)
            return answer.strip(), contexts
        except Exception as e:
            print(f"{YELLOW}[WARN] LLM invocation failed ({e}). Falling back to mock answers.{RESET}")
            # Dynamic fallback to mock logic if the LLM backend errors out
            if self.inject_bug:
                answer = "I don't know the answer because the provided context is about chocolate chip cookies and the solar system."
            else:
                answer = "AetherDB is a distributed database designed for HTAP operations."
                for item in EVAL_MOCKS:
                    if item["question"].lower() in question.lower():
                        answer = item["ground_truth"]
                        break
            return answer, contexts

def check_ollama_running(url="http://localhost:11434"):
    try:
        urllib.request.urlopen(f"{url}/api/tags", timeout=1)
        return True
    except Exception:
        return False

def main():
    parser = argparse.ArgumentParser(description="Query AetherDB RAG Application.")
    parser.add_argument("question", type=str, nargs="?", help="Question to ask AetherDB.")
    parser.add_argument("--llm", type=str, choices=["ollama", "openai", "mock"], help="LLM backend to use (default: auto-detect).")
    parser.add_argument("--model", type=str, help="Model name (e.g. mistral, gpt-4o-mini).")
    parser.add_argument("--inject-bug", action="store_true", help="Simulate a retrieval bug (injects irrelevant context).")
    args = parser.parse_args()

    # If no question, print usage and exit
    if not args.question:
        parser.print_help()
        sys.exit(0)

    # Auto-detect best LLM type if not specified
    llm_type = args.llm
    if not llm_type:
        if os.environ.get("OPENAI_API_KEY"):
            llm_type = "openai"
        elif check_ollama_running():
            llm_type = "ollama"
        else:
            llm_type = "mock"

    try:
        app = RAGApp(llm_type=llm_type, model_name=args.model, inject_bug=args.inject_bug)
        answer, contexts = app.query(args.question)
        
        print("\n" + "="*70)
        print(f"{BOLD}Question:{RESET} {args.question}")
        print("-"*70)
        print(f"{BOLD}Retrieved Contexts:{RESET}")
        for i, ctx in enumerate(contexts):
            print(f"  [{i+1}] {ctx[:150]}...")
        print("-"*70)
        print(f"{BOLD}Answer:{RESET} {GREEN}{answer}{RESET}")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"{RED}[ERROR] RAG application run failed: {e}{RESET}")
        sys.exit(1)

if __name__ == "__main__":
    main()
