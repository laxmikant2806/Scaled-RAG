import argparse
import sys
import yaml
from src.indexing.pipeline import IndexingPipeline
from src.pipeline.rag_pipeline import RAGPipeline
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Production RAG System")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # helper for indexing
    idx_parser = subparsers.add_parser("index", help="Run indexing pipeline")
    
    # helper for query
    query_parser = subparsers.add_parser("ask", help="Ask a question")
    query_parser.add_argument("question", type=str, help="The question to ask")
    
    args = parser.parse_args()
    
    if args.command == "index":
        pipeline = IndexingPipeline()
        pipeline.run()
        
    elif args.command == "ask":
        pipeline = RAGPipeline()
        result = pipeline.run(args.question)
        print("\n=== Answer ===")
        print(result["answer"])
        print(f"\n[Latency: {result['latency']:.2f}s]")
        
        # print top citation source
        if result.get("citations"):
            print("\nSources:")
            seen = set()
            for cit in result["citations"]:
                src = cit.get("source", "Unknown")
                if src not in seen:
                    print(f"- {src}")
                    seen.add(src)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
