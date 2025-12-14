import pandas as pd
from datasets import Dataset
from ragas import evaluate
from src.evaluation.metrics import CORE_METRICS, RagasConfig
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class EvaluationRunner:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = RagasConfig(config_path)
        
    def run_evaluation(self, test_data: list):
        """
        Runs evaluation on a list of dicts.
        test_data format:
        [
            {
                "question": "...",
                "answer": "...",
                "contexts": ["..."],
                "ground_truth": "..."
            },
            ...
        ]
        """
        logger.info("Starting Evaluation...")
        
        # Convert to Dataset
        dataset = Dataset.from_pandas(pd.DataFrame(test_data))
        
        # Run Evaluation
        results = evaluate(
            dataset=dataset,
            metrics=CORE_METRICS,
            llm=self.config.get_eval_llm(),
            embeddings=self.config.get_eval_embeddings()
        )
        
        logger.info(f"Evaluation Results: {results}")
        
        # Save results
        df = results.to_pandas()
        df.to_csv("logs/evaluation_results.csv", index=False)
        return results

if __name__ == "__main__":
    # Dummy data for testing
    runner = EvaluationRunner()
    dummy_data = [{
        "question": "What is semantic chunking?",
        "answer": "Semantic chunking splits text based on meaning.",
        "contexts": ["Semantic chunking uses embedding similarity to find breakpoints."],
        "ground_truth": "Semantic chunking is a technique to divide text by meaning."
    }]
    runner.run_evaluation(dummy_data)
