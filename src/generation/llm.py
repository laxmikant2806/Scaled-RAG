import os
import yaml
from typing import Optional, Any
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from src.utils.logger import setup_logger

load_dotenv()


logger = setup_logger(__name__)

class LLMService:
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        gen_config = self.config["generation"]
        provider = gen_config.get("provider", "groq")
        model_name = gen_config.get("model_name", "llama3-70b-8192")
        temperature = gen_config.get("temperature", 0.1)
        max_tokens = gen_config.get("max_tokens", 1024)
        
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            logger.error("GROQ_API_KEY not found in environment variables.")
            raise ValueError("GROQ_API_KEY is required.")
            
        logger.info(f"Initializing LLM ({provider}): {model_name}")
        
        self.llm = ChatGroq(
            temperature=temperature,
            model_name=model_name,
            max_tokens=max_tokens,
            groq_api_key=api_key
        )

    def get_llm(self):
        return self.llm
    
    def generate(self, messages: list) -> str:
        """Simple generation wrapper."""
        response = self.llm.invoke(messages)
        return response.content

    # Streaming support is built-in to LangChain invoke/stream methods
