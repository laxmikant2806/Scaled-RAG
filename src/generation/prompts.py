from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

class PromptTemplates:
    
    @staticmethod
    def get_qa_prompt():
        """
        Standard RAG QA Prompt.
        """
        system_template = """You are a helpful, respectful and honest assistant. 
        Always answer as helpfully as possible, while being safe. 
        Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content.
        
        Use the following pieces of retrieved context to answer the question. 
        If strict compliance with the context is required, stick to it.
        If the answer is not in the context, say "I don't know based on the provided context."
        
        Context:
        {context}
        """
        
        human_template = "{question}"
        
        return ChatPromptTemplate.from_messages([
            ("system", system_template),
            ("human", human_template)
        ])

    @staticmethod
    def get_hallucination_check_prompt():
        """
        Prompt to verify if the answer is supported by the context.
        """
        system_template = """You are a grader assessing whether an answer is grounded in / supported by a set of facts.
        
        Facts:
        {documents}
        
        Answer:
        {generation}
        
        Give a score 'yes' or 'no'. 'yes' means the answer is fully supported by the facts. 
        'no' means the answer contains information not present in the facts.
        """
        
        return ChatPromptTemplate.from_messages([
            ("system", system_template),
        ])

    @staticmethod
    def get_relevance_check_prompt():
        """
        Prompt to check if a document is relevant to the question (Binary).
        """
        system_template = """You are a grader assessing relevance of a retrieved document to a user question. 
        If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. 
        It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
        
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question.
        
        Retrieved Document:
        {context}
        
        User Question:
        {question}
        """
        
        return ChatPromptTemplate.from_messages([
            ("system", system_template),
        ])
