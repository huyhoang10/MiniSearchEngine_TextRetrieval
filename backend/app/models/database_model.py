from abc import ABC, abstractmethod
from langchain_chroma import Chroma

class VectorDB(ABC):
    @abstractmethod
    def search_top_k_similar(self, query, k=5):
        pass
    

class ChromaDB(VectorDB):
    def __init__(self, embedding_function, persist_directory, collection_name):
        self.embedding_function = embedding_function
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.vector_db = Chroma(
            embedding_function=embedding_function,
            persist_directory=persist_directory,
            collection_name=collection_name
        )
    
    def search_top_k_similar(self, query, k=5):
        result = self.vector_db.similarity_search(query, k=30)
        ranking = []
        for doc in result:
            paper_id = doc.metadata['id_paper']
            if paper_id not in ranking:
                ranking.append(paper_id)
            if len(ranking) == k:
                break
        return ranking
    