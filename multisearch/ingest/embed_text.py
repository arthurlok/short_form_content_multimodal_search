"""Text embedding using SentenceTransformers."""

import logging
from typing import List, Union
import numpy as np

from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextEmbedder:
    """Text embedding using SentenceTransformers."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize text embedder.
        
        Args:
            model_name: Name of the SentenceTransformer model
        """
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the embedding model."""
        if self._model is None:
            logger.info(f"Loading text embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    def embed(self, texts: Union[str, List[str]], normalize: bool = True) -> Union[List[float], List[List[float]]]:
        """Embed text(s) into vector representations.
        
        Args:
            texts: Single text string or list of texts
            normalize: Whether to normalize embeddings to unit length
            
        Returns:
            Embedding vector(s) as list(s) of floats
        """
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False
        
        # Generate embeddings
        embeddings = self.model.encode(
            texts, 
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )
        
        # Convert to list format
        embeddings_list = embeddings.tolist()
        
        # Return single embedding if single input
        if single_input:
            return embeddings_list[0]
        
        return embeddings_list
    
    def similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Cosine similarity score between -1 and 1
        """
        embeddings = self.embed([text1, text2])
        emb1, emb2 = np.array(embeddings[0]), np.array(embeddings[1])
        
        # Compute cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(similarity)


# Global instance for convenience
_embedder = None

def get_embedder() -> TextEmbedder:
    """Get global text embedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedder()
    return _embedder


def embed_text(texts: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
    """Convenience function for text embedding.
    
    Args:
        texts: Text(s) to embed
        
    Returns:
        Embedding vector(s)
    """
    embedder = get_embedder()
    return embedder.embed(texts)
