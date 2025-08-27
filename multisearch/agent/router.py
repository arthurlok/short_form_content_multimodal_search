"""Search router for multimodal fusion search."""

import logging
from typing import List, Dict, Any, Optional
import numpy as np

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer

from ..index.schema import SearchResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database paths
TEXT_DB = "stores/text"
IMG_DB = "stores/image"


class MultimodalSearchRouter:
    """Router for multimodal search across text and image modalities."""
    
    def __init__(self):
        """Initialize the search router."""
        # Text embeddings (same as used for indexing)
        self.text_embedding_function = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # CLIP text encoder for image-text similarity
        self._clip_model = None
        
        # Vector stores
        self._text_vs = None
        self._img_vs = None
    
    @property
    def clip_model(self) -> SentenceTransformer:
        """Lazy load CLIP model for text-to-image search."""
        if self._clip_model is None:
            logger.info("Loading CLIP model for text-to-image search")
            self._clip_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32")
        return self._clip_model
    
    @property
    def text_vs(self) -> Chroma:
        """Lazy load text vector store."""
        if self._text_vs is None:
            self._text_vs = Chroma(
                persist_directory=TEXT_DB,
                embedding_function=self.text_embedding_function
            )
        return self._text_vs
    
    @property
    def img_vs(self) -> Chroma:
        """Lazy load image vector store."""
        if self._img_vs is None:
            self._img_vs = Chroma(
                persist_directory=IMG_DB,
                embedding_function=None  # We handle embeddings manually
            )
        return self._img_vs
    
    def search_text(self, query: str, k: int = 5) -> List[SearchResult]:
        """Search text segments.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of search results
        """
        try:
            # Search using similarity_search_with_relevance_scores
            results = self.text_vs.similarity_search_with_relevance_scores(query, k=k)
            
            search_results = []
            for doc, score in results:
                result = SearchResult(
                    clip_id=doc.metadata["clip_id"],
                    score=float(score),
                    modality="text",
                    metadata={
                        "text": doc.page_content,
                        "start_time": doc.metadata.get("start_time"),
                        "end_time": doc.metadata.get("end_time"),
                        "segment_id": doc.metadata.get("segment_id")
                    }
                )
                search_results.append(result)
            
            logger.info(f"Text search found {len(search_results)} results")
            return search_results
            
        except Exception as e:
            logger.error(f"Text search failed: {e}")
            return []
    
    def search_images(self, query: str, k: int = 5) -> List[SearchResult]:
        """Search keyframe images using text-to-image similarity.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of search results
        """
        try:
            # Encode query using CLIP text encoder
            query_embedding = self.clip_model.encode([query], normalize_embeddings=True)[0].tolist()
            
            # Search in image vector store
            results = self.img_vs._collection.query(
                query_embeddings=[query_embedding],
                n_results=k
            )
            
            search_results = []
            if results["metadatas"] and results["distances"]:
                for metadata, distance in zip(results["metadatas"][0], results["distances"][0]):
                    # Convert distance to similarity (Chroma returns cosine distance)
                    similarity = 1.0 - distance
                    
                    result = SearchResult(
                        clip_id=metadata["clip_id"],
                        score=float(similarity),
                        modality="image",
                        metadata={
                            "image_path": metadata.get("image_path"),
                            "timestamp": metadata.get("timestamp"),
                            "frame_number": metadata.get("frame_number")
                        }
                    )
                    search_results.append(result)
            
            logger.info(f"Image search found {len(search_results)} results")
            return search_results
            
        except Exception as e:
            logger.error(f"Image search failed: {e}")
            return []
    
    def search_fusion(
        self, 
        query: str, 
        k: int = 5, 
        w_text: float = 0.6, 
        w_image: float = 0.4
    ) -> List[SearchResult]:
        """Perform fusion search across text and image modalities.
        
        Args:
            query: Search query
            k: Number of results to return
            w_text: Weight for text modality
            w_image: Weight for image modality
            
        Returns:
            List of fused search results
        """
        # Ensure weights sum to 1
        total_weight = w_text + w_image
        if total_weight > 0:
            w_text = w_text / total_weight
            w_image = w_image / total_weight
        else:
            w_text, w_image = 0.5, 0.5
        
        logger.info(f"Fusion search: text_weight={w_text:.2f}, image_weight={w_image:.2f}")
        
        # Search each modality
        text_results = self.search_text(query, k=k*2)  # Get more results for fusion
        image_results = self.search_images(query, k=k*2)
        
        # Aggregate results by clip_id
        clip_scores = {}
        
        # Process text results
        text_scores = [r.score for r in text_results]
        if text_scores:
            text_scores = self._normalize_scores(text_scores)
            for i, result in enumerate(text_results):
                clip_id = result.clip_id
                if clip_id not in clip_scores:
                    clip_scores[clip_id] = {
                        "text_score": 0.0,
                        "image_score": 0.0,
                        "text_results": [],
                        "image_results": []
                    }
                clip_scores[clip_id]["text_score"] = max(
                    clip_scores[clip_id]["text_score"], 
                    text_scores[i]
                )
                clip_scores[clip_id]["text_results"].append(result)
        
        # Process image results
        image_scores = [r.score for r in image_results]
        if image_scores:
            image_scores = self._normalize_scores(image_scores)
            for i, result in enumerate(image_results):
                clip_id = result.clip_id
                if clip_id not in clip_scores:
                    clip_scores[clip_id] = {
                        "text_score": 0.0,
                        "image_score": 0.0,
                        "text_results": [],
                        "image_results": []
                    }
                clip_scores[clip_id]["image_score"] = max(
                    clip_scores[clip_id]["image_score"], 
                    image_scores[i]
                )
                clip_scores[clip_id]["image_results"].append(result)
        
        # Compute fusion scores
        fusion_results = []
        for clip_id, scores in clip_scores.items():
            fusion_score = w_text * scores["text_score"] + w_image * scores["image_score"]
            
            # Create fusion result with best sub-results
            best_text = max(scores["text_results"], key=lambda x: x.score) if scores["text_results"] else None
            best_image = max(scores["image_results"], key=lambda x: x.score) if scores["image_results"] else None
            
            metadata = {
                "fusion_score": fusion_score,
                "text_score": scores["text_score"],
                "image_score": scores["image_score"],
                "text_weight": w_text,
                "image_weight": w_image
            }
            
            # Add best sub-result metadata
            if best_text:
                metadata["best_text"] = best_text.metadata
            if best_image:
                metadata["best_image"] = best_image.metadata
            
            result = SearchResult(
                clip_id=clip_id,
                score=fusion_score,
                modality="fusion",
                metadata=metadata
            )
            fusion_results.append(result)
        
        # Sort by fusion score and return top k
        fusion_results.sort(key=lambda x: x.score, reverse=True)
        final_results = fusion_results[:k]
        
        logger.info(f"Fusion search returning {len(final_results)} results")
        return final_results
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to [0, 1] range.
        
        Args:
            scores: List of scores
            
        Returns:
            Normalized scores
        """
        if not scores:
            return []
        
        scores_array = np.array(scores)
        min_score = scores_array.min()
        max_score = scores_array.max()
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        normalized = (scores_array - min_score) / (max_score - min_score)
        return normalized.tolist()


# Global router instance
_router = None

def get_router() -> MultimodalSearchRouter:
    """Get global search router instance."""
    global _router
    if _router is None:
        _router = MultimodalSearchRouter()
    return _router


def search_fusion(query: str, k: int = 5, w_text: float = 0.6, w_img: float = 0.4) -> List[Dict[str, Any]]:
    """Convenience function for fusion search.
    
    Args:
        query: Search query
        k: Number of results
        w_text: Text weight
        w_img: Image weight
        
    Returns:
        List of search results as dictionaries
    """
    router = get_router()
    results = router.search_fusion(query, k=k, w_text=w_text, w_image=w_img)
    
    # Convert to dictionaries
    return [
        {
            "clip_id": r.clip_id,
            "score": r.score,
            "modality": r.modality,
            "metadata": r.metadata
        }
        for r in results
    ]
