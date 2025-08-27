"""Agent tools for multimodal search."""

import logging
from typing import List, Dict, Any

from .router import get_router

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultimodalSearchTools:
    """Tools for agent-based multimodal search."""
    
    def __init__(self):
        """Initialize search tools."""
        self.router = get_router()
    
    def search_text_only(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search only in text modality.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of text search results
        """
        results = self.router.search_text(query, k=k)
        return [
            {
                "clip_id": r.clip_id,
                "score": r.score,
                "modality": r.modality,
                "text": r.metadata.get("text", ""),
                "start_time": r.metadata.get("start_time"),
                "end_time": r.metadata.get("end_time")
            }
            for r in results
        ]
    
    def search_visual_only(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search only in visual modality.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of visual search results
        """
        results = self.router.search_images(query, k=k)
        return [
            {
                "clip_id": r.clip_id,
                "score": r.score,
                "modality": r.modality,
                "image_path": r.metadata.get("image_path", ""),
                "timestamp": r.metadata.get("timestamp"),
                "frame_number": r.metadata.get("frame_number")
            }
            for r in results
        ]
    
    def search_multimodal(
        self, 
        query: str, 
        k: int = 5, 
        text_weight: float = 0.6,
        visual_weight: float = 0.4
    ) -> List[Dict[str, Any]]:
        """Search across multiple modalities with fusion.
        
        Args:
            query: Search query
            k: Number of results
            text_weight: Weight for text modality
            visual_weight: Weight for visual modality
            
        Returns:
            List of fused search results
        """
        results = self.router.search_fusion(
            query, 
            k=k, 
            w_text=text_weight, 
            w_image=visual_weight
        )
        
        return [
            {
                "clip_id": r.clip_id,
                "score": r.score,
                "modality": r.modality,
                "fusion_score": r.metadata.get("fusion_score"),
                "text_score": r.metadata.get("text_score", 0.0),
                "image_score": r.metadata.get("image_score", 0.0),
                "best_text": r.metadata.get("best_text"),
                "best_image": r.metadata.get("best_image")
            }
            for r in results
        ]


# Global tools instance
_tools = None

def get_tools() -> MultimodalSearchTools:
    """Get global search tools instance."""
    global _tools
    if _tools is None:
        _tools = MultimodalSearchTools()
    return _tools
