"""Image embedding using CLIP."""

import logging
from typing import List, Union
import numpy as np
import torch
from PIL import Image

import open_clip

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImageEmbedder:
    """Image embedding using OpenCLIP."""
    
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai"):
        """Initialize image embedder.
        
        Args:
            model_name: CLIP model architecture
            pretrained: Pretrained weights to use
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self._model = None
        self._preprocess = None
        self._tokenizer = None
    
    @property
    def model(self):
        """Lazy load the CLIP model."""
        if self._model is None:
            logger.info(f"Loading CLIP model: {self.model_name} ({self.pretrained})")
            self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                self.model_name, 
                pretrained=self.pretrained
            )
            self._tokenizer = open_clip.get_tokenizer(self.model_name)
            self._model.eval()
        return self._model
    
    @property
    def preprocess(self):
        """Get preprocessing function."""
        if self._preprocess is None:
            _ = self.model  # Initialize model and preprocess
        return self._preprocess
    
    @property
    def tokenizer(self):
        """Get text tokenizer."""
        if self._tokenizer is None:
            _ = self.model  # Initialize model and tokenizer
        return self._tokenizer
    
    def embed_images(self, image_paths: List[str], normalize: bool = True) -> List[List[float]]:
        """Embed images into vector representations.
        
        Args:
            image_paths: List of paths to image files
            normalize: Whether to normalize embeddings to unit length
            
        Returns:
            List of embedding vectors
        """
        if not image_paths:
            return []
        
        # Load and preprocess images
        images = []
        valid_paths = []
        
        for img_path in image_paths:
            try:
                img = Image.open(img_path).convert("RGB")
                processed_img = self.preprocess(img)
                images.append(processed_img)
                valid_paths.append(img_path)
            except Exception as e:
                logger.warning(f"Failed to load image {img_path}: {e}")
                continue
        
        if not images:
            logger.warning("No valid images to embed")
            return []
        
        # Stack images into batch
        image_batch = torch.stack(images)
        
        # Generate embeddings
        with torch.inference_mode():
            image_features = self.model.encode_image(image_batch)
            
            if normalize:
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Convert to list format
        embeddings = image_features.cpu().numpy().tolist()
        
        logger.info(f"Generated embeddings for {len(embeddings)} images")
        return embeddings
    
    def embed_text(self, texts: List[str], normalize: bool = True) -> List[List[float]]:
        """Embed texts using CLIP text encoder.
        
        Args:
            texts: List of text strings
            normalize: Whether to normalize embeddings
            
        Returns:
            List of text embedding vectors
        """
        if not texts:
            return []
        
        # Tokenize texts
        text_tokens = self.tokenizer(texts)
        
        # Generate embeddings
        with torch.inference_mode():
            text_features = self.model.encode_text(text_tokens)
            
            if normalize:
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # Convert to list format
        embeddings = text_features.cpu().numpy().tolist()
        
        logger.info(f"Generated text embeddings for {len(embeddings)} texts")
        return embeddings
    
    def similarity(self, image_path: str, text: str) -> float:
        """Compute similarity between image and text.
        
        Args:
            image_path: Path to image file
            text: Text string
            
        Returns:
            Similarity score between 0 and 1
        """
        img_embeddings = self.embed_images([image_path])
        text_embeddings = self.embed_text([text])
        
        if not img_embeddings or not text_embeddings:
            return 0.0
        
        # Compute cosine similarity
        img_emb = np.array(img_embeddings[0])
        text_emb = np.array(text_embeddings[0])
        
        similarity = np.dot(img_emb, text_emb)
        return float(similarity)


# Global instance for convenience
_embedder = None

def get_embedder() -> ImageEmbedder:
    """Get global image embedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = ImageEmbedder()
    return _embedder


def embed_images(image_paths: List[str]) -> List[List[float]]:
    """Convenience function for image embedding.
    
    Args:
        image_paths: Paths to image files
        
    Returns:
        List of embedding vectors
    """
    embedder = get_embedder()
    return embedder.embed_images(image_paths)
