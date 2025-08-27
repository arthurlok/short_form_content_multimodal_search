"""Ingestion pipeline to process video clips."""

import json
import os
import glob
import logging
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from .asr import transcribe
from .keyframes import extract_keyframes
from .embed_text import embed_text
from .embed_image import embed_images

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database paths
TEXT_DB = "stores/text"
IMG_DB = "stores/image"


class IngestionPipeline:
    """Pipeline for ingesting and processing video clips."""
    
    def __init__(self):
        """Initialize the ingestion pipeline."""
        self.text_embedding_function = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
    def process_clip(self, video_path: str) -> Dict[str, Any]:
        """Process a single video clip.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Dictionary containing processing results
        """
        video_path = Path(video_path)
        stem = video_path.stem
        
        logger.info(f"Processing clip: {stem}")
        
        # Define output paths
        asr_json = Path(f"stores/asr/{stem}.json")
        keyframes_dir = Path(f"stores/keyframes/{stem}")
        
        results = {
            "clip_id": stem,
            "video_path": str(video_path),
            "asr_path": str(asr_json),
            "keyframes_dir": str(keyframes_dir),
            "text_segments": 0,
            "keyframes": 0,
            "errors": []
        }
        
        try:
            # 1. Extract audio transcription
            logger.info(f"Transcribing audio for {stem}")
            asr_result = transcribe(str(video_path), str(asr_json))
            results["text_segments"] = len(asr_result["segments"])
            
            # 2. Extract keyframes
            logger.info(f"Extracting keyframes for {stem}")
            keyframe_paths = extract_keyframes(str(video_path), str(keyframes_dir), fps=0.5)
            results["keyframes"] = len(keyframe_paths)
            
            # 3. Index text segments
            self._index_text_segments(stem, asr_result)
            
            # 4. Index keyframes
            if keyframe_paths:
                self._index_keyframes(stem, keyframe_paths)
            
            logger.info(f"Successfully processed {stem}: {results['text_segments']} segments, {results['keyframes']} frames")
            
        except Exception as e:
            error_msg = f"Error processing {stem}: {str(e)}"
            logger.error(error_msg)
            results["errors"].append(error_msg)
        
        return results
    
    def _index_text_segments(self, clip_id: str, asr_result: Dict[str, Any]) -> None:
        """Index text segments in Chroma vector database.
        
        Args:
            clip_id: Unique identifier for the clip
            asr_result: ASR transcription results
        """
        if not asr_result["segments"]:
            logger.warning(f"No text segments to index for {clip_id}")
            return
        
        # Prepare text data
        texts = []
        metadatas = []
        ids = []
        
        for i, segment in enumerate(asr_result["segments"]):
            if segment["text"].strip():  # Skip empty segments
                texts.append(segment["text"].strip())
                metadatas.append({
                    "clip_id": clip_id,
                    "segment_id": segment["id"],
                    "start_time": segment["start"],
                    "end_time": segment["end"],
                    "confidence": segment.get("avg_logprob", 0.0),
                    "modality": "text"
                })
                ids.append(f"{clip_id}-seg-{i}")
        
        if not texts:
            logger.warning(f"No valid text segments for {clip_id}")
            return
        
        # Index in Chroma
        text_vs = Chroma(
            persist_directory=TEXT_DB, 
            embedding_function=self.text_embedding_function
        )
        
        text_vs.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        text_vs.persist()
        
        logger.info(f"Indexed {len(texts)} text segments for {clip_id}")
    
    def _index_keyframes(self, clip_id: str, keyframe_paths: List[str]) -> None:
        """Index keyframes in Chroma vector database.
        
        Args:
            clip_id: Unique identifier for the clip
            keyframe_paths: List of paths to keyframe images
        """
        if not keyframe_paths:
            logger.warning(f"No keyframes to index for {clip_id}")
            return
        
        # Generate image embeddings
        try:
            embeddings = embed_images(keyframe_paths)
        except Exception as e:
            logger.error(f"Failed to generate image embeddings for {clip_id}: {e}")
            return
        
        if not embeddings:
            logger.warning(f"No image embeddings generated for {clip_id}")
            return
        
        # Prepare metadata
        metadatas = []
        ids = []
        documents = []  # Chroma requires documents even if empty
        
        for i, img_path in enumerate(keyframe_paths):
            # Extract timestamp from filename (kf_00001.jpg -> frame 1)
            frame_num = int(Path(img_path).stem.split('_')[1])
            timestamp = frame_num / 0.5  # Assuming 0.5 fps
            
            metadatas.append({
                "clip_id": clip_id,
                "image_path": img_path,
                "frame_number": frame_num,
                "timestamp": timestamp,
                "modality": "image"
            })
            ids.append(f"{clip_id}-img-{i}")
            documents.append("")  # Empty document for image
        
        # Index in Chroma
        img_vs = Chroma(persist_directory=IMG_DB, embedding_function=None)
        
        # Use low-level API to add embeddings directly
        img_vs._collection.upsert(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        img_vs.persist()
        
        logger.info(f"Indexed {len(embeddings)} keyframes for {clip_id}")
    
    def process_all_clips(self, clips_dir: str = "data/clips") -> List[Dict[str, Any]]:
        """Process all video clips in the clips directory.
        
        Args:
            clips_dir: Directory containing video clips
            
        Returns:
            List of processing results for each clip
        """
        clips_dir = Path(clips_dir)
        
        if not clips_dir.exists():
            logger.error(f"Clips directory not found: {clips_dir}")
            return []
        
        # Find all video files
        video_extensions = [".mp4", ".mov", ".m4v", ".avi", ".mkv"]
        video_files = []
        
        for ext in video_extensions:
            pattern = str(clips_dir / f"*{ext}")
            video_files.extend(glob.glob(pattern))
        
        if not video_files:
            logger.warning(f"No video files found in {clips_dir}")
            return []
        
        logger.info(f"Found {len(video_files)} video files to process")
        
        # Process each video file
        results = []
        for video_file in video_files:
            result = self.process_clip(video_file)
            results.append(result)
        
        # Print summary
        total_segments = sum(r["text_segments"] for r in results)
        total_keyframes = sum(r["keyframes"] for r in results)
        errors = sum(len(r["errors"]) for r in results)
        
        logger.info(f"Processing complete!")
        logger.info(f"Total clips: {len(results)}")
        logger.info(f"Total text segments: {total_segments}")
        logger.info(f"Total keyframes: {total_keyframes}")
        logger.info(f"Total errors: {errors}")
        
        return results


def ingest_clip(mp4_path: str) -> Dict[str, Any]:
    """Convenience function to process a single clip.
    
    Args:
        mp4_path: Path to video file
        
    Returns:
        Processing results
    """
    pipeline = IngestionPipeline()
    return pipeline.process_clip(mp4_path)


def ingest_all(clips_dir: str = "data/clips") -> List[Dict[str, Any]]:
    """Convenience function to process all clips.
    
    Args:
        clips_dir: Directory containing video clips
        
    Returns:
        List of processing results
    """
    pipeline = IngestionPipeline()
    return pipeline.process_all_clips(clips_dir)
