"""Data schemas for clip metadata and search results."""

from dataclasses import dataclass
from typing import Optional, List


@dataclass
class ClipMeta:
    """Metadata for a video clip."""
    clip_id: str         # filename stem
    path: str            # data/clips/clip.mp4
    title: Optional[str] = None
    hashtags: Optional[List[str]] = None
    duration: Optional[float] = None  # seconds
    
    
@dataclass
class SearchResult:
    """Result from multimodal search."""
    clip_id: str
    score: float
    modality: str  # 'text', 'image', 'audio', or 'fusion'
    metadata: Optional[dict] = None
    
    
@dataclass
class TranscriptSegment:
    """A segment of transcribed audio."""
    start_time: float  # seconds
    end_time: float    # seconds
    text: str
    confidence: Optional[float] = None
    

@dataclass
class KeyFrame:
    """A keyframe extracted from video."""
    timestamp: float  # seconds
    frame_path: str   # path to saved frame image
    frame_index: int  # frame number in sequence
