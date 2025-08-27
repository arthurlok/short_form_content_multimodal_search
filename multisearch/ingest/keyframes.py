"""Keyframe extraction using ffmpeg."""

import os
import math
import logging
from pathlib import Path
from typing import List, Optional

import ffmpeg

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class KeyFrameExtractor:
    """Extract keyframes from video files using ffmpeg."""
    
    def __init__(self, fps: float = 0.5, quality: int = 2):
        """Initialize keyframe extractor.
        
        Args:
            fps: Frames per second to extract (0.5 = one frame every 2 seconds)
            quality: JPEG quality (1-31, lower is better quality)
        """
        self.fps = fps
        self.quality = quality
    
    def extract_keyframes(self, video_path: str, output_dir: str) -> List[str]:
        """Extract keyframes from video file.
        
        Args:
            video_path: Path to input video file
            output_dir: Directory to save keyframes
            
        Returns:
            List of paths to extracted keyframe images
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Define output pattern
        output_pattern = output_dir / "kf_%05d.jpg"
        
        logger.info(f"Extracting keyframes from: {video_path}")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"FPS: {self.fps}, Quality: {self.quality}")
        
        try:
            # Extract keyframes using ffmpeg
            (
                ffmpeg
                .input(str(video_path))
                .filter('fps', fps=self.fps)
                .output(
                    str(output_pattern), 
                    vsync='vfr', 
                    **{'qscale:v': self.quality}
                )
                .overwrite_output()
                .run(quiet=True, capture_stdout=True, capture_stderr=True)
            )
            
            # Get list of extracted frames
            frame_files = sorted(output_dir.glob("kf_*.jpg"))
            frame_paths = [str(f) for f in frame_files]
            
            logger.info(f"Extracted {len(frame_paths)} keyframes")
            return frame_paths
            
        except ffmpeg.Error as e:
            error_msg = f"FFmpeg error: {e.stderr.decode() if e.stderr else str(e)}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e
    
    def get_video_info(self, video_path: str) -> dict:
        """Get video information using ffprobe.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing video metadata
        """
        try:
            probe = ffmpeg.probe(video_path)
            video_stream = next(
                (stream for stream in probe['streams'] if stream['codec_type'] == 'video'), 
                None
            )
            
            if video_stream is None:
                raise ValueError("No video stream found")
            
            return {
                'duration': float(probe['format']['duration']),
                'width': int(video_stream['width']),
                'height': int(video_stream['height']),
                'fps': eval(video_stream['r_frame_rate']),  # e.g., "30/1" -> 30.0
                'codec': video_stream['codec_name'],
                'bitrate': int(probe['format'].get('bit_rate', 0))
            }
            
        except Exception as e:
            logger.error(f"Error getting video info: {e}")
            raise


def extract_keyframes(mp4_path: str, out_dir: str, fps: float = 0.5) -> List[str]:
    """Convenience function for extracting keyframes.
    
    Args:
        mp4_path: Path to input video file
        out_dir: Output directory for keyframes
        fps: Frames per second to extract
        
    Returns:
        List of keyframe file paths
    """
    extractor = KeyFrameExtractor(fps=fps)
    return extractor.extract_keyframes(mp4_path, out_dir)
