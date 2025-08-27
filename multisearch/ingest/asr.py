"""Automatic Speech Recognition using Whisper."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any

from faster_whisper import WhisperModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WhisperASR:
    """Whisper-based automatic speech recognition."""
    
    def __init__(self, model_size: str = "small"):
        """Initialize Whisper model.
        
        Args:
            model_size: Size of Whisper model ('tiny', 'base', 'small', 'medium', 'large')
        """
        self.model_size = model_size
        self._model = None
    
    @property 
    def model(self) -> WhisperModel:
        """Lazy load the Whisper model."""
        if self._model is None:
            logger.info(f"Loading Whisper model: {self.model_size}")
            self._model = WhisperModel(self.model_size)
        return self._model
    
    def transcribe(self, audio_path: str, output_path: str) -> Dict[str, Any]:
        """Transcribe audio file and save results.
        
        Args:
            audio_path: Path to input audio/video file
            output_path: Path to save transcription JSON
            
        Returns:
            Dictionary containing transcription results
        """
        logger.info(f"Transcribing: {audio_path}")
        
        # Transcribe with VAD filtering for better segment detection
        segments, info = self.model.transcribe(
            audio_path, 
            vad_filter=True,
            word_timestamps=True
        )
        
        # Format results
        result = {
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "segments": []
        }
        
        for segment in segments:
            segment_data = {
                "id": segment.id,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "tokens": [token.word for token in segment.words] if segment.words else [],
                "temperature": segment.temperature,
                "avg_logprob": segment.avg_logprob,
                "compression_ratio": segment.compression_ratio,
                "no_speech_prob": segment.no_speech_prob
            }
            result["segments"].append(segment_data)
        
        # Save results
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Transcription saved: {output_path}")
        logger.info(f"Found {len(result['segments'])} segments in {info.language}")
        
        return result


def transcribe(mp4_path: str, out_json: str) -> Dict[str, Any]:
    """Convenience function for transcribing a single file.
    
    Args:
        mp4_path: Path to input video file
        out_json: Path to output JSON file
        
    Returns:
        Transcription results
    """
    asr = WhisperASR()
    return asr.transcribe(mp4_path, out_json)
