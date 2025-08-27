# Setup Guide

## Quick Start

1. **Install ffmpeg** (required for keyframe extraction):
   ```bash
   brew install ffmpeg
   ```

2. **Install Python dependencies**:
   ```bash
   poetry install --no-root
   ```

3. **Add video files** to `data/clips/` directory:
   - Supported formats: .mp4, .mov, .m4v, .avi, .mkv
   - Add some short-form content (TikTok, YouTube Shorts, etc.)

4. **Run ingestion pipeline**:
   ```bash
   poetry run python -c "from multisearch.ingest.pipeline import ingest_all; ingest_all()"
   ```

5. **Start the API server**:
   ```bash
   poetry run uvicorn app:app --reload
   ```

6. **Test the system**:
   - Visit http://localhost:8000/docs for interactive API
   - Or run: `poetry run python demo.py`

## API Endpoints

- **POST /search/multimodal** - Fusion search across text + visual
- **POST /search/text** - Text-only search  
- **POST /search/visual** - Visual-only search
- **POST /ingest** - Process new video files
- **GET /stats** - System statistics

## Example Usage

```python
import requests

# Search for content
response = requests.post("http://localhost:8000/search/multimodal", json={
    "q": "person playing basketball",
    "k": 5,
    "text_weight": 0.6,
    "image_weight": 0.4
})

results = response.json()
```

## Troubleshooting

### Import Errors
If you see `_lzma` module errors, this is a known issue with some Python installations but won't affect core functionality.

### No Results
- Ensure video files are in `data/clips/`
- Run ingestion pipeline first
- Check that ffmpeg is installed

### Performance
- First searches may be slow due to model loading
- Subsequent searches will be faster
- Consider using GPU for better performance

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Video Files   │───▶│  Ingestion      │───▶│  Vector Store   │
│   (data/clips)  │    │  Pipeline       │    │  (Chroma DB)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                               │
                               ▼
                    ┌─────────────────┐
                    │   Components    │
                    │                 │
                    │ • Whisper ASR   │
                    │ • FFmpeg        │
                    │ • CLIP          │
                    │ • SentenceT5    │
                    └─────────────────┘
                               │
                               ▼
                    ┌─────────────────┐
                    │  Search API     │
                    │  (FastAPI)      │
                    └─────────────────┘
```
