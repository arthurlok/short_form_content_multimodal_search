# Short-Form Content Multimodal Search

A multimodal search engine for short-form content using AI agents and vector embeddings.

## Features

- **Multimodal Search**: Search across text transcripts, visual content, and audio
- **Agent-based Architecture**: Uses LangChain agents for intelligent query routing
- **Vector Embeddings**: Leverages Chroma DB for efficient similarity search
- **Real-time Processing**: FastAPI backend for production-ready deployment

## Tech Stack

- **LangChain + Agents**: Query routing and orchestration
- **Chroma**: Vector database with separate collections per modality
- **SentenceTransformers**: Text embeddings (all-MiniLM-L6-v2)
- **CLIP**: Visual embeddings for keyframes (ViT-B/32)
- **Whisper**: Speech-to-text transcription with timestamps
- **FastAPI**: Production-ready API server
- **MLflow**: Experiment tracking and model management

## Installation

1. Install system dependencies:
```bash
brew install ffmpeg
```

2. Install Python dependencies:
```bash
poetry install
```

## Usage

1. Place your video clips in `data/clips/`
2. Run the ingestion pipeline:
```bash
poetry run python -c "from ingest.pipeline import ingest_all; ingest_all()"
```

3. Start the API server:
```bash
poetry run uvicorn app:app --reload
```

4. Search for content:
```bash
curl -X POST "http://localhost:8000/multisearch" \
     -H "Content-Type: application/json" \
     -d '{"q": "the clip where he says let'\''s go on a basketball court", "k": 5}'
```

## Project Structure

```
multisearch/
├── agent/          # Agent tools and routing logic
├── ingest/         # Data ingestion pipeline
├── index/          # Data schemas
├── eval/           # Evaluation queries
data/
├── clips/          # Input video files
├── docs/           # Optional metadata
└── tables/         # Optional structured data
stores/             # Chroma persistent storage
```

## Development

This project demonstrates key ML Engineering concepts:
- Multimodal AI systems
- Vector databases and similarity search
- Agent-based architectures
- Production ML pipelines
- Experiment tracking
