"""FastAPI application for multimodal search."""

import logging
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from multisearch.agent.router import search_fusion
from multisearch.agent.tools import get_tools
from multisearch.ingest.pipeline import ingest_all, ingest_clip

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Multimodal Short-Form Search",
    description="AI-powered search engine for short-form content using multimodal embeddings",
    version="0.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class SearchQuery(BaseModel):
    """Search query request model."""
    q: str = Field(..., description="Search query text")
    k: int = Field(5, ge=1, le=50, description="Number of results to return")
    text_weight: float = Field(0.6, ge=0.0, le=1.0, description="Weight for text modality")
    image_weight: float = Field(0.4, ge=0.0, le=1.0, description="Weight for image modality")


class SearchResponse(BaseModel):
    """Search response model."""
    query: str
    results: List[Dict[str, Any]]
    total_results: int
    search_type: str


class IngestRequest(BaseModel):
    """Ingestion request model."""
    video_path: Optional[str] = Field(None, description="Path to specific video file")
    clips_dir: str = Field("data/clips", description="Directory containing video clips")


class IngestResponse(BaseModel):
    """Ingestion response model."""
    success: bool
    message: str
    processed_clips: int
    total_segments: int
    total_keyframes: int
    errors: List[str]


# API endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Multimodal Short-Form Search API",
        "version": "0.1.0",
        "description": "Search across text transcripts and visual content in short-form videos"
    }


@app.get("/health", response_model=Dict[str, str])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/search/multimodal", response_model=SearchResponse)
async def multimodal_search(query: SearchQuery):
    """Perform multimodal fusion search across text and visual content.
    
    This endpoint searches across both text transcripts and visual keyframes,
    combining the results using weighted fusion scoring.
    """
    try:
        logger.info(f"Multimodal search: '{query.q}' (k={query.k})")
        
        # Ensure weights sum to 1
        total_weight = query.text_weight + query.image_weight
        if total_weight > 0:
            text_weight = query.text_weight / total_weight
            image_weight = query.image_weight / total_weight
        else:
            text_weight = image_weight = 0.5
        
        # Perform search
        results = search_fusion(
            query=query.q,
            k=query.k,
            w_text=text_weight,
            w_img=image_weight
        )
        
        return SearchResponse(
            query=query.q,
            results=results,
            total_results=len(results),
            search_type="multimodal_fusion"
        )
        
    except Exception as e:
        logger.error(f"Multimodal search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/search/text", response_model=SearchResponse)
async def text_search(query: SearchQuery):
    """Search only in text transcripts."""
    try:
        logger.info(f"Text search: '{query.q}' (k={query.k})")
        
        tools = get_tools()
        results = tools.search_text_only(query.q, k=query.k)
        
        return SearchResponse(
            query=query.q,
            results=results,
            total_results=len(results),
            search_type="text_only"
        )
        
    except Exception as e:
        logger.error(f"Text search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/search/visual", response_model=SearchResponse)
async def visual_search(query: SearchQuery):
    """Search only in visual keyframes."""
    try:
        logger.info(f"Visual search: '{query.q}' (k={query.k})")
        
        tools = get_tools()
        results = tools.search_visual_only(query.q, k=query.k)
        
        return SearchResponse(
            query=query.q,
            results=results,
            total_results=len(results),
            search_type="visual_only"
        )
        
    except Exception as e:
        logger.error(f"Visual search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/ingest", response_model=IngestResponse)
async def ingest_videos(request: IngestRequest):
    """Ingest and process video clips for search indexing.
    
    This endpoint processes video files by:
    1. Extracting audio transcripts using Whisper
    2. Extracting keyframes using ffmpeg
    3. Generating embeddings for text and images
    4. Indexing everything in vector databases
    """
    try:
        if request.video_path:
            # Process single video
            logger.info(f"Ingesting single video: {request.video_path}")
            result = ingest_clip(request.video_path)
            
            return IngestResponse(
                success=len(result["errors"]) == 0,
                message=f"Processed video: {result['clip_id']}",
                processed_clips=1,
                total_segments=result["text_segments"],
                total_keyframes=result["keyframes"],
                errors=result["errors"]
            )
        else:
            # Process all videos in directory
            logger.info(f"Ingesting all videos from: {request.clips_dir}")
            results = ingest_all(request.clips_dir)
            
            total_segments = sum(r["text_segments"] for r in results)
            total_keyframes = sum(r["keyframes"] for r in results)
            all_errors = []
            for r in results:
                all_errors.extend(r["errors"])
            
            return IngestResponse(
                success=len(all_errors) == 0,
                message=f"Processed {len(results)} video clips",
                processed_clips=len(results),
                total_segments=total_segments,
                total_keyframes=total_keyframes,
                errors=all_errors
            )
            
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.get("/stats", response_model=Dict[str, Any])
async def get_stats():
    """Get statistics about indexed content."""
    try:
        # This is a simple implementation - could be enhanced with actual DB queries
        return {
            "status": "Stats endpoint not fully implemented",
            "note": "Would show number of indexed clips, segments, keyframes, etc."
        }
    except Exception as e:
        logger.error(f"Stats query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Stats query failed: {str(e)}")


# Legacy endpoint for backwards compatibility
@app.post("/multisearch", response_model=Dict[str, List[Dict[str, Any]]])
async def legacy_multisearch(body: SearchQuery):
    """Legacy endpoint for multimodal search (backwards compatibility)."""
    try:
        results = search_fusion(
            query=body.q,
            k=body.k,
            w_text=body.text_weight,
            w_img=body.image_weight
        )
        return {"results": results}
        
    except Exception as e:
        logger.error(f"Legacy search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
