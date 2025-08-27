#!/usr/bin/env python3
"""Demo script for the multimodal search engine."""

import sys
import json
from pathlib import Path

def main():
    """Run a simple demo of the search functionality."""
    print("🎬 Multimodal Short-Form Content Search Demo")
    print("=" * 50)
    
    # Check if clips directory has any files
    clips_dir = Path("data/clips")
    video_files = list(clips_dir.glob("*.mp4")) + list(clips_dir.glob("*.mov"))
    
    if not video_files:
        print("❌ No video files found in data/clips/")
        print("\n📝 To get started:")
        print("1. Add some .mp4 or .mov files to data/clips/")
        print("2. Run: poetry run python -c \"from multisearch.ingest.pipeline import ingest_all; ingest_all()\"")
        print("3. Run: poetry run uvicorn app:app --reload")
        print("4. Visit http://localhost:8000/docs for the API interface")
        return
    
    print(f"📁 Found {len(video_files)} video files:")
    for video in video_files:
        print(f"   - {video.name}")
    
    # Check if vector stores exist
    stores_dir = Path("stores")
    text_db = stores_dir / "text"
    img_db = stores_dir / "image"
    
    if not text_db.exists() or not img_db.exists():
        print("\n⚠️  Vector databases not found. Run ingestion first:")
        print("   poetry run python -c \"from multisearch.ingest.pipeline import ingest_all; ingest_all()\"")
        return
    
    print("\n✅ Vector databases found!")
    
    # Try a simple search
    try:
        from multisearch.agent.router import search_fusion
        
        print("\n🔍 Testing search functionality...")
        results = search_fusion("person talking", k=3)
        
        if results:
            print(f"✅ Search working! Found {len(results)} results:")
            for i, result in enumerate(results, 1):
                print(f"   {i}. Clip: {result['clip_id']} (Score: {result['score']:.3f})")
        else:
            print("⚠️  No search results found")
            
    except Exception as e:
        print(f"❌ Search test failed: {e}")
        return
    
    print("\n🚀 System is ready! Next steps:")
    print("1. Start the API server: poetry run uvicorn app:app --reload")
    print("2. Visit http://localhost:8000/docs for the interactive API")
    print("3. Try searches like:")
    print("   - 'person playing basketball'")
    print("   - 'someone talking about technology'") 
    print("   - 'outdoor scene with trees'")


if __name__ == "__main__":
    main()
