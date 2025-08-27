#!/usr/bin/env python3
"""Basic test to verify project structure."""

import sys
from pathlib import Path

def test_structure():
    """Test that all required files exist."""
    print("🧪 Testing project structure...")
    
    required_files = [
        "app.py",
        "demo.py",
        "pyproject.toml",
        "README.md",
        "multisearch/__init__.py",
        "multisearch/agent/__init__.py",
        "multisearch/agent/router.py",
        "multisearch/agent/tools.py",
        "multisearch/ingest/__init__.py",
        "multisearch/ingest/asr.py",
        "multisearch/ingest/keyframes.py",
        "multisearch/ingest/embed_text.py",
        "multisearch/ingest/embed_image.py",
        "multisearch/ingest/embed_audio.py",
        "multisearch/ingest/pipeline.py",
        "multisearch/index/__init__.py",
        "multisearch/index/schema.py",
        "multisearch/eval/__init__.py",
        "multisearch/eval/queries.jsonl",
    ]
    
    required_dirs = [
        "data/clips",
        "stores",
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    missing_dirs = []
    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            missing_dirs.append(dir_path)
    
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    
    if missing_dirs:
        print(f"❌ Missing directories: {missing_dirs}")
        return False
    
    print("✅ All required files and directories exist!")
    return True

def test_imports():
    """Test basic imports without heavy ML libraries."""
    print("\n🧪 Testing basic imports...")
    
    try:
        # Test basic Python imports
        import json
        import logging
        from pathlib import Path
        from typing import List, Dict, Any
        print("✅ Basic Python imports work")
        
        # Test FastAPI import
        from fastapi import FastAPI
        print("✅ FastAPI imports work")
        
        # Test our schema
        from multisearch.index.schema import ClipMeta, SearchResult
        print("✅ Schema imports work")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

def main():
    """Run basic tests."""
    print("🎬 Multimodal Search Engine - Basic Tests")
    print("=" * 50)
    
    success = True
    success &= test_structure()
    success &= test_imports()
    
    if success:
        print("\n🎉 All basic tests passed!")
        print("\n📝 Next steps:")
        print("1. Install ffmpeg: brew install ffmpeg")
        print("2. Add video files to data/clips/")
        print("3. Run ingestion: poetry run python -c \"from multisearch.ingest.pipeline import ingest_all; ingest_all()\"")
        print("4. Start API: poetry run uvicorn app:app --reload")
    else:
        print("\n❌ Some tests failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
