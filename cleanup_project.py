import os
import shutil
from pathlib import Path

def cleanup_project():
    """Clean up unwanted files from ECOPE project without affecting functionality"""
    
    print("🧹 ECOPE Project Cleanup - Analyzing current structure...")
    
    # Files to KEEP (essential for functionality)
    essential_files = {
        # Core application files
        "src/app_with_face_recognition.py",
        "src/models.py", 
        "src/train_face_recognition.py",
        "src/train_custom_yolo.py",
        "src/collect_face_data.py",
        "src/enhanced_litter_engine.py",
        
        # Essential model files
        "models/yolov8n.pt",  # Keep default YOLO
        
        # Project files
        "README.md",
        "requirements.txt",
        ".gitignore"
    }
    
    # Directories to CLEAN (remove contents but keep structure)
    directories_to_clean = [
        "data/custom_training/images",      # Large training images
        "data/custom_training/labels",      # Training labels (can be regenerated)
        "data/face_training",               # Face training data (large)
        "data/yolo_training",               # YOLO training data
        "static/evidence",                  # Evidence screenshots
        "static/thumbnails",                # Thumbnail cache
        "runs",                            # YOLO training runs
        "test_results",                    # Test output files
        "__pycache__",                     # Python cache
        "src/__pycache__",                 # Source cache
        "instance",                        # Database files (will be recreated)
    ]
    
    # Files to REMOVE (temporary/unnecessary)
    files_to_remove = [
        # Temporary files we created during development
        "compatibility_fix.py",
        "fix_database_now.py", 
        "migrate_database.py",
        "simple_db_fix.py",
        
        # Database files (will be recreated)
        "database.db",
        "ecope.db",
        "events.db",
        "detector.py",
        
        # Backup/duplicate files
        "src/fix_app_compatibility.py",
        
        # Test files
        "src/test_custom_yolo.py",
        
        # Cache files
        "*.pyc",
        ".pytest_cache",
    ]
    
    # Large model files to REMOVE (too big for GitHub, will be regenerated)
    large_model_patterns = [
        "models/*.pt",           # All .pt files except yolov8n.pt
        "models/*.pth",          # PyTorch model files  
        "models/*.pkl",          # Pickle files (face recognition models)
        "models/*.yml",          # OpenCV model files
        "models/*.json",         # Model metadata (will be regenerated)
    ]
    
    # Optional source files to REMOVE (duplicates/unused)
    unused_source_files = [
        "src/app_webcam_pose.py",
        "src/app_webcam_pose_enhanced.py", 
        "src/app_webcam_pose_with_logging.py",
        "src/app_webcam.py",
        "src/app.py",
        "src/collect_training_data.py",     # Keep if you want to retrain YOLO
        "src/data_preparation.py",
        "src/face_recognition.py",
        "src/motion_detection.py",
    ]
    
    print("📊 Analysis Results:")
    print("=" * 50)
    
    # 1. Clean directories (remove contents, keep structure)
    cleaned_size = 0
    for dir_path in directories_to_clean:
        path = Path(dir_path)
        if path.exists() and path.is_dir():
            dir_size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
            if dir_size > 0:
                for item in path.rglob('*'):
                    if item.is_file():
                        item.unlink()
                        cleaned_size += item.stat().st_size if item.exists() else 0
                print(f"   🗂️  Cleaned directory: {dir_path} ({dir_size/1024/1024:.1f} MB)")
    
    # 2. Remove unnecessary files
    for file_path in files_to_remove:
        path = Path(file_path)
        if path.exists():
            file_size = path.stat().st_size
            path.unlink()
            cleaned_size += file_size
            print(f"   🗑️  Removed file: {file_path} ({file_size/1024:.1f} KB)")
    
    # 3. Remove large model files (with confirmation)
    model_size = 0
    model_files = []
    for pattern in large_model_patterns:
        parent_dir = Path(pattern).parent
        file_pattern = Path(pattern).name
        if parent_dir.exists():
            for item in parent_dir.glob(file_pattern):
                if item.name != "yolov8n.pt":  # Keep default YOLO
                    model_files.append(item)
                    model_size += item.stat().st_size
    
    if model_files:
        print(f"\n📋 Found {len(model_files)} large model files ({model_size/1024/1024:.1f} MB)")
        print("These are your trained custom models:")
        for model in model_files:
            print(f"   - {model} ({model.stat().st_size/1024/1024:.1f} MB)")
        
        keep_models = input("\n❓ Keep your trained models? (Y/n): ").strip().lower()
        if keep_models != 'y' and keep_models != '':
            for model in model_files:
                model.unlink()
                print(f"   🗑️  Removed: {model}")
            cleaned_size += model_size
        else:
            print("   ✅ Keeping trained models")
    
    # 4. Remove unused source files (with confirmation)
    unused_size = 0
    existing_unused = [Path(f) for f in unused_source_files if Path(f).exists()]
    
    if existing_unused:
        print(f"\n📋 Found {len(existing_unused)} potentially unused source files:")
        for file in existing_unused:
            print(f"   - {file}")
        
        remove_unused = input("\n❓ Remove unused source files? (y/N): ").strip().lower()
        if remove_unused == 'y':
            for file in existing_unused:
                unused_size += file.stat().st_size
                file.unlink()
                print(f"   🗑️  Removed: {file}")
            cleaned_size += unused_size
        else:
            print("   ✅ Keeping all source files")
    
    # 5. Clean Python cache
    cache_cleaned = 0
    for cache_dir in Path('.').rglob('__pycache__'):
        if cache_dir.is_dir():
            dir_size = sum(f.stat().st_size for f in cache_dir.rglob('*') if f.is_file())
            shutil.rmtree(cache_dir)
            cache_cleaned += dir_size
            print(f"   🧹 Cleaned cache: {cache_dir}")
    
    print("\n" + "="*50)
    print(f"✅ Cleanup Complete!")
    print(f"📊 Space freed: {(cleaned_size + cache_cleaned)/1024/1024:.1f} MB")
    print("\n🎯 Your ECOPE project is now optimized for GitHub!")
    print("\n📁 Essential files preserved:")
    print("   ✅ All core application code")
    print("   ✅ Database models and schemas") 
    print("   ✅ Training scripts")
    print("   ✅ Default YOLO model")
    
    if model_files and keep_models != 'n':
        print("   ✅ Your custom trained models")
    
    print("\n🗑️  Removed:")
    print("   ❌ Large training datasets")
    print("   ❌ Evidence/thumbnail cache")
    print("   ❌ Python cache files")
    print("   ❌ Database files (will recreate)")
    print("   ❌ Temporary development files")
    
    print("\n🚀 Ready for GitHub push!")

def show_project_analysis():
    """Show current project size analysis"""
    print("📊 ECOPE Project Analysis")
    print("=" * 40)
    
    # Calculate sizes
    categories = {
        "Source Code": ["src/**/*.py", "*.py"],
        "Models": ["models/**/*"],
        "Training Data": ["data/**/*"],
        "Evidence": ["static/**/*", "instance/**/*"],
        "Other": ["runs/**/*", "test_results/**/*", "__pycache__/**/*"]
    }
    
    total_size = 0
    for category, patterns in categories.items():
        category_size = 0
        file_count = 0
        
        for pattern in patterns:
            for file_path in Path('.').glob(pattern):
                if file_path.is_file():
                    category_size += file_path.stat().st_size
                    file_count += 1
        
        total_size += category_size
        print(f"{category:15} {category_size/1024/1024:8.1f} MB  ({file_count:4d} files)")
    
    print("=" * 40)
    print(f"{'TOTAL':15} {total_size/1024/1024:8.1f} MB")
    print()

if __name__ == "__main__":
    print("🎯 ECOPE Project Cleanup Tool")
    print("=" * 40)
    
    choice = input("1. Show project analysis\n2. Clean project\n3. Both\n\nChoice (1/2/3): ").strip()
    
    if choice in ['1', '3']:
        show_project_analysis()
    
    if choice in ['2', '3']:
        print("\n" + "="*40)
        cleanup_project()
    
    print("\n🎉 Done!")
