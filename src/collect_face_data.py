import cv2
import os
import numpy as np
from datetime import datetime
import json
from pathlib import Path

class MultiPersonFaceCollector:
    def __init__(self):
        self.base_save_path = "data/face_training"
        os.makedirs(self.base_save_path, exist_ok=True)
        
        # Initialize face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        self.person_name = None
        self.person_save_path = None
        self.images_collected = 0
        self.target_images = 100
        
    def setup_person_collection(self):
        """Setup collection for a specific person"""
        print("🎯 Multi-Person Face Data Collector")
        print("=" * 50)
        
        # Show existing people
        existing_people = self.get_existing_people()
        if existing_people:
            print("👥 Existing people in database:")
            for i, person in enumerate(existing_people, 1):
                image_count = len(list(Path(person['path']).glob("*.jpg")))
                print(f"   {i}. {person['name']} ({image_count} images)")
        
        print("\n📋 Options:")
        print("1. Add new person")
        print("2. Add more images to existing person")
        
        choice = input("Enter choice (1 or 2): ").strip()
        
        if choice == "1":
            self.person_name = input("Enter new person's name: ").strip()
            if not self.person_name:
                print("❌ Name cannot be empty!")
                return False
        elif choice == "2":
            if not existing_people:
                print("❌ No existing people found!")
                return False
            
            print("Select person:")
            for i, person in enumerate(existing_people, 1):
                print(f"{i}. {person['name']}")
            
            try:
                person_idx = int(input("Enter number: ")) - 1
                if 0 <= person_idx < len(existing_people):
                    self.person_name = existing_people[person_idx]['name']
                    # Count existing images
                    existing_count = len(list(Path(existing_people[person_idx]['path']).glob("*.jpg")))
                    print(f"Selected: {self.person_name} (currently {existing_count} images)")
                else:
                    print("❌ Invalid selection!")
                    return False
            except ValueError:
                print("❌ Please enter a valid number!")
                return False
        else:
            print("❌ Invalid choice!")
            return False
        
        # Create person-specific directory
        self.person_save_path = os.path.join(self.base_save_path, self.person_name)
        os.makedirs(self.person_save_path, exist_ok=True)
        os.makedirs(f"{self.person_save_path}/raw_images", exist_ok=True)
        
        # Count existing images
        existing_images = len(list(Path(self.person_save_path).glob("*.jpg")))
        self.images_collected = existing_images
        
        print(f"✅ Setup complete for: {self.person_name}")
        print(f"📁 Save path: {self.person_save_path}")
        print(f"📊 Existing images: {existing_images}")
        
        return True
    
    def get_existing_people(self):
        """Get list of existing people in the database"""
        existing_people = []
        base_path = Path(self.base_save_path)
        
        # Check for person directories
        if base_path.exists():
            for item in base_path.iterdir():
                if item.is_dir() and item.name not in ["processed_faces", "raw_images"]:
                    existing_people.append({
                        'name': item.name,
                        'path': str(item)
                    })
        
        # Check for legacy processed_faces directory
        processed_faces = base_path / "processed_faces"
        if processed_faces.exists():
            # Try to get name from metadata
            metadata_path = base_path / "training_metadata.json"
            if metadata_path.exists():
                try:
                    with open(metadata_path, "r") as f:
                        metadata = json.load(f)
                        person_name = metadata.get("person_name", "Legacy_Person")
                        existing_people.append({
                            'name': person_name,
                            'path': str(processed_faces)
                        })
                except:
                    pass
        
        return existing_people
    
    def collect_face_data(self):
        """Collect face images for the selected person"""
        if not self.setup_person_collection():
            return False
        
        cap = cv2.VideoCapture(0)
        
        print(f"\n🎯 Collecting face data for: {self.person_name}")
        print("=" * 50)
        print(f"Target: {self.target_images} total images")
        print(f"Current: {self.images_collected} images")
        print(f"Need: {max(0, self.target_images - self.images_collected)} more images")
        print("\nInstructions:")
        print("- Look directly at camera")
        print("- Move your head slightly (left, right, up, down)")
        print("- Change expressions slightly")
        print("- Ensure good lighting")
        print("SPACE - Capture face, Q - Quit")
        print("=" * 50)
        
        images_this_session = 0
        
        while self.images_collected < self.target_images:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            # Draw rectangles around faces
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"{self.person_name}", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Show progress
            progress = (self.images_collected / self.target_images) * 100
            cv2.putText(frame, f"{self.person_name}: {self.images_collected}/{self.target_images} ({progress:.1f}%)", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, f"This session: {images_this_session}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, "SPACE=Capture Face, Q=Quit", (10, 450), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            cv2.imshow(f"Face Collection - {self.person_name}", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # Space to capture
                if len(faces) > 0:
                    self.capture_face(frame, faces[0])
                    images_this_session += 1
                else:
                    print("❌ No face detected! Please position your face in the frame.")
            elif key == ord('q'):  # Quit
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n✅ Collection session complete!")
        print(f"   Person: {self.person_name}")
        print(f"   Total images: {self.images_collected}")
        print(f"   Images this session: {images_this_session}")
        
        if self.images_collected >= self.target_images:
            print("🎉 Target reached! Ready for training.")
        else:
            remaining = self.target_images - self.images_collected
            print(f"📝 Need {remaining} more images for optimal training.")
        
        # Create/update person metadata
        self.create_person_metadata()
        
        # Create global registry
        self.update_global_registry()
        
        return True
    
    def capture_face(self, frame, face_coords):
        """Extract and save face from frame"""
        x, y, w, h = face_coords
        
        # Add padding around face
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)
        
        # Extract face region
        face_img = frame[y1:y2, x1:x2]
        
        if face_img.size > 0:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"{self.person_name}_{timestamp}_{self.images_collected:04d}"
            
            # Save raw image
            raw_path = f"{self.person_save_path}/raw_images/{filename}.jpg"
            cv2.imwrite(raw_path, frame)
            
            # Save processed face (resized to standard size)
            face_resized = cv2.resize(face_img, (160, 160))
            face_path = f"{self.person_save_path}/{filename}_face.jpg"
            cv2.imwrite(face_path, face_resized)
            
            self.images_collected += 1
            print(f"📸 Captured face {self.images_collected}: {filename}")
    
    def create_person_metadata(self):
        """Create metadata file for this person"""
        metadata = {
            "person_name": self.person_name,
            "images_collected": self.images_collected,
            "image_size": "160x160",
            "collection_date": datetime.now().isoformat(),
            "training_ready": self.images_collected >= 50,
            "directory": self.person_save_path
        }
        
        metadata_path = f"{self.person_save_path}/person_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Person metadata saved: {metadata_path}")
    
    def update_global_registry(self):
        """Update global registry of all people"""
        registry_path = f"{self.base_save_path}/people_registry.json"
        
        # Load existing registry
        registry = {}
        if os.path.exists(registry_path):
            try:
                with open(registry_path, "r") as f:
                    registry = json.load(f)
            except:
                registry = {}
        
        # Update with current person
        registry[self.person_name] = {
            "images_count": self.images_collected,
            "directory": self.person_save_path,
            "last_updated": datetime.now().isoformat(),
            "training_ready": self.images_collected >= 50
        }
        
        # Save updated registry
        with open(registry_path, "w") as f:
            json.dump(registry, f, indent=2)
        
        print(f"✅ Global registry updated: {registry_path}")
        
        # Show summary
        print(f"📊 People in database:")
        for name, info in registry.items():
            status = "✅ Ready" if info["training_ready"] else "⚠️ Need more data"
            print(f"   {name}: {info['images_count']} images ({status})")

def main():
    collector = MultiPersonFaceCollector()
    
    print("🎯 Multi-Person Face Data Collector")
    print("=" * 50)
    print("This tool allows you to collect face data for multiple people")
    print("without overwriting existing data.")
    print("=" * 50)
    
    try:
        success = collector.collect_face_data()
        if success:
            print("\n🚀 Face data collection complete!")
            print("You can now:")
            print("1. Run this script again to add more people")
            print("2. Add more images for existing people")
            print("3. Train face recognition models")
        else:
            print("\n❌ Collection failed or cancelled.")
    except KeyboardInterrupt:
        print("\n⏹️ Collection interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during collection: {e}")

if __name__ == "__main__":
    main()
