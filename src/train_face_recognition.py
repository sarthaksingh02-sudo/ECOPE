import os
import cv2
import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import json
from datetime import datetime
from pathlib import Path
import shutil

class CustomFaceTrainer:
    def __init__(self):
        self.face_data_path = "data/face_training"
        self.model_save_path = "models/custom_face_recognition.pkl"
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        # Feature-based recognizer
        self.feature_model = None
        
    def scan_for_people(self):
        """Enhanced scan for different people in the training data"""
        print("🔍 Scanning for people in training data...")
        print(f"📁 Base path: {self.face_data_path}")
        
        people_found = {}
        current_label = 0
        
        # Method 1: Check original structure (processed_faces + metadata)
        processed_faces_path = f"{self.face_data_path}/processed_faces"
        if os.path.exists(processed_faces_path):
            metadata_path = f"{self.face_data_path}/training_metadata.json"
            if os.path.exists(metadata_path):
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
                    person_name = metadata.get("person_name", "Person_1")
            else:
                person_name = "Person_1"
                
            image_count = len(list(Path(processed_faces_path).glob("*.jpg")))
            if image_count > 0:
                people_found[current_label] = {
                    'name': person_name,
                    'path': processed_faces_path,
                    'count': image_count
                }
                current_label += 1
                print(f"   Found person from metadata: {person_name} ({image_count} images)")
        
        # Method 2: Check for person-specific subdirectories
        base_path = Path(self.face_data_path)
        print(f"📂 Checking directories in: {base_path}")
        
        if base_path.exists():
            for item in base_path.iterdir():
                print(f"   Found item: {item.name} (is_dir: {item.is_dir()})")
                
                if item.is_dir() and item.name not in ["processed_faces", "raw_images"]:
                    # Check if this directory contains face images
                    image_files = list(item.glob("*.jpg")) + list(item.glob("*.png"))
                    if len(image_files) > 0:
                        people_found[current_label] = {
                            'name': item.name,
                            'path': str(item),
                            'count': len(image_files)
                        }
                        print(f"   ✅ Found person directory: {item.name} ({len(image_files)} images)")
                        current_label += 1
                    else:
                        print(f"   ❌ Directory {item.name} contains no images")
        
        # Method 3: Check for multiple metadata files
        metadata_files = list(base_path.glob("*_metadata.json"))
        for metadata_file in metadata_files:
            print(f"   Found metadata file: {metadata_file}")
        
        # Method 4: Complete directory listing for debugging
        print(f"\n🔍 Complete directory structure:")
        try:
            for root, dirs, files in os.walk(self.face_data_path):
                level = root.replace(self.face_data_path, '').count(os.sep)
                indent = ' ' * 2 * level
                print(f"{indent}{os.path.basename(root)}/")
                
                # Count image files in this directory
                image_files = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                if image_files:
                    subindent = ' ' * 2 * (level + 1)
                    print(f"{subindent}📷 {len(image_files)} image files")
                    
                subindent = ' ' * 2 * (level + 1)
                for file in files[:5]:  # Show first 5 files
                    print(f"{subindent}{file}")
                if len(files) > 5:
                    print(f"{subindent}... and {len(files) - 5} more files")
        except Exception as e:
            print(f"   Error listing directories: {e}")
        
        print(f"\n📊 Summary: Found {len(people_found)} people total")
        return people_found
    
    def setup_multi_person_structure(self):
        """Help setup proper directory structure for multiple people"""
        print("🔧 Setting up multi-person directory structure...")
        
        base_path = Path(self.face_data_path)
        
        # Check current structure
        processed_faces = base_path / "processed_faces"
        if processed_faces.exists():
            image_count = len(list(processed_faces.glob("*.jpg")))
            if image_count > 0:
                print(f"Found {image_count} images in processed_faces/")
                
                # Ask for person name
                person_name = input(f"Enter name for these {image_count} images (or press Enter for 'Person_1'): ").strip()
                if not person_name:
                    person_name = "Person_1"
                
                # Create person-specific directory
                person_dir = base_path / person_name
                person_dir.mkdir(exist_ok=True)
                
                # Move images
                moved_count = 0
                for img_file in processed_faces.glob("*.jpg"):
                    new_path = person_dir / img_file.name
                    shutil.move(str(img_file), str(new_path))
                    moved_count += 1
                
                print(f"✅ Moved {moved_count} images to {person_name}/ directory")
        
        print("\n📋 To add more people:")
        print("1. Create a new directory: data/face_training/PersonName/")
        print("2. Put their face images (*.jpg) in that directory")
        print("3. Run the trainer again")
        
        return True
    
    def load_face_data(self):
        """Load face images for multiple people"""
        print("📊 Loading face training data...")
        
        people_found = self.scan_for_people()
        
        if not people_found:
            print(f"❌ Face data directory not found or empty")
            return None, None, None
        
        print(f"👥 Found {len(people_found)} people:")
        for label, info in people_found.items():
            print(f"   Label {label}: {info['name']} - {info['count']} images")
        
        faces = []
        labels = []
        names = {}
        
        # Load images for each person
        for label, info in people_found.items():
            names[label] = info['name']
            person_path = Path(info['path'])
            
            print(f"🔄 Loading images for {info['name']}...")
            loaded_count = 0
            
            for img_file in person_path.glob("*.jpg"):
                img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    # Resize to consistent size
                    img_resized = cv2.resize(img, (160, 160))
                    faces.append(img_resized)
                    labels.append(label)
                    loaded_count += 1
                else:
                    print(f"   ⚠️ Failed to load: {img_file}")
            
            print(f"   ✅ Loaded {loaded_count} images for {info['name']}")
        
        print(f"✅ Total: {len(faces)} face images for {len(people_found)} people")
        return np.array(faces), np.array(labels), names
    
    def train_opencv_recognizer(self, faces, labels):
        """Train OpenCV LBPH face recognizer"""
        print("🚀 Training OpenCV LBPH face recognizer...")
        
        if len(faces) < 10:
            print("⚠️ Not enough face images for training (minimum 10 required)")
            return False
        
        # Train the recognizer
        self.face_recognizer.train(faces, labels)
        
        # Save the model
        opencv_model_path = "models/opencv_face_model.yml"
        os.makedirs("models", exist_ok=True)
        self.face_recognizer.save(opencv_model_path)
        
        print(f"✅ OpenCV model saved to: {opencv_model_path}")
        return True
    
    def extract_features(self, face_img):
        """Extract simple features from face image"""
        try:
            # Resize to standard size
            face_resized = cv2.resize(face_img, (64, 64))
            
            # Compute gradients
            grad_x = cv2.Sobel(face_resized, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_resized, cv2.CV_64F, 0, 1, ksize=3)
            
            # Compute gradient magnitude
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            # Create feature vector
            features = []
            features.extend(magnitude.flatten()[:100])  # First 100 magnitude values
            features.extend(face_resized.flatten()[:100])  # First 100 pixel values
            
            return np.array(features)
        except Exception as e:
            print(f"Error extracting features: {e}")
            return np.zeros(200)  # Return zero vector on error
    
    def train_feature_model(self, faces, labels):
        """Train feature-based SVM model for multiple classes"""
        print("🚀 Training feature-based SVM model...")
        
        unique_labels = np.unique(labels)
        print(f"📊 Training with {len(unique_labels)} classes: {unique_labels}")
        
        if len(unique_labels) < 2:
            print("⚠️ Need at least 2 different people for SVM training")
            print("   Add more people to your training data for SVM model")
            return False
        
        if len(faces) < 20:
            print("⚠️ Not enough face images for SVM training (minimum 20 required)")
            return False
        
        # Extract features from all faces
        print("🔄 Extracting features...")
        features = []
        for i, face in enumerate(faces):
            if i % 50 == 0:
                print(f"   Processing {i}/{len(faces)} images...")
            feature_vector = self.extract_features(face)
            features.append(feature_vector)
        
        features = np.array(features)
        print(f"✅ Extracted features from {len(features)} images")
        
        # Split data for training and validation
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        print(f"📊 Training set: {len(X_train)} samples")
        print(f"📊 Test set: {len(X_test)} samples")
        
        # Train SVM model
        print("🔄 Training SVM classifier...")
        self.feature_model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
        self.feature_model.fit(X_train, y_train)
        
        # Test accuracy
        y_pred = self.feature_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✅ SVM Model accuracy: {accuracy:.2f}")
        
        # Save the model
        os.makedirs("models", exist_ok=True)
        with open(self.model_save_path, 'wb') as f:
            pickle.dump(self.feature_model, f)
        
        print(f"✅ Feature model saved to: {self.model_save_path}")
        return True
    
    def train_all_models(self):
        """Train both OpenCV and feature-based models"""
        faces, labels, names = self.load_face_data()
        
        if faces is None:
            print("❌ No training data available")
            print("\n💡 Quick setup guide:")
            print("1. Create directories: data/face_training/PersonName/")
            print("2. Put face images in each person's directory")
            print("3. Run training again")
            return False
        
        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            print("⚠️ Only one person found. For best results, add more people to training data.")
        
        # Save names mapping
        names_path = "models/face_names.json"
        os.makedirs("models", exist_ok=True)
        with open(names_path, "w") as f:
            json.dump({str(k): v for k, v in names.items()}, f, indent=2)
        
        print(f"✅ Names mapping saved: {names}")
        
        # Train both models
        opencv_success = self.train_opencv_recognizer(faces, labels)
        svm_success = self.train_feature_model(faces, labels)
        
        if opencv_success or svm_success:
            print("✅ Face recognition training complete!")
            if opencv_success:
                print("  ✅ OpenCV LBPH model trained successfully")
            if svm_success:
                print("  ✅ SVM feature model trained successfully")
            else:
                print("  ⚠️ SVM training skipped (need multiple people)")
            return True
        else:
            print("❌ Face recognition training failed!")
            return False
    
    def test_recognition(self):
        """Test the trained models with webcam"""
        print("🧪 Testing face recognition...")
        
        # Load trained models
        recognizer = None
        if os.path.exists("models/opencv_face_model.yml"):
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read("models/opencv_face_model.yml")
            print("✅ OpenCV model loaded")
        
        feature_model = None
        if os.path.exists(self.model_save_path):
            with open(self.model_save_path, 'rb') as f:
                feature_model = pickle.load(f)
            print("✅ SVM model loaded")
        
        if not recognizer and not feature_model:
            print("❌ No trained models found!")
            return
        
        # Load names
        names = {0: "Unknown"}
        if os.path.exists("models/face_names.json"):
            with open("models/face_names.json", "r") as f:
                names_data = json.load(f)
                names = {int(k): v for k, v in names_data.items()}
        
        print(f"📋 Loaded names: {names}")
        
        # Initialize face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        cap = cv2.VideoCapture(0)
        
        print("\n🎥 Face Recognition Test")
        print("=" * 40)
        print("- Green box: High confidence recognition")
        print("- Yellow box: Medium confidence recognition") 
        print("- Red box: Unknown person")
        print("- Press 'q' to quit")
        print("=" * 40)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (160, 160))
                
                # OpenCV recognition
                opencv_result = "Unknown"
                opencv_conf = 100
                if recognizer:
                    label, confidence = recognizer.predict(face_roi)
                    if confidence < 100:  # Threshold for OpenCV
                        opencv_result = names.get(label, f"Person_{label}")
                        opencv_conf = confidence
                
                # SVM recognition
                svm_result = "Unknown"
                svm_conf = 0
                if feature_model:
                    features = self.extract_features(face_roi).reshape(1, -1)
                    predicted_label = feature_model.predict(features)[0]
                    probabilities = feature_model.predict_proba(features)[0]
                    svm_conf = max(probabilities)
                    if svm_conf > 0.6:  # Threshold for SVM
                        svm_result = names.get(predicted_label, f"Person_{predicted_label}")
                
                # Determine final result
                if opencv_conf < 70 and svm_conf > 0.7:
                    final_result = f"{opencv_result}"
                    color = (0, 255, 0)  # Green - high confidence
                elif opencv_conf < 85 or svm_conf > 0.5:
                    final_result = f"{opencv_result if opencv_conf < 85 else svm_result}"
                    color = (0, 255, 255)  # Yellow - medium confidence
                else:
                    final_result = "Unknown"
                    color = (0, 0, 255)  # Red - unknown
                
                # Draw results
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, final_result, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"CV:{opencv_conf:.1f} SVM:{svm_conf:.2f}", (x, y+h+20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            cv2.imshow("Multi-Person Face Recognition Test", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def create_person_directory(self):
        """Interactive tool to create person directories"""
        print("👤 Create New Person Directory")
        print("=" * 40)
        
        base_path = Path(self.face_data_path)
        base_path.mkdir(exist_ok=True)
        
        person_name = input("Enter person's name: ").strip()
        if not person_name:
            print("❌ Name cannot be empty!")
            return
        
        person_dir = base_path / person_name
        person_dir.mkdir(exist_ok=True)
        
        print(f"✅ Created directory: {person_dir}")
        print(f"📋 Instructions:")
        print(f"1. Copy {person_name}'s face images to: {person_dir}")
        print(f"2. Use .jpg format")
        print(f"3. Minimum 50 images recommended")
        print(f"4. Run training after adding images")
        
        return True

def main():
    trainer = CustomFaceTrainer()
    
    print("🎯 Custom Face Recognition Trainer - Enhanced Multi-Person Support")
    print("=" * 70)
    print("1. Train models (OpenCV + SVM)")
    print("2. Test recognition")
    print("3. Setup multi-person structure")
    print("4. Debug - Show current data structure")
    print("5. Create new person directory")
    
    choice = input("\nEnter choice (1, 2, 3, 4, or 5): ").strip()
    
    if choice == "1":
        success = trainer.train_all_models()
        if success:
            print("\n🎉 Training completed successfully!")
        else:
            print("\n❌ Training failed!")
    elif choice == "2":
        trainer.test_recognition()
    elif choice == "3":
        trainer.setup_multi_person_structure()
    elif choice == "4":
        trainer.scan_for_people()
    elif choice == "5":
        trainer.create_person_directory()
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()
