from ultralytics import YOLO
import os
import yaml
import shutil
import json
import cv2
import random
from pathlib import Path

class CustomYOLOTrainer:
    def __init__(self):
        self.custom_data_path = "data/custom_training"
        self.yolo_data_path = "data/yolo_training"
        self.model_path = "models"
        os.makedirs(self.model_path, exist_ok=True)
        
        # Create YOLO directory structure
        for split in ['train', 'val']:
            for folder in ['images', 'labels']:
                os.makedirs(f"{self.yolo_data_path}/{split}/{folder}", exist_ok=True)
        
        # Define class mapping from your collected data
        self.class_mapping = {
            'bottle': 0,
            'cup': 1, 
            'food_waste': 2,
            'paper_trash': 3,
            'plastic_bag': 4,
            'phone': 5,
            'book': 6
        }
        
    def analyze_collected_data(self):
        """Analyze what data you have collected"""
        print("🔍 Analyzing your collected training data...")
        
        images_path = os.path.join(self.custom_data_path, "images")
        labels_path = os.path.join(self.custom_data_path, "labels")
        
        if not os.path.exists(images_path):
            print(f"❌ Images directory not found: {images_path}")
            return False
        
        if not os.path.exists(labels_path):
            print(f"❌ Labels directory not found: {labels_path}")
            return False
        
        # Count images and labels
        image_files = list(Path(images_path).glob("*.jpg"))
        label_files = list(Path(labels_path).glob("*.json"))
        
        print(f"📊 Found {len(image_files)} images")
        print(f"📊 Found {len(label_files)} label files")
        
        # Analyze classes
        class_counts = {}
        for label_file in label_files:
            try:
                with open(label_file, 'r') as f:
                    label_data = json.load(f)
                    class_name = label_data.get('class', 'unknown')
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
            except:
                continue
        
        print("📈 Class distribution:")
        for class_name, count in class_counts.items():
            print(f"   {class_name}: {count} images")
        
        total_images = sum(class_counts.values())
        if total_images >= 20:
            print("✅ Sufficient data for training!")
            return True
        else:
            print("⚠️ Limited data. Training might not be very effective.")
            return True  # Still allow training
    
    def convert_to_yolo_format(self):
        """Convert your collected data to YOLO format"""
        print("🔄 Converting data to YOLO format...")
        
        images_path = os.path.join(self.custom_data_path, "images")
        labels_path = os.path.join(self.custom_data_path, "labels")
        
        # Get all image files
        image_files = list(Path(images_path).glob("*.jpg"))
        random.shuffle(image_files)
        
        # Split 80% train, 20% validation
        split_idx = int(len(image_files) * 0.8)
        train_images = image_files[:split_idx]
        val_images = image_files[split_idx:]
        
        print(f"📊 Train images: {len(train_images)}")
        print(f"📊 Validation images: {len(val_images)}")
        
        # Process train images
        self.process_image_set(train_images, "train", images_path, labels_path)
        
        # Process validation images
        self.process_image_set(val_images, "val", images_path, labels_path)
        
        return True
    
    def process_image_set(self, image_files, split, images_path, labels_path):
        """Process a set of images for train/val split"""
        for img_file in image_files:
            # Copy image file
            dst_img_path = f"{self.yolo_data_path}/{split}/images/{img_file.name}"
            shutil.copy(str(img_file), dst_img_path)
            
            # Find corresponding label file
            label_file = Path(labels_path) / f"{img_file.stem}.json"
            
            if label_file.exists():
                # Convert label to YOLO format
                yolo_label_path = f"{self.yolo_data_path}/{split}/labels/{img_file.stem}.txt"
                self.convert_label_to_yolo(label_file, yolo_label_path, img_file)
            else:
                # Create empty label file
                yolo_label_path = f"{self.yolo_data_path}/{split}/labels/{img_file.stem}.txt"
                with open(yolo_label_path, 'w') as f:
                    pass  # Empty file for images with no objects
    
    def convert_label_to_yolo(self, label_file, yolo_label_path, img_file):
        """Convert JSON label to YOLO format"""
        try:
            with open(label_file, 'r') as f:
                label_data = json.load(f)
            
            class_name = label_data.get('class', 'unknown')
            class_id = self.class_mapping.get(class_name, 0)
            
            # For now, treat entire image as one object (you can refine this later)
            # YOLO format: class_id center_x center_y width height (normalized 0-1)
            with open(yolo_label_path, 'w') as f:
                f.write(f"{class_id} 0.5 0.5 0.8 0.8\n")  # Object covers 80% of image center
            
        except Exception as e:
            print(f"⚠️ Error processing label {label_file}: {e}")
            # Create empty label file
            with open(yolo_label_path, 'w') as f:
                pass
    
    def create_dataset_yaml(self):
        """Create YOLO dataset configuration"""
        dataset_config = {
            'path': os.path.abspath(self.yolo_data_path),
            'train': 'train/images',
            'val': 'val/images',
            'names': {v: k for k, v in self.class_mapping.items()},
            'nc': len(self.class_mapping)
        }
        
        yaml_path = f"{self.yolo_data_path}/dataset.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
        
        print(f"✅ Dataset YAML created: {yaml_path}")
        return yaml_path
    
    def train_custom_model(self, epochs=50):
        """Train custom YOLOv8 model with your data"""
        print("🚀 Starting custom YOLO training...")
        
        # Step 1: Analyze data
        if not self.analyze_collected_data():
            print("❌ Data analysis failed!")
            return False
        
        # Step 2: Convert to YOLO format
        if not self.convert_to_yolo_format():
            print("❌ Data conversion failed!")
            return False
        
        # Step 3: Create dataset YAML
        dataset_yaml = self.create_dataset_yaml()
        
        # Step 4: Train model
        print(f"📊 Dataset: {dataset_yaml}")
        print(f"🔄 Training for {epochs} epochs...")
        
        # Load pre-trained YOLOv8 model
        model = YOLO('yolov8n.pt')  # nano model for speed
        
        try:
            # Train the model
            results = model.train(
                data=dataset_yaml,
                epochs=epochs,
                imgsz=640,
                batch=8,  # Smaller batch size for limited data
                name='ecope_litter_detection',
                project='runs/detect',
                save=True,
                patience=15,  # More patience for small datasets
                plots=True,
                verbose=True,
                workers=4,  # Reduce workers
                device='cpu'  # Force CPU training
            )
            
            # Save the best model
            best_model_path = f"models/ecope_custom_yolo.pt"
            
            # Find the best model file
            run_dir = results.save_dir
            best_weights = run_dir / 'weights' / 'best.pt'
            
            if best_weights.exists():
                shutil.copy(str(best_weights), best_model_path)
                print(f"✅ Custom model saved to: {best_model_path}")
                return best_model_path
            else:
                print("❌ Best model weights not found!")
                return False
                
        except Exception as e:
            print(f"❌ Training failed: {e}")
            return False
    
    def test_custom_model(self):
        """Test the trained custom model"""
        model_path = "models/ecope_custom_yolo.pt"
        
        if not os.path.exists(model_path):
            print(f"❌ Custom model not found: {model_path}")
            return
        
        print("🧪 Testing custom YOLO model...")
        
        # Load custom model
        model = YOLO(model_path)
        
        # Test with webcam
        cap = cv2.VideoCapture(0)
        
        print("Custom YOLO Test - Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = model(frame, conf=0.3)
            
            # Draw results
            annotated_frame = results[0].plot()
            
            # Add custom info
            cv2.putText(annotated_frame, "Custom ECOPE Model", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow("Custom YOLO Test", annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    trainer = CustomYOLOTrainer()
    
    print("🎯 Custom YOLO Trainer for ECOPE")
    print("=" * 40)
    print("Your data location:", trainer.custom_data_path)
    print("=" * 40)
    print("1. Analyze collected data")
    print("2. Train custom model")
    print("3. Test trained model")
    
    choice = input("\nEnter choice (1, 2, or 3): ").strip()
    
    if choice == "1":
        trainer.analyze_collected_data()
    elif choice == "2":
        epochs = input("Enter number of epochs (default 30): ").strip()
        epochs = int(epochs) if epochs.isdigit() else 30
        trainer.train_custom_model(epochs)
    elif choice == "3":
        trainer.test_custom_model()
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()
