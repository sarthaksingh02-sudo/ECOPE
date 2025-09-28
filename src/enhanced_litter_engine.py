import json
import cv2
import numpy as np
from datetime import datetime
from motion_detection import MotionLitterDetector

class EnhancedLitterDetector:
    def __init__(self):
        # Load litter classification system (created by data_preparation.py)
        try:
            with open("data/litter_classes.json", "r") as f:
                self.litter_classes = json.load(f)
            print("✅ Loaded enhanced litter classification system")
        except FileNotFoundError:
            print("⚠️ litter_classes.json not found, using default classification")
            # Fallback classification
            self.litter_classes = {
                "severe_litter": {
                    "objects": ["bottle", "wine glass", "cup", "bowl", "banana", "apple", "orange", "pizza"],
                    "penalty_multiplier": 1.5
                },
                "moderate_litter": {
                    "objects": ["cell phone", "book", "laptop", "keyboard", "mouse", "remote", "scissors"],
                    "penalty_multiplier": 1.2
                },
                "food_waste": {
                    "objects": ["sandwich", "hot dog", "donut", "cake", "broccoli", "carrot"],
                    "penalty_multiplier": 1.3
                },
                "personal_items": {
                    "objects": ["toothbrush", "teddy bear", "handbag", "tie", "suitcase"],
                    "penalty_multiplier": 1.0
                }
            }
        
        # Initialize motion detector
        self.motion_detector = MotionLitterDetector()
        
        # Context tracking
        self.object_history = {}
        self.confidence_boost_factors = {
            "with_motion": 1.5,
            "repeated_detection": 1.3,
            "multiple_objects": 1.4,
            "throwing_detected": 2.0
        }
        
    def classify_litter_severity(self, objects_detected, has_throwing_motion=False):
        """Enhanced litter classification with context"""
        if not objects_detected:
            return None, None, 0
        
        detected_categories = {
            "severe_litter": [],
            "moderate_litter": [],
            "food_waste": [],
            "personal_items": []
        }
        
        # Classify each detected object
        for obj in objects_detected:
            for category, info in self.litter_classes.items():
                if obj.lower() in [item.lower() for item in info["objects"]]:
                    detected_categories[category].append(obj)
                    break
        
        # Determine overall severity and penalty
        total_penalty_multiplier = 1.0
        severity = "minor"
        event_type = "littering"
        
        # Count items in each category
        severe_count = len(detected_categories["severe_litter"])
        moderate_count = len(detected_categories["moderate_litter"])
        food_count = len(detected_categories["food_waste"])
        total_items = sum(len(items) for items in detected_categories.values())
        
        # Determine base severity
        if severe_count >= 3 or total_items >= 5:
            severity = "severe"
            total_penalty_multiplier = 1.8
        elif severe_count >= 2 or moderate_count >= 2 or total_items >= 3:
            severity = "moderate"
            total_penalty_multiplier = 1.4
        elif severe_count >= 1 or food_count >= 2:
            severity = "moderate"
            total_penalty_multiplier = 1.2
        else:
            severity = "minor"
            total_penalty_multiplier = 1.0
        
        # Apply context-based boosts
        if has_throwing_motion:
            total_penalty_multiplier *= self.confidence_boost_factors["throwing_detected"]
            print(f"🎯 Throwing motion detected! Penalty boosted by {self.confidence_boost_factors['throwing_detected']}x")
        
        if total_items > 1:
            total_penalty_multiplier *= self.confidence_boost_factors["multiple_objects"]
        
        return event_type, severity, total_penalty_multiplier
    
    def analyze_frame(self, frame, yolo_results):
        """Comprehensive frame analysis with motion detection"""
        # Extract YOLO detections
        objects_detected = []
        high_conf_objects = []
        
        for r in yolo_results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                name = r.names[cls_id]
                conf = float(box.conf[0])
                
                objects_detected.append(name)
                if conf > 0.7:  # High confidence objects
                    high_conf_objects.append(name)
        
        # Detect throwing motion
        throwing_detected, motions = self.motion_detector.detect_throwing_motion(
            frame, objects_detected
        )
        
        # Enhanced classification with context
        event_type, severity, penalty_multiplier = self.classify_litter_severity(
            objects_detected, throwing_detected
        )
        
        # Draw motion overlay
        if motions:
            frame = self.motion_detector.draw_motion_overlay(frame, motions)
        
        analysis_result = {
            'objects_detected': objects_detected,
            'high_confidence_objects': high_conf_objects,
            'throwing_detected': throwing_detected,
            'motions': motions,
            'event_type': event_type,
            'severity': severity,
            'penalty_multiplier': penalty_multiplier,
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        return frame, analysis_result
    
    def get_detection_summary(self, analysis_result):
        """Generate human-readable detection summary"""
        if not analysis_result['event_type']:
            return "No littering behavior detected"
        
        summary = f"{analysis_result['event_type'].title()} detected: {analysis_result['severity']} severity"
        
        if analysis_result['throwing_detected']:
            summary += " with throwing motion"
        
        if analysis_result['penalty_multiplier'] > 1.0:
            summary += f" (penalty multiplier: {analysis_result['penalty_multiplier']:.1f}x)"
        
        objects = analysis_result['objects_detected']
        if objects:
            summary += f"\nObjects: {', '.join(objects[:5])}"
            if len(objects) > 5:
                summary += f" and {len(objects) - 5} more"
        
        return summary
