from flask import Flask, Response, render_template_string, request, jsonify, url_for
import cv2
from ultralytics import YOLO
import mediapipe as mp
import os
import json
import pickle
from datetime import datetime, timedelta
import numpy as np

# Import our models
import sys
sys.path.append('src')
from models import app, db, Person, Event, Token

# Load Custom Models Function
def load_custom_models():
    """Load custom trained models with fallbacks"""
    models = {}
    
    # Load Custom YOLO
    custom_yolo_path = "models/ecope_custom_yolo.pt"
    if os.path.exists(custom_yolo_path):
        models['yolo'] = YOLO(custom_yolo_path)
        models['yolo_type'] = "Custom Trained YOLO"
        print("✅ Loaded custom YOLO model")
    else:
        models['yolo'] = YOLO("models/yolov8n.pt")
        models['yolo_type'] = "Default YOLOv8"
        print("⚠️ Using default YOLO model")
    
    # Load Custom Face Recognition Models
    opencv_model_path = "models/opencv_face_model.yml"
    svm_model_path = "models/custom_face_recognition.pkl"
    names_path = "models/face_names.json"
    
    if os.path.exists(opencv_model_path):
        models['face_recognizer'] = cv2.face.LBPHFaceRecognizer_create()
        models['face_recognizer'].read(opencv_model_path)
        models['face_recognition_type'] = "Custom Trained Face Recognition"
        print("✅ Loaded custom OpenCV face recognition model")
        
        # Load SVM model if available
        if os.path.exists(svm_model_path):
            with open(svm_model_path, 'rb') as f:
                models['svm_model'] = pickle.load(f)
            print("✅ Loaded SVM face classifier")
        else:
            models['svm_model'] = None
            print("⚠️ SVM model not found, using OpenCV only")
        
        # Load face names mapping
        if os.path.exists(names_path):
            with open(names_path, 'r') as f:
                models['face_names'] = {int(k): v for k, v in json.load(f).items()}
            print(f"✅ Loaded face names: {list(models['face_names'].values())}")
        else:
            models['face_names'] = {0: "Unknown"}
            print("⚠️ Face names not found, using default")
    else:
        models['face_recognizer'] = None
        models['svm_model'] = None
        models['face_names'] = {0: "Unknown"}
        models['face_recognition_type'] = "MediaPipe Detection Only"
        print("⚠️ No custom face recognition models found")
    
    return models

# Initialize Custom Models
CUSTOM_MODELS = load_custom_models()

# Use custom YOLO model
model = CUSTOM_MODELS['yolo']

# Try to import enhanced detection modules
try:
    from enhanced_litter_engine import EnhancedLitterDetector
    ENHANCED_DETECTION_AVAILABLE = True
    print("✅ Enhanced litter detection modules available")
except ImportError as e:
    print(f"⚠️ Enhanced detection not available: {e}")
    ENHANCED_DETECTION_AVAILABLE = False

# Initialize MediaPipe Face Detection (as backup)
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# Initialize enhanced detector
if ENHANCED_DETECTION_AVAILABLE:
    try:
        enhanced_detector = EnhancedLitterDetector()
        print("✅ Enhanced litter detection engine loaded")
    except Exception as e:
        print(f"⚠️ Enhanced detection failed, using basic detection: {e}")
        enhanced_detector = None
        ENHANCED_DETECTION_AVAILABLE = False
else:
    enhanced_detector = None

# Create directories
os.makedirs("static/evidence", exist_ok=True)
os.makedirs("static/thumbnails", exist_ok=True)

# Global variables
cap = None
frame_count = 0
current_detections = {"objects": [], "faces": [], "recognized_people": [], "timestamp": None}
person_tracker = {}  # Enhanced person tracking
person_counter = 0

# BACKWARD COMPATIBILITY FUNCTIONS
def safe_get_person_name(person):
    """Safely get person name - works with both old and new Person models"""
    return getattr(person, 'name', None)

def safe_set_person_name(person, name):
    """Safely set person name - works with both old and new Person models"""
    try:
        person.name = name
        return True
    except AttributeError:
        # Person model doesn't have name field
        return False

def safe_find_person_by_name(name):
    """Safely find person by name - works with both old and new Person models"""
    try:
        return Person.query.filter_by(name=name).first()
    except:
        # Name field doesn't exist in database
        return None

# Enhanced HTML Template with Custom Models Info
DASHBOARD_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>ECOPE Dashboard - Custom AI Models</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; background: #f5f5f5; }
        .header { background: #2c3e50; color: white; padding: 1rem; text-align: center; }
        .container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
        .model-info { background: #e8f5e8; padding: 1rem; border-radius: 8px; margin: 1rem 0; border-left: 4px solid #27ae60; }
        .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 2rem; }
        .stat-card { background: white; padding: 1.5rem; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center; }
        .stat-number { font-size: 2rem; font-weight: bold; color: #3498db; }
        .video-section { background: white; padding: 1rem; border-radius: 8px; margin-bottom: 2rem; text-align: center; }
        .recent-events { background: white; padding: 1rem; border-radius: 8px; }
        .event-item { padding: 0.8rem; border-bottom: 1px solid #eee; display: flex; justify-content: space-between; align-items: center; }
        .nav-links { text-align: center; margin: 1rem 0; }
        .nav-links a { margin: 0 1rem; padding: 0.5rem 1rem; background: #3498db; color: white; text-decoration: none; border-radius: 4px; }
        .status { background: #27ae60; color: white; padding: 0.5rem; border-radius: 4px; margin: 1rem 0; text-align: center; }
        .person-badge { background: #e74c3c; color: white; padding: 0.2rem 0.5rem; border-radius: 4px; font-size: 0.8rem; }
        .person-name { background: #27ae60; color: white; padding: 0.2rem 0.5rem; border-radius: 4px; font-size: 0.8rem; }
        .penalty-badge { background: #8b0000; color: white; padding: 0.1rem 0.4rem; border-radius: 3px; font-size: 0.7rem; margin-left: 0.5rem; }
        .detection-tips { background: #ecf0f1; padding: 1rem; border-radius: 4px; margin: 1rem 0; }
        .points-breakdown { background: #e8f8f5; padding: 1rem; border-radius: 4px; margin: 1rem 0; }
        .motion-features { background: #fff3cd; padding: 1rem; border-radius: 4px; margin: 1rem 0; border-left: 4px solid #ffc107; }
        .repeat-offender { background: #c0392b; }
        .chronic-offender { background: #8b0000; }
        .recognized-people { background: #d4edda; padding: 1rem; border-radius: 4px; margin: 1rem 0; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🎯 ECOPE Dashboard - Custom AI Models Active</h1>
        <p>Environmental Civic Profiling Engine with Trained Custom Models</p>
    </div>

    <div class="container">
        <div class="nav-links">
            <a href="/">Dashboard</a>
            <a href="/events">Events Log</a>
            <a href="/people">People Profiles</a>
            <a href="/leaderboard">Offender Leaderboard</a>
            <a href="/test-event">Add Test Event</a>
        </div>

        <div class="status">
            🔴 System Online - Custom AI Models Active - Enhanced Recognition Enabled
        </div>

        <div class="model-info">
            <strong>🤖 Active Custom AI Models:</strong>
            <ul>
                <li><strong>Object Detection:</strong> {{ yolo_type }} ({{ model_classes }} classes)</li>
                <li><strong>Face Recognition:</strong> {{ face_type }}</li>
                <li><strong>Known People:</strong> {{ known_people|join(', ') if known_people else 'None trained' }}</li>
                <li><strong>Current Recognition:</strong> {{ current_detections.recognized_people|join(', ') if current_detections.recognized_people else 'None detected' }}</li>
            </ul>
        </div>

        {% if current_detections.recognized_people %}
        <div class="recognized-people">
            <strong>👥 Currently Recognized People:</strong> 
            {% for person in current_detections.recognized_people %}
                <span class="person-name">{{ person }}</span>
            {% endfor %}
        </div>
        {% endif %}

        <div class="motion-features">
            <strong>🚀 Custom Model Features:</strong>
            <ul>
                <li><strong>Custom Object Classes:</strong> Trained specifically on your litter data</li>
                <li><strong>Personal Face Recognition:</strong> Identifies specific individuals by name</li>
                <li><strong>Enhanced Accuracy:</strong> Custom models perform better than generic ones</li>
                <li><strong>Real-time Recognition:</strong> Both OpenCV and SVM models for verification</li>
            </ul>
        </div>

        <div class="points-breakdown">
            <strong>📊 Enhanced Point System:</strong>
            <ul>
                <li><strong>Minor Littering:</strong> 1 point (+ multipliers for repeat offenses)</li>
                <li><strong>Moderate Littering:</strong> 2 points (+ 50% for 2+ violations in 24h)</li>
                <li><strong>Severe Littering:</strong> 4 points (+ 100% for 3+ violations in 24h)</li>
                <li><strong>Known Person Bonus:</strong> Extra tracking when person is recognized by name</li>
                <li><strong>Chronic Offender Penalty:</strong> +30% (5+ total) / +80% (10+ total)</li>
            </ul>
        </div>

        <div class="detection-tips">
            <strong>💡 Testing Tips:</strong>
            <ul>
                <li>Show your <strong>trained objects</strong> clearly in view</li>
                <li>Face the camera directly for <strong>face recognition</strong></li>
                <li>Watch for <strong>name recognition</strong> when known people detected</li>
                <li>Custom models have better accuracy for your specific use case</li>
            </ul>
        </div>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-number">{{ total_events }}</div>
                <div>Total Events</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{{ total_people }}</div>
                <div>People Tracked</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{{ total_points }}</div>
                <div>Total Points Issued</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{{ repeat_offenders }}</div>
                <div>Repeat Offenders</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{{ current_detections.objects|length }}</div>
                <div>Objects Detected</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{{ current_detections.faces }}</div>
                <div>Faces Detected</div>
            </div>
        </div>

        <div class="video-section">
            <h2>🔴 Live Custom AI Detection</h2>
            <img src="{{ url_for('video_feed') }}" style="max-width: 100%; border-radius: 8px;">
            <p style="margin-top: 1rem;">
                <strong>Current Objects:</strong> {{ ', '.join(current_detections.objects) if current_detections.objects else 'None detected' }}
            </p>
            <p><strong>Recognized People:</strong> {{ ', '.join(current_detections.recognized_people) if current_detections.recognized_people else 'None recognized' }}</p>
        </div>

        <div class="recent-events">
            <h2>📋 Recent Events with Custom Recognition</h2>
            {% if recent_events %}
                {% for event in recent_events %}
                <div class="event-item">
                    <div>
                        <strong>{{ event.event_type|title }}</strong> 
                        ({{ event.severity }}) 
                        {% if event.person_name %}
                            <span class="person-name">{{ event.person_name }}</span>
                        {% elif event.person_id %}
                            <span class="person-badge">Person #{{ event.person_id }}</span>
                        {% endif %}
                        {% if event.token_delta %}
                            <span class="penalty-badge">+{{ event.token_delta }} pts</span>
                            {% if event.is_repeat %}
                                <span class="penalty-badge repeat-offender">REPEAT</span>
                            {% endif %}
                            {% if event.is_chronic %}
                                <span class="penalty-badge chronic-offender">CHRONIC</span>
                            {% endif %}
                        {% endif %}
                        <br>
                        <small>Objects: {{ event.litter_boxes|from_json|join(', ') if event.litter_boxes else 'None' }}</small>
                    </div>
                    <div>{{ event.timestamp.strftime('%H:%M:%S') }}</div>
                </div>
                {% endfor %}
            {% else %}
                <p>No events yet. Show trained objects and face camera for custom recognition!</p>
            {% endif %}
        </div>
    </div>

    <script>
        setTimeout(() => { window.location.reload(); }, 15000);
    </script>
</body>
</html>
"""

def initialize_camera():
    """Initialize webcam"""
    global cap
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        return False
    return True

def save_evidence_frame(frame, frame_id):
    """Save frame as evidence"""
    timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    frame_filename = f"frame_{frame_id}_{timestamp_str}.jpg"
    frame_path = os.path.join("static/evidence", frame_filename)
    cv2.imwrite(frame_path, frame)
    
    height, width = frame.shape[:2]
    thumb_width = 300
    thumb_height = int(height * thumb_width / width)
    thumbnail = cv2.resize(frame, (thumb_width, thumb_height))
    
    thumb_filename = f"thumb_{frame_id}_{timestamp_str}.jpg"
    thumb_path = os.path.join("static/thumbnails", thumb_filename)
    cv2.imwrite(thumb_path, thumbnail)
    
    return frame_path, thumb_path

def enhanced_litter_detection(objects_detected):
    """Enhanced litter detection with custom classification"""
    if ENHANCED_DETECTION_AVAILABLE and enhanced_detector:
        # Use enhanced classification
        event_type, severity, penalty_multiplier = enhanced_detector.classify_litter_severity(objects_detected)
        return event_type, severity
    else:
        # Fallback to basic classification
        # High-priority litter (severe)
        severe_litter = ['bottle', 'wine glass', 'cup', 'bowl', 'banana', 'apple', 'orange', 'pizza']
        # Medium-priority litter (moderate)
        moderate_litter = ['cell phone', 'book', 'laptop', 'keyboard', 'mouse', 'remote', 'scissors']
        # Food waste (moderate)
        food_waste = ['sandwich', 'hot dog', 'donut', 'cake', 'broccoli', 'carrot']
        
        detected_severe = [obj for obj in objects_detected if obj.lower() in [item.lower() for item in severe_litter]]
        detected_moderate = [obj for obj in objects_detected if obj.lower() in [item.lower() for item in moderate_litter]]
        detected_food = [obj for obj in objects_detected if obj.lower() in [item.lower() for item in food_waste]]
        
        total_items = len(detected_severe) + len(detected_moderate) + len(detected_food)
        
        if detected_severe and len(detected_severe) >= 2:
            return "littering", "severe"
        elif detected_severe or detected_food or len(detected_moderate) >= 2:
            return "littering", "moderate"
        elif detected_moderate or total_items > 0:
            return "littering", "minor"
        
        return None, None

def enhanced_face_recognition(faces_detected, gray_frame):
    """Enhanced face recognition using custom trained models"""
    recognized_people = []
    person_data = []
    
    if not CUSTOM_MODELS['face_recognizer'] or not faces_detected:
        return recognized_people, person_data
    
    for face_dict in faces_detected:
        try:
            # Convert relative coordinates to absolute
            h, w = gray_frame.shape
            x = int(face_dict['x'] * w)
            y = int(face_dict['y'] * h)
            width = int(face_dict['width'] * w)
            height = int(face_dict['height'] * h)
            
            # Extract face ROI
            face_roi = gray_frame[y:y+height, x:x+width]
            if face_roi.size == 0:
                continue
                
            # Resize face for recognition
            face_roi = cv2.resize(face_roi, (160, 160))
            
            # OpenCV LBPH recognition
            label, confidence = CUSTOM_MODELS['face_recognizer'].predict(face_roi)
            
            # Get person name
            person_name = CUSTOM_MODELS['face_names'].get(label, "Unknown")
            
            # Additional SVM verification if available
            if CUSTOM_MODELS['svm_model'] and confidence < 100:
                try:
                    # Simple feature extraction for SVM
                    features = face_roi.flatten()[:200].reshape(1, -1)
                    svm_pred = CUSTOM_MODELS['svm_model'].predict(features)[0]
                    svm_proba = CUSTOM_MODELS['svm_model'].predict_proba(features)[0]
                    
                    if max(svm_proba) > 0.6 and svm_pred == label:
                        # SVM confirms OpenCV result
                        confidence = confidence * 0.8  # Boost confidence
                except Exception as e:
                    print(f"SVM verification failed: {e}")
            
            # Recognition threshold
            if confidence < 80:  # Lower is better for OpenCV LBPH
                recognized_people.append(person_name)
                person_data.append({
                    'name': person_name,
                    'label': label,
                    'confidence': confidence,
                    'bbox': (x, y, width, height)
                })
                print(f"✅ Recognized: {person_name} (confidence: {confidence:.1f})")
            else:
                print(f"⚠️ Unknown person detected (confidence: {confidence:.1f})")
                
        except Exception as e:
            print(f"Error in face recognition: {e}")
    
    return list(set(recognized_people)), person_data

def create_or_get_person_by_name(person_name):
    """SAFE: Create or get person by recognized name - works with old and new models"""
    with app.app_context():
        if person_name and person_name != "Unknown":
            # Try to find existing person by name (if name field exists)
            existing_person = safe_find_person_by_name(person_name)
            if existing_person:
                return existing_person.id
            
            # Create new person
            person = Person()
            # Try to set name if field exists
            safe_set_person_name(person, person_name)
            
            db.session.add(person)
            db.session.commit()
            print(f"✅ Created new person: ID {person.id}")
            return person.id
        else:
            # Create unnamed person
            person = Person()
            db.session.add(person)
            db.session.commit()
            return person.id

def enhanced_person_tracking(faces_detected, gray_frame):
    """Enhanced person tracking with face recognition"""
    global person_tracker, person_counter
    
    if not faces_detected:
        return None, []
    
    # Get recognized people
    recognized_people, person_data = enhanced_face_recognition(faces_detected, gray_frame)
    
    # If we have recognized people, use them
    if recognized_people:
        primary_person = recognized_people[0]  # Use first recognized person
        person_id = create_or_get_person_by_name(primary_person)
        return person_id, recognized_people
    
    # Fallback to position-based tracking for unknown faces
    best_face = max(faces_detected, key=lambda f: f['width'] * f['height'])
    face_center = (best_face['x'] + best_face['width']/2, best_face['y'] + best_face['height']/2)
    
    # Find closest existing person within threshold
    threshold = 0.15
    closest_person_id = None
    min_distance = float('inf')
    
    for person_id, (last_center, last_seen) in person_tracker.items():
        if (datetime.now() - last_seen).seconds < 30:
            distance = ((face_center[0] - last_center[0])**2 + (face_center[1] - last_center[1])**2)**0.5
            if distance < threshold and distance < min_distance:
                min_distance = distance
                closest_person_id = person_id
    
    if closest_person_id:
        person_tracker[closest_person_id] = (face_center, datetime.now())
        return closest_person_id, []
    else:
        person_counter += 1
        person_id = create_or_get_person_by_name(None)
        person_tracker[person_id] = (face_center, datetime.now())
        return person_id, []

def calculate_token_penalty(person_id, event_type, severity):
    """Calculate token penalty with repeat offender multiplier"""
    base_tokens = {"severe": 4, "moderate": 2, "minor": 1}
    base_penalty = base_tokens.get(severity, 1)
    
    with app.app_context():
        person = Person.query.get(person_id)
        if not person:
            return base_penalty, 0, 0
        
        # Check recent violations (last 24 hours)
        recent_cutoff = datetime.utcnow() - timedelta(hours=24)
        recent_events = Event.query.filter(
            Event.person_id == person_id,
            Event.timestamp >= recent_cutoff,
            Event.event_type == 'littering'
        ).count()
        
        # Check total violation history
        total_violations = Event.query.filter(
            Event.person_id == person_id,
            Event.event_type == 'littering'
        ).count()
        
        # Apply multipliers
        multiplier = 1.0
        
        # Recent repeat offender (within 24 hours)
        if recent_events >= 3:
            multiplier += 1.0  # Double penalty
            print(f"⚠️ Repeat offender penalty applied: {recent_events} violations in 24h")
        elif recent_events >= 2:
            multiplier += 0.5  # 1.5x penalty
        
        # Chronic offender (many total violations)
        if total_violations >= 10:
            multiplier += 0.8  # Additional 80% penalty
            print(f"⚠️ Chronic offender penalty applied: {total_violations} total violations")
        elif total_violations >= 5:
            multiplier += 0.3  # Additional 30% penalty
        
        # Known person bonus (if person has a name)
        person_name = safe_get_person_name(person)
        if person_name:
            print(f"🎯 Known person detected: {person_name}")
        
        final_penalty = int(base_penalty * multiplier)
        print(f"💰 Token calculation: Base({base_penalty}) × Multiplier({multiplier:.1f}) = {final_penalty}")
        
        return final_penalty, recent_events, total_violations

def log_detection_event(objects, faces, frame_path, thumb_path, person_id=None, recognized_people=None):
    """Enhanced logging with face recognition data"""
    event_type, severity = enhanced_litter_detection(objects)
    
    if event_type:  # Only log if litter detected
        with app.app_context():
            # Calculate enhanced penalty
            token_penalty, recent_count, total_count = calculate_token_penalty(
                person_id, event_type, severity
            ) if person_id else (0, 0, 0)
            
            event = Event(
                person_id=person_id,
                event_type=event_type,
                severity=severity,
                confidence=0.85,
                frame_path=frame_path,
                thumb_path=thumb_path,
                litter_boxes=json.dumps(objects),
                face_boxes=json.dumps(faces)
            )
            db.session.add(event)
            db.session.flush()
            
            if person_id:
                # Create token entry
                reason = f"{event_type}_{severity}"
                if recent_count >= 2:
                    reason += f"_repeat_{recent_count}"
                if total_count >= 5:
                    reason += f"_chronic_{total_count}"
                if recognized_people:
                    reason += f"_known_person"
                
                token = Token(
                    person_id=person_id,
                    delta=token_penalty,
                    reason=reason,
                    event_id=event.id
                )
                db.session.add(token)
                
                # Update person totals
                person = Person.query.get(person_id)
                if person:
                    person.total_tokens += token_penalty
                    person.last_seen = datetime.utcnow()
                    person.update_category()
                    
                    # Store additional statistics
                    notes_data = {
                        'recent_violations_24h': recent_count + 1,
                        'total_violations': total_count + 1,
                        'last_violation_severity': severity,
                        'last_violation_objects': objects
                    }
                    if recognized_people:
                        notes_data['recognized_as'] = recognized_people
                    
                    person.notes = json.dumps(notes_data)
            
            db.session.commit()
            
            print(f"✅ Event logged: {event_type} ({severity})")
            print(f"   Person: #{person_id}")
            if recognized_people:
                print(f"   Recognized: {', '.join(recognized_people)}")
            print(f"   Objects: {objects}")
            print(f"   Penalty: +{token_penalty} tokens")
            if person_id:
                print(f"   Recent violations: {recent_count + 1}")
                print(f"   Total violations: {total_count + 1}")
            
            return True
    
    return False

def generate_frames():
    """Generate video frames with custom AI models"""
    global frame_count, current_detections
    
    while True:
        if cap is None:
            break
            
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        
        # YOLO detection with custom model
        results = model(frame, conf=0.4)
        annotated_frame = results[0].plot()
        
        # Extract objects
        objects_detected = []
        for r in results:
            for box in r.boxes:
                if box.conf[0] > 0.5:
                    cls_id = int(box.cls[0])
                    name = model.names[cls_id]
                    objects_detected.append(name)

        # Face detection with MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_results = face_detection.process(frame_rgb)
        
        faces_detected = []
        recognized_people = []
        
        if face_results.detections:
            for detection in face_results.detections:
                mp_drawing.draw_detection(annotated_frame, detection)
                bbox = detection.location_data.relative_bounding_box
                faces_detected.append({
                    'x': bbox.xmin, 'y': bbox.ymin,
                    'width': bbox.width, 'height': bbox.height,
                    'confidence': detection.score[0]
                })
            
            # Custom face recognition
            if CUSTOM_MODELS['face_recognizer']:
                recognized_people, person_data = enhanced_face_recognition(faces_detected, gray_frame)
                
                # Draw recognition results on frame
                for person in person_data:
                    x, y, w, h = person['bbox']
                    name = person['name']
                    conf = person['confidence']
                    
                    # Draw name and confidence
                    cv2.putText(annotated_frame, f"{name} ({conf:.1f})", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Update current detections
        current_detections = {
            "objects": list(set(objects_detected)),
            "faces": len(faces_detected),
            "recognized_people": recognized_people,
            "timestamp": datetime.now().isoformat()
        }

        # Enhanced logging logic
        if frame_count % 45 == 0:
            event_type, severity = enhanced_litter_detection(objects_detected)
            
            if event_type:
                frame_path, thumb_path = save_evidence_frame(annotated_frame, frame_count)
                
                person_id = None
                if faces_detected:
                    person_id, recognized_people_tracking = enhanced_person_tracking(faces_detected, gray_frame)
                
                # Log with enhanced context
                event_logged = log_detection_event(objects_detected, faces_detected, 
                                                  frame_path, thumb_path, person_id, recognized_people)
                
                if event_logged:
                    print(f"🎯 Detection Summary:")
                    print(f"   Objects: {objects_detected}")
                    print(f"   Event: {event_type} ({severity})")
                    print(f"   Person: #{person_id}")
                    if recognized_people:
                        print(f"   Recognized: {', '.join(recognized_people)}")

        # Add detection info overlay
        cv2.putText(annotated_frame, f"Objects: {len(objects_detected)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Faces: {len(faces_detected)}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show model info
        cv2.putText(annotated_frame, f"YOLO: {CUSTOM_MODELS['yolo_type']}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(annotated_frame, f"Face: {CUSTOM_MODELS['face_recognition_type']}", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        if objects_detected:
            cv2.putText(annotated_frame, f"Detected: {', '.join(objects_detected[:3])}", 
                       (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        if recognized_people:
            cv2.putText(annotated_frame, f"Recognized: {', '.join(recognized_people[:2])}", 
                       (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Add custom filter for JSON parsing in templates
@app.template_filter('from_json')
def from_json_filter(value):
    try:
        return json.loads(value) if value else []
    except:
        return []

# Flask Routes - ALL WITH BACKWARD COMPATIBILITY
@app.route('/')
def dashboard():
    """SAFE: Enhanced dashboard with custom models info - works with old and new Person models"""
    with app.app_context():
        total_events = Event.query.count()
        total_people = Person.query.count()
        
        # Calculate total points issued
        total_points = db.session.query(db.func.sum(Token.delta)).scalar() or 0
        
        # Count repeat offenders (people with 5+ total violations)
        repeat_offenders = Person.query.filter(Person.total_tokens >= 5).count()
        
        # SAFE: Get recent events with enhanced info
        recent_events = Event.query.order_by(Event.timestamp.desc()).limit(8).all()
        for event in recent_events:
            token = Token.query.filter_by(event_id=event.id).first()
            if token:
                event.token_delta = token.delta
                event.is_repeat = 'repeat' in token.reason
                event.is_chronic = 'chronic' in token.reason
            else:
                event.token_delta = 0
                event.is_repeat = False
                event.is_chronic = False
            
            # SAFE: Get person name if available
            event.person_name = None
            if event.person_id:
                person = Person.query.get(event.person_id)
                if person:
                    # Safe name access - won't crash if name doesn't exist
                    event.person_name = safe_get_person_name(person)
        
    return render_template_string(DASHBOARD_TEMPLATE, 
                         total_events=total_events,
                         total_people=total_people,
                         total_points=total_points,
                         repeat_offenders=repeat_offenders,
                         recent_events=recent_events,
                         current_detections=current_detections,
                         yolo_type=CUSTOM_MODELS['yolo_type'],
                         face_type=CUSTOM_MODELS['face_recognition_type'],
                         known_people=list(CUSTOM_MODELS['face_names'].values()),
                         model_classes=len(model.names))

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/events')
def events_list():
    """SAFE: Events listing page with enhanced details - works with old and new Person models"""
    with app.app_context():
        events = Event.query.order_by(Event.timestamp.desc()).limit(50).all()
    
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>ECOPE Events - Custom AI Models</title>
        <style>
            body { font-family: Arial; margin: 20px; }
            table { width: 100%; border-collapse: collapse; margin: 20px 0; }
            th, td { padding: 8px; border: 1px solid #ddd; text-align: left; }
            th { background: #f0f0f0; }
            .back-btn { background: #3498db; color: white; padding: 10px; text-decoration: none; border-radius: 4px; }
            tr:nth-child(even) { background: #f9f9f9; }
            .severity-severe { color: #e74c3c; font-weight: bold; }
            .severity-moderate { color: #f39c12; font-weight: bold; }
            .severity-minor { color: #f39c12; }
            .high-penalty { background: #ffebee; }
            .known-person { background: #e8f5e8; }
            .model-info { background: #e8f5e8; padding: 1rem; margin: 1rem 0; border-radius: 4px; }
        </style>
    </head>
    <body>
        <h1>📋 ECOPE Events - Custom AI Recognition (Backward Compatible)</h1>
        <a href="/" class="back-btn">← Back to Dashboard</a>
        
        <div class="model-info">
            <strong>🤖 Custom Models Active:</strong> """ + CUSTOM_MODELS['yolo_type'] + """ + """ + CUSTOM_MODELS['face_recognition_type'] + """
        </div>
        
        <table>
            <tr>
                <th>ID</th><th>Timestamp</th><th>Type</th><th>Severity</th><th>Person</th><th>Objects</th><th>Points</th><th>Recognition</th>
            </tr>
    """
    
    if not events:
        html += "<tr><td colspan='8'>No events recorded yet. Show trained objects and face camera for custom recognition!</td></tr>"
    else:
        for event in events:
            try:
                litter_objects = json.loads(event.litter_boxes) if event.litter_boxes else []
                objects_str = ', '.join(litter_objects[:4]) + ('...' if len(litter_objects) > 4 else '')
                
                # Get token information
                token = Token.query.filter_by(event_id=event.id).first()
                token_delta = token.delta if token else 0
                
                # SAFE: Person info handling
                person_info = f"#{event.person_id}" if event.person_id else "Unknown"
                recognition_info = "Position-based"
                row_class = ""
                
                if event.person_id:
                    person = Person.query.get(event.person_id)
                    if person:
                        # Safe name access
                        person_name = safe_get_person_name(person)
                        if person_name:
                            person_info = person_name
                            recognition_info = "Face Recognition"
                            row_class = "known-person"
                
                severity_class = f"severity-{event.severity}" if event.severity else ""
                if token_delta > 2:  # High penalty
                    row_class = "high-penalty"
                
                html += f"""
                <tr class="{row_class}">
                    <td>{event.id}</td>
                    <td>{event.timestamp.strftime('%m/%d %H:%M:%S')}</td>
                    <td>{event.event_type or 'N/A'}</td>
                    <td><span class="{severity_class}">{event.severity or 'N/A'}</span></td>
                    <td>{person_info}</td>
                    <td>{objects_str}</td>
                    <td><strong>+{token_delta}</strong></td>
                    <td>{recognition_info}</td>
                </tr>
                """
            except Exception as e:
                print(f"Error displaying event {event.id}: {e}")
    
    html += """
        </table>
        <p><strong>Total Events:</strong> """ + str(len(events)) + """</p>
        <p><strong>Legend:</strong> Green background = Face recognized by custom model</p>
    </body>
    </html>
    """
    
    return html

@app.route('/people')
def people_list():
    """SAFE: Enhanced people listing with face recognition info - works with old and new Person models"""
    with app.app_context():
        people = Person.query.order_by(Person.total_tokens.desc()).all()
    
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>ECOPE People - Custom Recognition (Backward Compatible)</title>
        <style>
            body { font-family: Arial; margin: 20px; }
            table { width: 100%; border-collapse: collapse; margin: 20px 0; }
            th, td { padding: 10px; border: 1px solid #ddd; text-align: left; }
            th { background: #f0f0f0; }
            .back-btn { background: #3498db; color: white; padding: 10px; text-decoration: none; border-radius: 4px; }
            .category { padding: 5px 10px; border-radius: 4px; color: white; font-size: 0.9em; }
            .neutral { background: #95a5a6; }
            .minor-violator { background: #f39c12; }
            .moderate-violator { background: #e67e22; }
            .severe-violator { background: #e74c3c; }
            .chronic-offender { background: #8b0000; }
            .community-champion { background: #27ae60; }
            .model-citizen { background: #16a085; }
            tr:nth-child(even) { background: #f9f9f9; }
            .high-points { background: #ffebee; }
            .known-person { background: #e8f5e8; }
            .model-note { background: #e3f2fd; padding: 1rem; margin: 1rem 0; border-radius: 4px; }
        </style>
    </head>
    <body>
        <h1>👥 ECOPE People - Custom Face Recognition (Safe Mode)</h1>
        <a href="/" class="back-btn">← Back to Dashboard</a>
        
        <div class="model-note">
            <strong>🎯 Custom Recognition Active:</strong> """ + CUSTOM_MODELS['face_recognition_type'] + """<br>
            <small>Backward compatible with existing database schema</small>
        </div>
        
        <table>
            <tr>
                <th>Person</th><th>Recognition</th><th>Total Points</th><th>Category</th><th>Violations</th><th>Last Seen</th><th>Status</th>
            </tr>
    """
    
    if not people:
        html += "<tr><td colspan='7'>No people tracked yet. Face camera for custom recognition!</td></tr>"
    else:
        for person in people:
            try:
                # Get violation counts
                total_violations = Event.query.filter_by(person_id=person.id, event_type='littering').count()
                
                category_class = person.category.lower().replace(' ', '-')
                row_class = ""
                
                # SAFE: Person identification
                person_name = safe_get_person_name(person)
                if person_name:
                    person_display = person_name
                    recognition_type = "Face Recognition"
                    row_class = "known-person"
                else:
                    person_display = f"Person #{person.id}"
                    recognition_type = "Position Tracking"
                
                if person.total_tokens >= 10:
                    row_class = "high-points"
                
                html += f"""
                <tr class="{row_class}">
                    <td><strong>{person_display}</strong></td>
                    <td>{recognition_type}</td>
                    <td><strong>{person.total_tokens}</strong></td>
                    <td><span class="category {category_class}">{person.category}</span></td>
                    <td>{total_violations}</td>
                    <td>{person.last_seen.strftime('%m/%d %H:%M') if person.last_seen else 'Never'}</td>
                    <td>{'🟢 Active' if person.last_seen and (datetime.utcnow() - person.last_seen).seconds < 300 else '🔴 Inactive'}</td>
                </tr>
                """
            except Exception as e:
                print(f"Error displaying person {person.id}: {e}")
    
    html += """
        </table>
        <p><strong>Total People:</strong> """ + str(len(people)) + """</p>
        <p><strong>Legend:</strong> Green background = Known person via face recognition</p>
    </body>
    </html>
    """
    
    return html

@app.route('/leaderboard')
def offender_leaderboard():
    """SAFE: Leaderboard with custom recognition info - works with old and new Person models"""
    with app.app_context():
        # Get top offenders
        top_offenders = Person.query.filter(Person.total_tokens > 0).order_by(
            Person.total_tokens.desc()
        ).limit(20).all()
        
        # Get their violation counts
        for person in top_offenders:
            person.violation_count = Event.query.filter_by(
                person_id=person.id, 
                event_type='littering'
            ).count()
    
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>ECOPE Leaderboard - Custom Recognition (Backward Compatible)</title>
        <style>
            body { font-family: Arial; margin: 20px; background: #f5f5f5; }
            .header { background: #c0392b; color: white; padding: 1rem; text-align: center; border-radius: 8px; }
            table { width: 100%; border-collapse: collapse; margin: 20px 0; background: white; }
            th, td { padding: 12px; border: 1px solid #ddd; text-align: left; }
            th { background: #e74c3c; color: white; }
            .back-btn { background: #3498db; color: white; padding: 10px; text-decoration: none; border-radius: 4px; }
            .rank { font-weight: bold; font-size: 1.2em; }
            .category { padding: 5px 10px; border-radius: 4px; color: white; font-size: 0.9em; }
            .chronic-offender { background: #8b0000; }
            .severe-violator { background: #e74c3c; }
            .moderate-violator { background: #e67e22; }
            .minor-violator { background: #f39c12; }
            tr:nth-child(even) { background: #f9f9f9; }
            .known-person { background: #e8f5e8; }
            .trophy { font-size: 1.5em; }
            .custom-info { background: #fff3cd; padding: 1rem; margin: 1rem 0; border-radius: 4px; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🏆 ECOPE Leaderboard - Custom AI Recognition</h1>
            <p>Environmental Violators Tracked by Custom Models (Backward Compatible)</p>
        </div>
        
        <a href="/" class="back-btn">← Back to Dashboard</a>
        
        <div class="custom-info">
            <strong>🤖 Custom Recognition:</strong> """ + CUSTOM_MODELS['yolo_type'] + """ + """ + CUSTOM_MODELS['face_recognition_type'] + """<br>
            <small>Works safely with existing database schema</small>
        </div>
        
        <table>
            <tr>
                <th>Rank</th><th>Person</th><th>Recognition Type</th><th>Total Points</th><th>Category</th><th>Violations</th>
            </tr>
    """
    
    if not top_offenders:
        html += "<tr><td colspan='6'>No offenders yet. Custom AI system is monitoring...</td></tr>"
    else:
        for i, person in enumerate(top_offenders, 1):
            trophy = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            category_class = person.category.lower().replace(' ', '-')
            
            # SAFE: Person identification
            row_class = ""
            person_name = safe_get_person_name(person)
            if person_name:
                person_display = person_name
                recognition_type = "Face Recognition"
                row_class = "known-person"
            else:
                person_display = f"Person #{person.id}"
                recognition_type = "Position Tracking"
            
            html += f"""
            <tr class="{row_class}">
                <td class="rank">{trophy}</td>
                <td><strong>{person_display}</strong></td>
                <td>{recognition_type}</td>
                <td><strong>{person.total_tokens}</strong> points</td>
                <td><span class="category {category_class}">{person.category}</span></td>
                <td>{person.violation_count}</td>
            </tr>
            """
    
    html += """
        </table>
        <p><strong>Legend:</strong></p>
        <ul>
            <li>Green background = Known person identified by face recognition</li>
            <li>Custom YOLO model detects your trained object classes</li>
            <li>Face recognition identifies specific individuals by name</li>
            <li>Backward compatible with existing database schema</li>
        </ul>
    </body>
    </html>
    """
    
    return html

@app.route('/test-event')
def create_test_event():
    """SAFE: Create test event with custom model simulation - works with old and new Person models"""
    with app.app_context():
        # Create named test person (safely)
        person_name = list(CUSTOM_MODELS['face_names'].values())[0] if CUSTOM_MODELS['face_names'] else "Test Person"
        person = Person(total_tokens=3)
        # Safe name setting
        safe_set_person_name(person, person_name)
        person.update_category()
        db.session.add(person)
        db.session.flush()
        
        # Create test event
        penalty, recent, total = calculate_token_penalty(person.id, "littering", "moderate")
        
        event = Event(
            person_id=person.id,
            event_type="littering",
            severity="moderate",
            confidence=0.95,
            frame_path="static/evidence/test_custom.jpg",
            thumb_path="static/thumbnails/test_custom.jpg",
            litter_boxes=json.dumps(["bottle", "cup"]),
            face_boxes=json.dumps([{"x": 0.3, "y": 0.2, "width": 0.2, "height": 0.3}])
        )
        db.session.add(event)
        db.session.flush()
        
        token = Token(
            person_id=person.id,
            delta=penalty,
            reason="littering_moderate_known_person",
            event_id=event.id
        )
        db.session.add(token)
        
        person.total_tokens += penalty
        person.update_category()
        db.session.commit()
        
        # Safe name display
        display_name = safe_get_person_name(person) or f"Person #{person.id}"
        
        return f"""
        <h2>✅ Custom AI Test Event Created! (Backward Compatible)</h2>
        <div style="background: #e8f5e8; padding: 1rem; margin: 1rem 0; border-radius: 4px;">
            <strong>🤖 Custom Model Simulation:</strong>
            <p><strong>Person:</strong> {display_name} (ID: #{person.id})</p>
            <p><strong>Recognition:</strong> Face Recognition (Custom Model)</p>
            <p><strong>Objects:</strong> bottle, cup (Custom YOLO Detection)</p>
            <p><strong>Event:</strong> Littering (Moderate severity)</p>
            <p><strong>Points Added:</strong> <strong>{penalty}</strong></p>
            <p><strong>Total Points:</strong> <strong>{person.total_tokens}</strong></p>
            <p><strong>Category:</strong> <strong>{person.category}</strong></p>
            <p><strong>Compatibility:</strong> Works with old and new database schemas</p>
        </div>
        
        <div style="background: #fff3cd; padding: 1rem; margin: 1rem 0; border-radius: 4px;">
            <strong>🎯 Custom Model Features Demonstrated:</strong>
            <ul>
                <li>Named person recognition using trained face model (if schema supports)</li>
                <li>Custom object detection with your YOLO model</li>
                <li>Enhanced tracking and penalty calculation</li>
                <li>Backward compatibility with existing data</li>
                <li>Safe attribute access prevents crashes</li>
            </ul>
        </div>
        
        <p><a href="/" style="background: #3498db; color: white; padding: 10px; text-decoration: none; border-radius: 4px;">← Back to Dashboard</a></p>
        <p>
            <a href="/events" style="background: #e67e22; color: white; padding: 10px; text-decoration: none; border-radius: 4px;">View Events</a> | 
            <a href="/people" style="background: #27ae60; color: white; padding: 10px; text-decoration: none; border-radius: 4px;">View People</a> | 
            <a href="/leaderboard" style="background: #c0392b; color: white; padding: 10px; text-decoration: none; border-radius: 4px;">View Leaderboard</a>
        </p>
        """

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        print("✅ Database initialized")
    
    if initialize_camera():
        print("🚀 ECOPE Custom AI System Starting...")
        print("🎥 Webcam initialized")
        print(f"🤖 YOLO Model: {CUSTOM_MODELS['yolo_type']}")
        print(f"👤 Face Recognition: {CUSTOM_MODELS['face_recognition_type']}")
        print(f"📋 Known People: {list(CUSTOM_MODELS['face_names'].values())}")
        print("🛡️ Backward Compatibility: ENABLED")
        print("🌐 Dashboard: http://127.0.0.1:5000")
        print("📊 Events: http://127.0.0.1:5000/events")
        print("👥 People: http://127.0.0.1:5000/people")
        print("🏆 Leaderboard: http://127.0.0.1:5000/leaderboard")
        print("\n" + "="*60)
        print("🎯 CUSTOM AI FEATURES ACTIVE:")
        print("✅ Custom YOLO for your specific object classes")
        print("✅ Face recognition with your trained people")
        print("✅ Enhanced person tracking by name")
        print("✅ Improved accuracy over generic models")
        print("✅ SAFE: Works with old database schema")
        print("="*60)
        
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    else:
        print("❌ Failed to initialize camera")
