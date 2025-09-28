from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///ecope.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class Person(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=True)  # Added name field
    total_tokens = db.Column(db.Integer, default=0)
    last_seen = db.Column(db.DateTime, nullable=True)
    category = db.Column(db.String(50), default="Neutral")
    embedding_data = db.Column(db.Text, nullable=True)
    notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    events = db.relationship('Event', backref='person', lazy=True)
    tokens = db.relationship('Token', backref='person', lazy=True)
    
    def update_category(self):
        """Update person category based on total tokens"""
        if self.total_tokens == 0:
            self.category = "Neutral"
        elif self.total_tokens <= 2:
            self.category = "Minor Violator"
        elif self.total_tokens <= 5:
            self.category = "Moderate Violator"
        elif self.total_tokens <= 10:
            self.category = "Severe Violator"
        else:
            self.category = "Chronic Offender"

class Event(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    person_id = db.Column(db.Integer, db.ForeignKey('person.id'), nullable=True)
    event_type = db.Column(db.String(50), nullable=True)
    severity = db.Column(db.String(20), nullable=True)
    confidence = db.Column(db.Float, nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    frame_path = db.Column(db.String(200), nullable=True)
    thumb_path = db.Column(db.String(200), nullable=True)
    litter_boxes = db.Column(db.Text, nullable=True)
    face_boxes = db.Column(db.Text, nullable=True)
    
    # Relationships
    tokens = db.relationship('Token', backref='event', lazy=True)

class Token(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    person_id = db.Column(db.Integer, db.ForeignKey('person.id'), nullable=False)
    event_id = db.Column(db.Integer, db.ForeignKey('event.id'), nullable=True)
    delta = db.Column(db.Integer, nullable=False)
    reason = db.Column(db.String(100), nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
