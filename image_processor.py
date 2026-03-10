import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import os

class ImageProcessor:
    def __init__(self):
        # Load YOLO model for object detection
        self.model = YOLO('yolov8n.pt')  # Using YOLOv8 nano for faster processing
        
    def detect_objects(self, image_path):
        """Detect objects in the image using YOLO"""
        try:
            # Run inference
            results = self.model(image_path)
            
            # Extract detected objects
            detected_objects = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get class name
                        class_id = int(box.cls[0])
                        class_name = result.names[class_id]
                        confidence = float(box.conf[0])
                        
                        if confidence > 0.5:  # Only include high confidence detections
                            detected_objects.append({
                                'object': class_name,
                                'confidence': confidence
                            })
            
            return detected_objects
        except Exception as e:
            print(f"Error in object detection: {e}")
            return []
    
    def analyze_selfie(self, image_path):
        """Analyze selfie for mood and features"""
        try:
            # For now, return basic emotion detection
            # You can integrate a face emotion model here
            detected_objects = self.detect_objects(image_path)
            
            # Check if person is detected
            has_person = any(obj['object'] == 'person' for obj in detected_objects)
            
            # Mock mood detection from selfie (replace with actual model)
            moods = ['happy', 'sad', 'neutral', 'excited']
            import random
            detected_mood = random.choice(moods)
            
            return {
                'has_person': has_person,
                'detected_mood': detected_mood,
                'objects': detected_objects
            }
        except Exception as e:
            print(f"Error in selfie analysis: {e}")
            return {'has_person': False, 'detected_mood': 'unknown', 'objects': []}
    
    def extract_scene_info(self, image_path):
        """Extract scene information from image"""
        try:
            objects = self.detect_objects(image_path)
            
            # Categorize objects
            scene_categories = {
                'indoor': ['chair', 'couch', 'bed', 'table', 'tv', 'laptop'],
                'outdoor': ['car', 'bicycle', 'traffic light', 'bench', 'backpack'],
                'nature': ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'tree'],
                'food': ['pizza', 'sandwich', 'cake', 'apple', 'orange', 'banana']
            }
            
            scene_type = 'unknown'
            for category, items in scene_categories.items():
                if any(obj['object'] in items for obj in objects):
                    scene_type = category
                    break
            
            return {
                'scene_type': scene_type,
                'objects': objects,
                'object_count': len(objects)
            }
        except Exception as e:
            print(f"Error in scene extraction: {e}")
            return {'scene_type': 'unknown', 'objects': [], 'object_count': 0}