import cv2
import numpy as np
import os
from typing import List, Dict, Tuple, Optional
import torch

class VehicleDetector:
    """Vehicle detection class using YOLOv8 for object detection"""
    
    def __init__(self, model_path: Optional[str] = None, confidence_threshold: float = 0.5):
        """
        Initialize the vehicle detector with YOLOv8.
        
        Args:
            model_path: Path to YOLOv8 model weights
            confidence_threshold: Minimum confidence for detection (0-1)
        """
        self.confidence_threshold = confidence_threshold
        self.emergency_vehicle_types = {
            'ambulance': 1,
            'fire_truck': 2,
            'police_car': 3
        }
        
        # Initialize YOLOv8 model
        try:
            # Check if torch is available
            if not torch.cuda.is_available():
                print("CUDA not available, using CPU")
            
            # Try to load YOLOv8 model using Ultralytics if available
            try:
                from ultralytics import YOLO
                
                if model_path and os.path.exists(model_path):
                    self.model = YOLO(model_path)
                else:
                    # Use a pre-trained YOLOv8 model
                    self.model = YOLO('yolov8n.pt')
                print("YOLOv8 model loaded successfully")
            except ImportError:
                print("Ultralytics package not found. Using OpenCV DNN as fallback.")
                self.model = None
                self._initialize_cv2_detector()
        except Exception as e:
            print(f"Error initializing YOLOv8: {e}")
            self.model = None
            self._initialize_cv2_detector()
    
    def _initialize_cv2_detector(self):
        """Initialize OpenCV-based detector as fallback"""
        # Use a pre-trained model with OpenCV DNN as fallback
        print("Initializing OpenCV DNN detector")
        self.classes = [
            'person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck',
            'traffic light', 'fire hydrant', 'stop sign', 'ambulance', 'fire truck', 'police car'
        ]
        
        # Try to use a COCO model as fallback
        try:
            model_path = os.path.join(os.path.dirname(__file__), 'models')
            os.makedirs(model_path, exist_ok=True)
            
            config_path = os.path.join(model_path, 'yolov3.cfg')
            weights_path = os.path.join(model_path, 'yolov3.weights')
            
            # Check if model files exist, otherwise inform user to download
            if not (os.path.exists(config_path) and os.path.exists(weights_path)):
                print(f"Please download YOLOv3 config and weights to {model_path}")
                print("Config: https://github.com/pjreddie/darknet/blob/master/cfg/yolov3.cfg")
                print("Weights: https://pjreddie.com/media/files/yolov3.weights")
            else:
                self.cv2_net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
                self.cv2_layer_names = self.cv2_net.getLayerNames()
                self.cv2_output_layers = [self.cv2_layer_names[i - 1] for i in self.cv2_net.getUnconnectedOutLayers()]
                print("OpenCV DNN detector initialized")
        except Exception as e:
            print(f"Error initializing OpenCV DNN detector: {e}")
            self.cv2_net = None
    
    def detect_vehicles(self, image: np.ndarray) -> Dict:
        """
        Detect vehicles in an image.
        
        Args:
            image: Image as numpy array (BGR format from OpenCV)
            
        Returns:
            Dictionary with detected vehicles and counts
        """
        if self.model is not None:
            return self._detect_with_yolo(image)
        elif hasattr(self, 'cv2_net') and self.cv2_net is not None:
            return self._detect_with_opencv(image)
        else:
            # Fallback to basic motion detection if no models are available
            return self._detect_with_motion(image)
    
    def _detect_with_yolo(self, image: np.ndarray) -> Dict:
        """Detect vehicles using YOLOv8"""
        results = self.model(image)
        
        # Process results
        detections = []
        vehicle_count = 0
        emergency_vehicles = []
        
        # Extract detection results
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Get confidence
                conf = float(box.conf[0])
                
                # Get class
                cls = int(box.cls[0])
                cls_name = results[0].names[cls]
                
                # Filter by confidence and class
                if conf > self.confidence_threshold:
                    # Check if it's a vehicle class (car, bus, truck, motorcycle)
                    if cls_name in ['car', 'bus', 'truck', 'motorcycle']:
                        vehicle_count += 1
                        detections.append({
                            'class': cls_name,
                            'confidence': conf,
                            'box': (x1, y1, x2, y2)
                        })
                    
                    # Check if it's an emergency vehicle
                    elif cls_name in ['ambulance', 'fire truck', 'police car']:
                        emergency_vehicles.append({
                            'type': cls_name,
                            'confidence': conf,
                            'box': (x1, y1, x2, y2)
                        })
        
        return {
            'vehicle_count': vehicle_count,
            'detections': detections,
            'emergency_vehicles': emergency_vehicles
        }
    
    def _detect_with_opencv(self, image: np.ndarray) -> Dict:
        """Detect vehicles using OpenCV DNN"""
        height, width = image.shape[:2]
        
        # Prepare image for the network
        blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.cv2_net.setInput(blob)
        
        # Run forward pass
        layer_outputs = self.cv2_net.forward(self.cv2_output_layers)
        
        # Process outputs
        boxes = []
        confidences = []
        class_ids = []
        
        for output in layer_outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > self.confidence_threshold:
                    # Object detected
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    # Rectangle coordinates
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply non-maximum suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, 0.4)
        
        # Count vehicles and emergency vehicles
        vehicle_count = 0
        detections = []
        emergency_vehicles = []
        
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                label = str(self.classes[class_ids[i]])
                confidence = confidences[i]
                
                if label in ['car', 'truck', 'motorcycle', 'bus']:
                    vehicle_count += 1
                    detections.append({
                        'class': label,
                        'confidence': confidence,
                        'box': (x, y, x + w, y + h)
                    })
                elif label in ['ambulance', 'fire truck', 'police car']:
                    emergency_vehicles.append({
                        'type': label,
                        'confidence': confidence,
                        'box': (x, y, x + w, y + h)
                    })
        
        return {
            'vehicle_count': vehicle_count,
            'detections': detections,
            'emergency_vehicles': emergency_vehicles
        }
    
    def _detect_with_motion(self, image: np.ndarray) -> Dict:
        """
        Basic motion-based vehicle detection as last resort fallback.
        This is a simplified placeholder implementation.
        """
        # Convert to grayscale and apply blur
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply threshold
        _, threshold = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(threshold, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by size to estimate vehicle count
        vehicle_count = 0
        detections = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:  # Minimum area threshold
                x, y, w, h = cv2.boundingRect(contour)
                vehicle_count += 1
                detections.append({
                    'class': 'unknown',
                    'confidence': 0.5,
                    'box': (x, y, x + w, y + h)
                })
        
        return {
            'vehicle_count': vehicle_count,
            'detections': detections,
            'emergency_vehicles': []  # Can't reliably detect emergency vehicles with basic motion
        }
    
    def process_video_stream(self, video_stream):
        """
        Process video stream for vehicle detection.
        
        Args:
            video_stream: Video stream URL or device ID
            
        Returns:
            Generator yielding detection results
        """
        cap = cv2.VideoCapture(video_stream)
        
        if not cap.isOpened():
            print(f"Error opening video stream: {video_stream}")
            return
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect vehicles in the frame
                results = self.detect_vehicles(frame)
                
                # Draw bounding boxes (for debugging/visualization)
                for detection in results['detections']:
                    x1, y1, x2, y2 = detection['box']
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{detection['class']} {detection['confidence']:.2f}", 
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Highlight emergency vehicles
                for ev in results['emergency_vehicles']:
                    x1, y1, x2, y2 = ev['box']
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"{ev['type']} {ev['confidence']:.2f}", 
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # Add vehicle count text
                cv2.putText(frame, f"Vehicles: {results['vehicle_count']}", 
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                
                yield results, frame
        
        finally:
            cap.release()
    
    @staticmethod
    def get_direction_from_movement(prev_box: Tuple[int, int, int, int], 
                                   curr_box: Tuple[int, int, int, int]) -> str:
        """
        Determine movement direction based on previous and current bounding boxes.
        
        Args:
            prev_box: Previous bounding box (x1, y1, x2, y2)
            curr_box: Current bounding box (x1, y1, x2, y2)
            
        Returns:
            Direction as string (north, south, east, west)
        """
        prev_center_x = (prev_box[0] + prev_box[2]) // 2
        prev_center_y = (prev_box[1] + prev_box[3]) // 2
        curr_center_x = (curr_box[0] + curr_box[2]) // 2
        curr_center_y = (curr_box[1] + curr_box[3]) // 2
        
        dx = curr_center_x - prev_center_x
        dy = curr_center_y - prev_center_y
        
        # Determine primary direction
        if abs(dx) > abs(dy):
            # Horizontal movement is dominant
            if dx > 0:
                return 'east'
            else:
                return 'west'
        else:
            # Vertical movement is dominant
            if dy > 0:
                return 'south'
            else:
                return 'north' 