import numpy as np
import pickle
import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import joblib
from sklearn.ensemble import RandomForestRegressor
from collections import deque

class TrafficPredictionModel:
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the traffic prediction model.
        
        Args:
            model_path: Path to a pre-trained model file if available
        """
        self.model = None
        self.history = {}  # Store historical data for each intersection
        self.feature_columns = [
            'hour', 'day_of_week', 'is_weekend', 'is_holiday', 
            'weather_condition', 'previous_density',
            'vehicle_count_15min', 'vehicle_count_30min', 'vehicle_count_60min'
        ]
        
        if model_path and os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
                print(f"Loaded model from {model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                self.initialize_model()
        else:
            self.initialize_model()
    
    def initialize_model(self):
        """Initialize a new model if no pre-trained model is available"""
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        print("Initialized new traffic prediction model")
    
    def prepare_features(self, intersection_id: str, current_data: Dict) -> np.ndarray:
        """
        Prepare feature vector for prediction.
        
        Args:
            intersection_id: ID of the intersection
            current_data: Current traffic data including vehicle count, weather, etc.
            
        Returns:
            Feature vector as numpy array
        """
        # Initialize intersection history if not exists
        if intersection_id not in self.history:
            self.history[intersection_id] = {
                'vehicle_counts': deque(maxlen=60),  # Store last 60 minutes
                'densities': deque(maxlen=10)        # Store last 10 density values
            }
        
        # Extract datetime
        now = datetime.now()
        
        # Extract or default values
        hour = now.hour
        day_of_week = now.weekday()
        is_weekend = 1 if day_of_week >= 5 else 0
        is_holiday = current_data.get('is_holiday', 0)
        weather_condition = current_data.get('weather_condition', 0)  # 0: clear, 1: rain, 2: snow
        
        # Update history
        self.history[intersection_id]['vehicle_counts'].append(current_data.get('vehicle_count', 0))
        
        # Calculate historical metrics
        vehicle_counts = list(self.history[intersection_id]['vehicle_counts'])
        vehicle_count_15min = sum(vehicle_counts[-15:]) if len(vehicle_counts) >= 15 else sum(vehicle_counts)
        vehicle_count_30min = sum(vehicle_counts[-30:]) if len(vehicle_counts) >= 30 else sum(vehicle_counts)
        vehicle_count_60min = sum(vehicle_counts) if len(vehicle_counts) >= 60 else sum(vehicle_counts)
        
        # Get previous density
        densities = list(self.history[intersection_id]['densities'])
        previous_density = densities[-1] if densities else 0.5  # Default to medium density
        
        # Create feature vector
        features = [
            hour, day_of_week, is_weekend, is_holiday, weather_condition,
            previous_density, vehicle_count_15min, vehicle_count_30min, vehicle_count_60min
        ]
        
        return np.array(features).reshape(1, -1)
    
    def predict_traffic_density(self, intersection_id: str, current_data: Dict) -> float:
        """
        Predict traffic density for an intersection.
        
        Args:
            intersection_id: ID of the intersection
            current_data: Current traffic data
            
        Returns:
            Predicted traffic density (0-1 scale)
        """
        features = self.prepare_features(intersection_id, current_data)
        
        if not hasattr(self.model, 'predict'):
            # Model not trained yet, return heuristic estimate
            return current_data.get('vehicle_count', 0) / 100  # Simple scaling
        
        prediction = self.model.predict(features)[0]
        
        # Ensure prediction is between 0 and 1
        prediction = max(0, min(1, prediction))
        
        # Update history with new prediction
        if intersection_id in self.history:
            self.history[intersection_id]['densities'].append(prediction)
        
        return prediction
    
    def train(self, training_data: List[Dict]):
        """
        Train the model with historical data.
        
        Args:
            training_data: List of dictionaries with historical traffic data
        """
        if not training_data:
            print("No training data provided")
            return
        
        X = []
        y = []
        
        for data_point in training_data:
            features = []
            for column in self.feature_columns:
                if column in data_point:
                    features.append(data_point[column])
                else:
                    features.append(0)  # Default value if missing
            
            X.append(features)
            y.append(data_point.get('traffic_density', 0.5))
        
        X = np.array(X)
        y = np.array(y)
        
        self.model.fit(X, y)
        print(f"Model trained on {len(training_data)} samples")
    
    def save_model(self, path: str):
        """Save the model to disk"""
        try:
            joblib.dump(self.model, path)
            print(f"Model saved to {path}")
        except Exception as e:
            print(f"Error saving model: {e}")


class AdaptiveSignalController:
    def __init__(self, prediction_model: TrafficPredictionModel):
        """
        Initialize the adaptive signal controller.
        
        Args:
            prediction_model: The traffic prediction model
        """
        self.prediction_model = prediction_model
        self.intersections = {}
        
        # Min and max durations for each phase (in seconds)
        self.min_phase_duration = 10
        self.max_phase_duration = 120
        
        # Default phase durations (in seconds)
        self.default_phase_durations = {
            'north_south': 30,
            'east_west': 30,
            'left_turn': 15,
            'pedestrian': 20
        }
    
    def optimize_timing(self, signal_id: str, current_status: str, vehicle_count: int, current_timing: Dict[str, int]) -> Dict[str, int]:
        """
        Optimize traffic signal timing based on current traffic conditions.
        This is an alias method for backward compatibility.
        
        Args:
            signal_id: ID of the traffic signal
            current_status: Current status of the signal (red, yellow, green)
            vehicle_count: Number of vehicles detected at this signal
            current_timing: Current timing for different phases
            
        Returns:
            Updated timing for different phases
        """
        return self.optimize_signal(signal_id, current_status, vehicle_count, current_timing)
    
    def optimize_signal(self, signal_id: str, current_status: str, vehicle_count: int, current_timing: Dict[str, int]) -> Dict[str, int]:
        """
        Optimize traffic signal timing based on current traffic conditions.
        
        Args:
            signal_id: ID of the traffic signal
            current_status: Current status of the signal (red, yellow, green)
            vehicle_count: Number of vehicles detected at this signal
            current_timing: Current timing for different phases
            
        Returns:
            Updated timing for different phases
        """
        # If not enough vehicles, maintain current timing
        if vehicle_count < 5:
            return current_timing.copy()
            
        # Retrieve the intersection this signal belongs to
        intersection_id = None
        for int_id, phases in self.intersections.items():
            if signal_id in phases:
                intersection_id = int_id
                break
                
        # Get traffic density from the prediction model if possible
        density = 0.5  # Default medium density
        if intersection_id and self.prediction_model:
            try:
                # Basic data to send to the model
                current_data = {
                    'vehicle_count': vehicle_count,
                    'time_of_day': datetime.now().hour,
                    'day_of_week': datetime.now().weekday(),
                    'signals': {signal_id: current_status}
                }
                
                density = self.prediction_model.predict_traffic_density(
                    intersection_id=intersection_id,
                    current_data=current_data
                )
            except Exception:
                # If prediction fails, use a simple heuristic
                density = min(1.0, vehicle_count / 50.0)  # 50+ vehicles is high density
        else:
            # Simple heuristic if we don't have an intersection or model
            density = min(1.0, vehicle_count / 50.0)
        
        # Start with a copy of current timing
        new_timing = current_timing.copy()
        
        # Adjust the timing based on the density
        for phase, duration in new_timing.items():
            if phase == 'north_south':
                # Increase north-south time during rush hours
                current_hour = datetime.now().hour
                is_rush_hour = (7 <= current_hour <= 9) or (16 <= current_hour <= 18)
                
                if is_rush_hour:
                    duration_factor = 1.2
                else:
                    duration_factor = 0.9
                    
                new_duration = int(duration * (0.7 + density * 0.6) * duration_factor)
                new_timing[phase] = max(self.min_phase_duration, min(self.max_phase_duration, new_duration))
            
            elif phase == 'east_west':
                # Similar adjustment for east-west
                current_hour = datetime.now().hour
                is_rush_hour = (7 <= current_hour <= 9) or (16 <= current_hour <= 18)
                
                if is_rush_hour:
                    duration_factor = 1.1
                else:
                    duration_factor = 0.95
                    
                new_duration = int(duration * (0.8 + density * 0.4) * duration_factor)
                new_timing[phase] = max(self.min_phase_duration, min(self.max_phase_duration, new_duration))
            
            elif phase == 'left_turn':
                # Left turns are generally fixed but can be adjusted slightly
                new_duration = int(duration * (0.9 + density * 0.2))
                new_timing[phase] = max(self.min_phase_duration, min(30, new_duration))  # Cap at 30s
                
            elif phase == 'pedestrian':
                # Pedestrian times are generally fixed for safety
                new_timing[phase] = max(20, duration)  # Minimum 20s for safety
        
        return new_timing
    
    def register_intersection(self, intersection_id: str, phases: List[str]):
        """
        Register a new intersection.
        
        Args:
            intersection_id: Unique ID for the intersection
            phases: List of traffic phases at this intersection
        """
        self.intersections[intersection_id] = {
            'phases': phases,
            'current_phase': 0,
            'phase_durations': {phase: self.default_phase_durations.get(phase, 30) for phase in phases},
            'emergency_mode': False,
            'emergency_direction': None,
            'last_optimization': datetime.now()
        }
    
    def update_phase_duration(self, intersection_id: str, phase: str, density: float) -> int:
        """
        Calculate optimal phase duration based on traffic density.
        
        Args:
            intersection_id: ID of the intersection
            phase: Traffic phase name
            density: Traffic density (0-1)
            
        Returns:
            Adjusted phase duration in seconds
        """
        if intersection_id not in self.intersections:
            return self.default_phase_durations.get(phase, 30)
        
        # Get default duration for this phase
        default_duration = self.default_phase_durations.get(phase, 30)
        
        # Scale duration based on density
        # Higher density = longer green time (up to a maximum)
        scale_factor = 1 + (density * 2)  # Scale from 1x to 3x
        adjusted_duration = int(default_duration * scale_factor)
        
        # Ensure duration is within bounds
        adjusted_duration = max(self.min_phase_duration, min(self.max_phase_duration, adjusted_duration))
        
        return adjusted_duration
    
    def calculate_optimal_timing(self, intersection_id: str, traffic_data: Dict) -> Dict[str, int]:
        """
        Calculate optimal signal timing for all phases at an intersection.
        
        Args:
            intersection_id: ID of the intersection
            traffic_data: Current traffic data for the intersection
            
        Returns:
            Dictionary of phase names and their optimized durations
        """
        if intersection_id not in self.intersections:
            return self.default_phase_durations
        
        # Check if in emergency mode
        if self.intersections[intersection_id]['emergency_mode']:
            # Return emergency timing
            emergency_direction = self.intersections[intersection_id]['emergency_direction']
            emergency_timings = {phase: self.min_phase_duration for phase in self.intersections[intersection_id]['phases']}
            
            # Give priority to the emergency direction
            if emergency_direction:
                emergency_timings[emergency_direction] = self.max_phase_duration
            
            return emergency_timings
        
        # Predict traffic density for each phase
        phase_densities = {}
        for phase in self.intersections[intersection_id]['phases']:
            # Get relevant traffic data for this phase
            phase_data = traffic_data.get(phase, {})
            # Augment with intersection-wide data
            phase_data.update({
                k: v for k, v in traffic_data.items() 
                if k not in self.intersections[intersection_id]['phases']
            })
            
            # Predict density
            density = self.prediction_model.predict_traffic_density(
                f"{intersection_id}_{phase}", phase_data
            )
            phase_densities[phase] = density
        
        # Calculate optimal durations
        optimal_timings = {}
        for phase, density in phase_densities.items():
            optimal_timings[phase] = self.update_phase_duration(
                intersection_id, phase, density
            )
        
        # Update last optimization timestamp
        self.intersections[intersection_id]['last_optimization'] = datetime.now()
        
        return optimal_timings
    
    def set_emergency_mode(self, intersection_id: str, enabled: bool, direction: Optional[str] = None):
        """
        Enable or disable emergency mode for an intersection.
        
        Args:
            intersection_id: ID of the intersection
            enabled: Whether to enable emergency mode
            direction: Direction of emergency vehicle approach
        """
        if intersection_id not in self.intersections:
            return
        
        self.intersections[intersection_id]['emergency_mode'] = enabled
        self.intersections[intersection_id]['emergency_direction'] = direction if enabled else None
        
        print(f"Emergency mode {'enabled' if enabled else 'disabled'} for intersection {intersection_id}") 