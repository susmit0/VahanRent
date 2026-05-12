"""Smart Traffic Control System Model Components"""

# Import main modules
from .traffic_prediction import TrafficPredictionModel, AdaptiveSignalController
from .vehicle_detection import VehicleDetector
from .environmental_monitoring import EnvironmentalMonitor, AirQualityReading
from .pedestrian_safety import PedestrianSafetySystem, PedestrianStatus
from .congestion_prediction import CongestionPredictionSystem, TrafficSegment
from .computer_vision import TrafficVisionSystem
from .lstm_model import LSTMTrafficPredictor, lstm_predictor

# Initialize global instances
traffic_prediction_model = TrafficPredictionModel()
adaptive_signal_controller = AdaptiveSignalController(traffic_prediction_model)
vehicle_detector = VehicleDetector()
environmental_monitor = EnvironmentalMonitor()
pedestrian_safety_system = PedestrianSafetySystem()
congestion_prediction_system = CongestionPredictionSystem()
traffic_vision_system = TrafficVisionSystem()

# Make these accessible from the models package
__all__ = [
    'TrafficPredictionModel',
    'AdaptiveSignalController',
    'VehicleDetector',
    'EnvironmentalMonitor',
    'AirQualityReading',
    'PedestrianSafetySystem',
    'PedestrianStatus',
    'CongestionPredictionSystem',
    'TrafficSegment',
    'TrafficVisionSystem',
    'LSTMTrafficPredictor',
    'traffic_prediction_model',
    'adaptive_signal_controller',
    'vehicle_detector',
    'environmental_monitor',
    'pedestrian_safety_system',
    'congestion_prediction_system',
    'traffic_vision_system',
    'lstm_predictor',
]