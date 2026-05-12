from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import json
import uuid
from dataclasses import dataclass
from enum import Enum, auto
import asyncio

class PedestrianStatus(Enum):
    """Enumeration of pedestrian crossing statuses"""
    IDLE = auto()          # No pedestrians detected
    WAITING = auto()       # Pedestrians waiting to cross
    CROSSING = auto()      # Pedestrians actively crossing
    EMERGENCY = auto()     # Emergency situation detected
    MAINTENANCE = auto()   # System in maintenance mode


@dataclass
class PedestrianCrossing:
    """Data class for a pedestrian crossing"""
    id: str
    name: str
    location: Dict[str, float]  # latitude, longitude
    traffic_signal_id: str
    status: PedestrianStatus
    waiting_count: int
    crossing_count: int
    last_activated: Optional[datetime]
    last_updated: datetime
    accessibility_features: List[str]
    connected_sensors: List[str]


class PedestrianSafetySystem:
    """Smart pedestrian safety system for crossings and alerts"""
    
    def __init__(self):
        """Initialize the pedestrian safety system"""
        self.crossings = {}  # Store crossing info by ID
        self.alert_history = {}  # Store alert history by crossing ID
        self.active_alerts = set()  # Set of active alert IDs
        
        # Alert messages in different languages
        self.voice_messages = {
            'en': {
                'wait': "Please wait for the signal to cross",
                'cross': "It is safe to cross now",
                'caution': "Caution! Vehicle approaching",
                'emergency': "Warning! Emergency vehicle approaching",
                'countdown': "Time remaining to cross: {seconds} seconds"
            },
            'es': {
                'wait': "Por favor espere la señal para cruzar",
                'cross': "Es seguro cruzar ahora",
                'caution': "¡Precaución! Vehículo acercándose",
                'emergency': "¡Advertencia! Vehículo de emergencia acercándose",
                'countdown': "Tiempo restante para cruzar: {seconds} segundos"
            }
        }
        
        # Default crossing times (in seconds)
        self.default_crossing_times = {
            'standard': 20,
            'extended': 30,  # For accessibility needs
            'minimum': 10    # Minimum time allowed
        }
        
        # LED patterns for different states
        self.led_patterns = {
            'wait': {
                'color': 'red',
                'pattern': 'solid',
                'brightness': 100
            },
            'cross': {
                'color': 'green',
                'pattern': 'solid',
                'brightness': 100
            },
            'countdown': {
                'color': 'green',
                'pattern': 'flash',
                'flash_rate': 1,  # Hz
                'brightness': 100
            },
            'emergency': {
                'color': 'red',
                'pattern': 'flash',
                'flash_rate': 2,  # Hz
                'brightness': 100
            },
            'maintenance': {
                'color': 'amber',
                'pattern': 'flash',
                'flash_rate': 0.5,  # Hz
                'brightness': 70
            }
        }
    
    def register_crossing(self, name: str, location: Dict[str, float], 
                          traffic_signal_id: str, 
                          accessibility_features: Optional[List[str]] = None,
                          connected_sensors: Optional[List[str]] = None) -> str:
        """
        Register a new pedestrian crossing in the system.
        
        Args:
            name: Name/identifier of the crossing
            location: Dictionary with latitude and longitude
            traffic_signal_id: ID of the associated traffic signal
            accessibility_features: List of accessibility features
            connected_sensors: List of connected sensor IDs
        
        Returns:
            ID of the registered crossing
        """
        crossing_id = str(uuid.uuid4())
        
        self.crossings[crossing_id] = PedestrianCrossing(
            id=crossing_id,
            name=name,
            location=location,
            traffic_signal_id=traffic_signal_id,
            status=PedestrianStatus.IDLE,
            waiting_count=0,
            crossing_count=0,
            last_activated=None,
            last_updated=datetime.now(),
            accessibility_features=accessibility_features or [],
            connected_sensors=connected_sensors or []
        )
        
        self.alert_history[crossing_id] = []
        
        return crossing_id
    
    def update_crossing_status(self, crossing_id: str, 
                               status: PedestrianStatus,
                               waiting_count: Optional[int] = None,
                               crossing_count: Optional[int] = None) -> bool:
        """
        Update the status of a pedestrian crossing.
        
        Args:
            crossing_id: ID of the crossing to update
            status: New status
            waiting_count: Number of pedestrians waiting (if known)
            crossing_count: Number of pedestrians crossing (if known)
            
        Returns:
            True if update was successful, False otherwise
        """
        if crossing_id not in self.crossings:
            return False
        
        crossing = self.crossings[crossing_id]
        crossing.status = status
        crossing.last_updated = datetime.now()
        
        if waiting_count is not None:
            crossing.waiting_count = waiting_count
            
        if crossing_count is not None:
            crossing.crossing_count = crossing_count
            
        if status == PedestrianStatus.CROSSING:
            crossing.last_activated = datetime.now()
        
        return True
    
    def get_crossing_info(self, crossing_id: str) -> Optional[Dict]:
        """
        Get information about a pedestrian crossing.
        
        Args:
            crossing_id: ID of the crossing
            
        Returns:
            Dictionary with crossing information or None if not found
        """
        if crossing_id not in self.crossings:
            return None
        
        crossing = self.crossings[crossing_id]
        
        return {
            'id': crossing.id,
            'name': crossing.name,
            'location': crossing.location,
            'traffic_signal_id': crossing.traffic_signal_id,
            'status': crossing.status.name,
            'waiting_count': crossing.waiting_count,
            'crossing_count': crossing.crossing_count,
            'last_activated': crossing.last_activated.isoformat() if crossing.last_activated else None,
            'last_updated': crossing.last_updated.isoformat(),
            'accessibility_features': crossing.accessibility_features,
            'connected_sensors': crossing.connected_sensors
        }
    
    def get_all_crossings(self) -> List[Dict]:
        """
        Get information about all registered crossings.
        
        Returns:
            List of dictionaries with crossing information
        """
        return [self.get_crossing_info(crossing_id) for crossing_id in self.crossings]
    
    def request_crossing(self, crossing_id: str, accessibility_mode: bool = False) -> Dict:
        """
        Request pedestrian crossing activation.
        
        Args:
            crossing_id: ID of the crossing
            accessibility_mode: Whether accessibility features should be activated
            
        Returns:
            Dictionary with request status and information
        """
        if crossing_id not in self.crossings:
            return {
                'status': 'error',
                'message': 'Crossing not found',
                'crossing_id': crossing_id
            }
        
        crossing = self.crossings[crossing_id]
        
        # Update status to waiting
        crossing.status = PedestrianStatus.WAITING
        crossing.waiting_count += 1
        crossing.last_updated = datetime.now()
        
        # Determine crossing time
        crossing_time = self.default_crossing_times['extended'] if accessibility_mode else self.default_crossing_times['standard']
        
        return {
            'status': 'success',
            'message': 'Crossing request received',
            'crossing_id': crossing_id,
            'wait_message': self.voice_messages['en']['wait'],
            'led_pattern': self.led_patterns['wait'],
            'estimated_wait_time': 30,  # seconds, this would be calculated based on traffic signal timing
            'crossing_time': crossing_time,
            'accessibility_mode': accessibility_mode
        }
    
    def activate_crossing(self, crossing_id: str) -> Dict:
        """
        Activate pedestrian crossing signal.
        
        Args:
            crossing_id: ID of the crossing
            
        Returns:
            Dictionary with activation status and information
        """
        if crossing_id not in self.crossings:
            return {
                'status': 'error',
                'message': 'Crossing not found',
                'crossing_id': crossing_id
            }
        
        crossing = self.crossings[crossing_id]
        
        # Update status to crossing
        crossing.status = PedestrianStatus.CROSSING
        crossing.crossing_count = crossing.waiting_count
        crossing.waiting_count = 0
        crossing.last_activated = datetime.now()
        crossing.last_updated = datetime.now()
        
        # Determine if accessibility features are needed
        accessibility_mode = any(feature in ['blind', 'mobility', 'wheelchair'] 
                                for feature in crossing.accessibility_features)
        
        # Determine crossing time
        crossing_time = self.default_crossing_times['extended'] if accessibility_mode else self.default_crossing_times['standard']
        
        return {
            'status': 'success',
            'message': 'Crossing activated',
            'crossing_id': crossing_id,
            'cross_message': self.voice_messages['en']['cross'],
            'led_pattern': self.led_patterns['cross'],
            'crossing_time': crossing_time,
            'accessibility_mode': accessibility_mode,
            'activated_at': crossing.last_activated.isoformat()
        }
    
    def alert_emergency_vehicle(self, crossing_id: str, vehicle_info: Dict) -> Dict:
        """
        Issue alert for approaching emergency vehicle.
        
        Args:
            crossing_id: ID of the crossing
            vehicle_info: Information about the emergency vehicle
            
        Returns:
            Dictionary with alert status and information
        """
        if crossing_id not in self.crossings:
            return {
                'status': 'error',
                'message': 'Crossing not found',
                'crossing_id': crossing_id
            }
        
        crossing = self.crossings[crossing_id]
        
        # Update status to emergency
        crossing.status = PedestrianStatus.EMERGENCY
        crossing.last_updated = datetime.now()
        
        # Generate alert ID
        alert_id = str(uuid.uuid4())
        self.active_alerts.add(alert_id)
        
        # Record alert
        alert_info = {
            'id': alert_id,
            'type': 'emergency_vehicle',
            'crossing_id': crossing_id,
            'vehicle_info': vehicle_info,
            'timestamp': datetime.now().isoformat(),
            'status': 'active'
        }
        
        self.alert_history[crossing_id].append(alert_info)
        
        return {
            'status': 'success',
            'message': 'Emergency alert issued',
            'crossing_id': crossing_id,
            'alert_id': alert_id,
            'alert_message': self.voice_messages['en']['emergency'],
            'led_pattern': self.led_patterns['emergency'],
            'emergency_vehicle': vehicle_info
        }
    
    async def start_countdown(self, crossing_id: str, seconds: int):
        """
        Start countdown timer for pedestrian crossing.
        
        Args:
            crossing_id: ID of the crossing
            seconds: Countdown duration in seconds
            
        Returns:
            Async generator yielding countdown updates
        """
        if crossing_id not in self.crossings:
            yield {
                'status': 'error',
                'message': 'Crossing not found',
                'crossing_id': crossing_id
            }
            return
        
        for remaining in range(seconds, 0, -1):
            # Update LED pattern if less than 5 seconds remaining
            led_pattern = self.led_patterns['countdown'] if remaining <= 5 else self.led_patterns['cross']
            
            yield {
                'status': 'countdown',
                'crossing_id': crossing_id,
                'seconds_remaining': remaining,
                'message': self.voice_messages['en']['countdown'].format(seconds=remaining),
                'led_pattern': led_pattern
            }
            
            await asyncio.sleep(1)
        
        # Update crossing status back to idle
        crossing = self.crossings[crossing_id]
        crossing.status = PedestrianStatus.IDLE
        crossing.crossing_count = 0
        crossing.last_updated = datetime.now()
        
        yield {
            'status': 'complete',
            'crossing_id': crossing_id,
            'message': 'Countdown complete',
            'led_pattern': self.led_patterns['wait']
        }
    
    def get_alert_history(self, crossing_id: str, limit: int = 10) -> List[Dict]:
        """
        Get alert history for a pedestrian crossing.
        
        Args:
            crossing_id: ID of the crossing
            limit: Maximum number of alerts to return
            
        Returns:
            List of alert information dictionaries
        """
        if crossing_id not in self.alert_history:
            return []
        
        # Sort alerts by timestamp (most recent first) and limit
        alerts = sorted(
            self.alert_history[crossing_id],
            key=lambda a: a['timestamp'],
            reverse=True
        )[:limit]
        
        return alerts
    
    def clear_alert(self, alert_id: str) -> bool:
        """
        Clear an active alert.
        
        Args:
            alert_id: ID of the alert to clear
            
        Returns:
            True if alert was cleared, False otherwise
        """
        if alert_id not in self.active_alerts:
            return False
        
        self.active_alerts.remove(alert_id)
        
        # Update alert status in history
        for crossing_id, alerts in self.alert_history.items():
            for alert in alerts:
                if alert['id'] == alert_id:
                    alert['status'] = 'cleared'
        
        return True
    
    def get_voice_message(self, message_key: str, language: str = 'en', **kwargs) -> str:
        """
        Get a voice message in the specified language.
        
        Args:
            message_key: Key of the message
            language: Language code
            **kwargs: Format parameters for the message
            
        Returns:
            Voice message string
        """
        if language not in self.voice_messages:
            language = 'en'  # Fallback to English
            
        if message_key not in self.voice_messages[language]:
            return f"Message not found: {message_key}"
        
        message = self.voice_messages[language][message_key]
        
        # Format message if kwargs provided
        if kwargs:
            try:
                message = message.format(**kwargs)
            except KeyError as e:
                return f"Error formatting message: {e}"
        
        return message 