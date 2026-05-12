import requests
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass

@dataclass
class AirQualityReading:
    """Data class for air quality readings"""
    timestamp: datetime
    aqi: float  # Air Quality Index
    pm25: float  # PM2.5 concentration (μg/m³)
    pm10: float  # PM10 concentration (μg/m³)
    no2: float  # Nitrogen Dioxide (ppb)
    o3: float  # Ozone (ppb)
    co: float  # Carbon Monoxide (ppm)
    so2: float  # Sulfur Dioxide (ppb)
    temperature: float  # Temperature (°C)
    humidity: float  # Humidity (%)
    latitude: float  # Latitude of reading
    longitude: float  # Longitude of reading
    source: str  # Data source (sensor ID or API)

class EnvironmentalMonitor:
    """Environmental monitoring system for air quality tracking"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the environmental monitoring system.
        
        Args:
            api_key: Optional API key for external air quality data services
        """
        self.api_key = api_key
        self.readings = {}  # Store readings by location ID
        self.thresholds = {
            'aqi': {
                'good': 50,
                'moderate': 100,
                'unhealthy_sensitive': 150,
                'unhealthy': 200,
                'very_unhealthy': 300,
                'hazardous': 500
            },
            'pm25': {
                'good': 12,
                'moderate': 35.4,
                'unhealthy_sensitive': 55.4,
                'unhealthy': 150.4,
                'very_unhealthy': 250.4,
                'hazardous': 500
            }
        }
    
    def add_reading(self, location_id: str, reading: AirQualityReading):
        """
        Add a new air quality reading for a location.
        
        Args:
            location_id: Unique identifier for the location
            reading: Air quality reading data
        """
        if location_id not in self.readings:
            self.readings[location_id] = []
        
        self.readings[location_id].append(reading)
        
        # Keep only readings from last 24 hours
        cutoff_time = datetime.now() - timedelta(hours=24)
        self.readings[location_id] = [
            r for r in self.readings[location_id] if r.timestamp > cutoff_time
        ]
    
    def get_latest_reading(self, location_id: str) -> Optional[AirQualityReading]:
        """
        Get the latest air quality reading for a location.
        
        Args:
            location_id: Location identifier
            
        Returns:
            Latest air quality reading or None if not available
        """
        if location_id not in self.readings or not self.readings[location_id]:
            return None
        
        return max(self.readings[location_id], key=lambda r: r.timestamp)
    
    def get_average_reading(self, location_id: str, hours: int = 1) -> Optional[AirQualityReading]:
        """
        Get the average air quality reading over a time period.
        
        Args:
            location_id: Location identifier
            hours: Number of hours to average over
            
        Returns:
            Average air quality reading or None if not available
        """
        if location_id not in self.readings or not self.readings[location_id]:
            return None
        
        # Filter readings by time
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_readings = [
            r for r in self.readings[location_id] if r.timestamp > cutoff_time
        ]
        
        if not recent_readings:
            return None
        
        # Calculate averages
        avg_aqi = sum(r.aqi for r in recent_readings) / len(recent_readings)
        avg_pm25 = sum(r.pm25 for r in recent_readings) / len(recent_readings)
        avg_pm10 = sum(r.pm10 for r in recent_readings) / len(recent_readings)
        avg_no2 = sum(r.no2 for r in recent_readings) / len(recent_readings)
        avg_o3 = sum(r.o3 for r in recent_readings) / len(recent_readings)
        avg_co = sum(r.co for r in recent_readings) / len(recent_readings)
        avg_so2 = sum(r.so2 for r in recent_readings) / len(recent_readings)
        avg_temp = sum(r.temperature for r in recent_readings) / len(recent_readings)
        avg_humidity = sum(r.humidity for r in recent_readings) / len(recent_readings)
        
        # Use the latest location
        latest = max(recent_readings, key=lambda r: r.timestamp)
        
        return AirQualityReading(
            timestamp=datetime.now(),
            aqi=avg_aqi,
            pm25=avg_pm25,
            pm10=avg_pm10,
            no2=avg_no2,
            o3=avg_o3,
            co=avg_co,
            so2=avg_so2,
            temperature=avg_temp,
            humidity=avg_humidity,
            latitude=latest.latitude,
            longitude=latest.longitude,
            source=f"average_{hours}h"
        )
    
    def get_aqi_level(self, aqi: float) -> str:
        """
        Get the AQI level description based on the AQI value.
        
        Args:
            aqi: Air Quality Index value
            
        Returns:
            AQI level description
        """
        if aqi <= self.thresholds['aqi']['good']:
            return 'good'
        elif aqi <= self.thresholds['aqi']['moderate']:
            return 'moderate'
        elif aqi <= self.thresholds['aqi']['unhealthy_sensitive']:
            return 'unhealthy_for_sensitive_groups'
        elif aqi <= self.thresholds['aqi']['unhealthy']:
            return 'unhealthy'
        elif aqi <= self.thresholds['aqi']['very_unhealthy']:
            return 'very_unhealthy'
        else:
            return 'hazardous'
    
    def get_traffic_recommendation(self, location_id: str) -> Dict:
        """
        Get traffic flow recommendations based on air quality.
        
        Args:
            location_id: Location identifier
            
        Returns:
            Dictionary with traffic recommendations
        """
        reading = self.get_latest_reading(location_id)
        if not reading:
            return {
                'status': 'unknown',
                'message': 'No air quality data available',
                'recommended_actions': []
            }
        
        aqi_level = self.get_aqi_level(reading.aqi)
        actions = []
        flow_adjustment = 0  # -10 to +10, negative means reduce traffic
        
        if aqi_level == 'good':
            status = 'normal'
            message = 'Air quality is good. No traffic adjustments needed.'
        
        elif aqi_level == 'moderate':
            status = 'normal'
            message = 'Air quality is moderate. Monitoring situation.'
            actions.append('Monitor air quality trends')
        
        elif aqi_level == 'unhealthy_for_sensitive_groups':
            status = 'caution'
            message = 'Air quality is unhealthy for sensitive groups. Consider traffic reduction.'
            actions.append('Advise sensitive groups to avoid high-traffic areas')
            actions.append('Optimize traffic flow to reduce congestion')
            flow_adjustment = -2
        
        elif aqi_level == 'unhealthy':
            status = 'warning'
            message = 'Air quality is unhealthy. Implement traffic reduction measures.'
            actions.append('Reduce vehicle density in affected areas')
            actions.append('Suggest alternative routes to reduce congestion')
            actions.append('Consider temporary restrictions on high-emission vehicles')
            flow_adjustment = -5
        
        elif aqi_level == 'very_unhealthy':
            status = 'alert'
            message = 'Air quality is very unhealthy. Significant traffic reduction needed.'
            actions.append('Implement congestion charging')
            actions.append('Activate emergency traffic management protocols')
            actions.append('Discourage non-essential travel in affected areas')
            flow_adjustment = -8
        
        else:  # hazardous
            status = 'emergency'
            message = 'Air quality is hazardous. Severe traffic restrictions recommended.'
            actions.append('Restrict non-essential traffic in affected areas')
            actions.append('Implement emergency vehicle-only zones')
            actions.append('Activate public health emergency protocols')
            flow_adjustment = -10
        
        # Adjust for other factors
        # High humidity and temperature can worsen pollution effects
        if reading.humidity > 80 and reading.temperature > 30:
            message += ' High humidity and temperature may worsen effects.'
            flow_adjustment -= 1
        
        # High PM2.5 is especially concerning
        if reading.pm25 > self.thresholds['pm25']['unhealthy']:
            actions.append('Monitor PM2.5 levels closely')
            flow_adjustment -= 1
        
        return {
            'status': status,
            'message': message,
            'aqi_level': aqi_level,
            'aqi_value': reading.aqi,
            'timestamp': reading.timestamp.isoformat(),
            'location': {
                'latitude': reading.latitude,
                'longitude': reading.longitude
            },
            'recommended_actions': actions,
            'flow_adjustment': flow_adjustment,
            'pollutants': {
                'pm25': reading.pm25,
                'pm10': reading.pm10,
                'no2': reading.no2,
                'o3': reading.o3,
                'co': reading.co,
                'so2': reading.so2
            }
        }
    
    def fetch_external_air_quality(self, latitude: float, longitude: float) -> Optional[AirQualityReading]:
        """
        Fetch air quality data from external API.
        
        Args:
            latitude: Location latitude
            longitude: Location longitude
            
        Returns:
            Air quality reading or None if unavailable
        """
        if not self.api_key:
            print("API key not configured for external air quality data")
            return None
        
        try:
            # Example using a hypothetical air quality API
            # Replace with actual API in production
            url = f"https://api.example.com/airquality?lat={latitude}&lon={longitude}&key={self.api_key}"
            
            response = requests.get(url, timeout=10)
            if response.status_code != 200:
                print(f"Error fetching air quality data: {response.status_code}")
                return None
            
            data = response.json()
            
            # Parse response data
            # This is a placeholder - adapt to actual API response format
            reading = AirQualityReading(
                timestamp=datetime.now(),
                aqi=data.get('aqi', 0),
                pm25=data.get('pm25', 0),
                pm10=data.get('pm10', 0),
                no2=data.get('no2', 0),
                o3=data.get('o3', 0),
                co=data.get('co', 0),
                so2=data.get('so2', 0),
                temperature=data.get('temperature', 0),
                humidity=data.get('humidity', 0),
                latitude=latitude,
                longitude=longitude,
                source="external_api"
            )
            
            return reading
            
        except Exception as e:
            print(f"Error fetching external air quality data: {e}")
            return None
    
    def simulate_reading(self, latitude: float, longitude: float, 
                         base_aqi: float = 50.0, variance: float = 20.0) -> AirQualityReading:
        """
        Generate a simulated air quality reading for testing.
        
        Args:
            latitude: Location latitude
            longitude: Location longitude
            base_aqi: Base AQI value
            variance: Maximum random variance to add/subtract
            
        Returns:
            Simulated air quality reading
        """
        # Add some random variation
        aqi = max(0, base_aqi + (np.random.random() * 2 - 1) * variance)
        
        # Scale other values based on AQI
        scale_factor = aqi / 100.0
        
        return AirQualityReading(
            timestamp=datetime.now(),
            aqi=aqi,
            pm25=25.0 * scale_factor,
            pm10=50.0 * scale_factor,
            no2=40.0 * scale_factor,
            o3=30.0 * scale_factor,
            co=1.0 * scale_factor,
            so2=20.0 * scale_factor,
            temperature=25.0 + (np.random.random() * 10 - 5),
            humidity=60.0 + (np.random.random() * 30 - 15),
            latitude=latitude,
            longitude=longitude,
            source="simulation"
        ) 