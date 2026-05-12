"""Real-time tracking and simulation module for Smart Traffic Control System"""

import asyncio
import json
import random
from typing import Dict, List, Tuple, Optional, Callable, Any
from datetime import datetime, timedelta
import math

# Store active tracking sessions
active_tracking_sessions = {}

async def start_location_tracking(vehicle_id: str, websocket):
    """
    Start real-time location tracking for a vehicle through WebSocket.
    
    Args:
        vehicle_id: ID of the emergency vehicle to track
        websocket: WebSocket connection
    """
    try:
        await websocket.accept()
        
        # Get initial location (in a real system, this would be from a database or GPS)
        # For demo purposes, we'll use a simulated location
        latitude = 19.0760  # Mumbai coordinates
        longitude = 72.8777
        
        # Send initial location
        await websocket.send_json({
            "type": "location_update",
            "vehicle_id": vehicle_id,
            "location": {
                "latitude": latitude,
                "longitude": longitude,
                "street_name": "Marine Drive",
                "city": "Mumbai",
                "timestamp": datetime.now().isoformat()
            }
        })
        
        # Keep connection open and simulate movement
        while True:
            # Wait a bit before sending the next update
            await asyncio.sleep(3)
            
            # Simulate movement (small random changes in location)
            latitude += random.uniform(-0.0005, 0.0005)
            longitude += random.uniform(-0.0005, 0.0005)
            
            # Send location update
            await websocket.send_json({
                "type": "location_update",
                "vehicle_id": vehicle_id,
                "location": {
                    "latitude": latitude,
                    "longitude": longitude,
                    "street_name": "Marine Drive",
                    "city": "Mumbai",
                    "timestamp": datetime.now().isoformat()
                }
            })
            
    except Exception as e:
        print(f"Error in WebSocket connection: {e}")
        try:
            await websocket.close()
        except:
            pass

async def stop_location_tracking(vehicle_id: str):
    """
    Stop tracking location for a specific vehicle.
    
    Args:
        vehicle_id: ID of the vehicle to stop tracking
    """
    if vehicle_id in active_tracking_sessions:
        active_tracking_sessions[vehicle_id]["active"] = False
        del active_tracking_sessions[vehicle_id]
        print(f"Stopped location tracking for vehicle {vehicle_id}")
        return {"status": "tracking_stopped", "vehicle_id": vehicle_id}
    else:
        return {"status": "error", "message": f"No active tracking for vehicle {vehicle_id}"}

async def update_location(vehicle_id: str, latitude: float, longitude: float, 
                         street_name: str, city: str):
    """
    Update the location of a vehicle and trigger callbacks.
    
    Args:
        vehicle_id: ID of the vehicle
        latitude: Current latitude
        longitude: Current longitude
        street_name: Current street name
        city: Current city
    """
    if vehicle_id in active_tracking_sessions and active_tracking_sessions[vehicle_id]["active"]:
        session = active_tracking_sessions[vehicle_id]
        
        # Create location update
        location_update = {
            "latitude": latitude,
            "longitude": longitude,
            "street_name": street_name,
            "city": city,
            "timestamp": datetime.now()
        }
        
        # Call the callback with the location update
        if session["callback"]:
            await session["callback"](vehicle_id, location_update)
        
        # Update last update time
        session["last_update"] = datetime.now()
        
        return {"status": "location_updated", "vehicle_id": vehicle_id}
    else:
        return {"status": "error", "message": f"No active tracking for vehicle {vehicle_id}"}

async def simulate_vehicle_movement(vehicle_id: str, start_location: Dict[str, Any], end_location: Dict[str, Any]):
    """
    Simulate vehicle movement between two points for demonstration purposes.
    
    Args:
        vehicle_id: ID of the emergency vehicle
        start_location: Starting location data
        end_location: Ending location data
    """
    # Number of waypoints to generate
    num_points = 20
    
    # Extract coordinates
    start_lat = start_location['latitude']
    start_lng = start_location['longitude']
    end_lat = end_location['latitude']
    end_lng = end_location['longitude']
    
    # Generate waypoints along the path
    for i in range(num_points):
        # Interpolate position
        progress = i / (num_points - 1)
        current_lat = start_lat + (end_lat - start_lat) * progress
        current_lng = start_lng + (end_lng - start_lng) * progress
        
        # Add some randomness to make it more realistic
        current_lat += random.uniform(-0.0002, 0.0002)
        current_lng += random.uniform(-0.0002, 0.0002)
        
        # In a real implementation, this would update the vehicle's position in the database
        # For demo purposes, we'll just print it
        print(f"Vehicle {vehicle_id} at position: {current_lat}, {current_lng}")
        
        # Wait before next update
        await asyncio.sleep(2)
    
    print(f"Vehicle {vehicle_id} reached destination")

async def generate_traffic_simulation(intersection_id: str) -> List[Dict[str, Any]]:
    """
    Generate simulated traffic data for an intersection.
    
    Args:
        intersection_id: ID of the intersection
        
    Returns:
        List of simulated vehicle data
    """
    # Number of vehicles to simulate
    vehicle_count = random.randint(10, 50)
    
    # Possible vehicle types
    vehicle_types = ["car", "truck", "motorcycle", "bus"]
    
    # Possible directions
    directions = ["north", "south", "east", "west"]
    
    # Generate vehicles
    vehicles = []
    for i in range(vehicle_count):
        vehicle_type = random.choice(vehicle_types)
        direction = random.choice(directions)
        
        # Random speed between 0 and 60 km/h
        speed = random.uniform(0, 60)
        
        vehicles.append({
            "id": f"sim-{i}",
            "type": vehicle_type,
            "direction": direction,
            "speed": speed,
            "timestamp": datetime.now().isoformat()
        })
    
    return vehicles

def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate distance between two geographic coordinates in meters using Haversine formula.
    
    Args:
        lat1: Latitude of first point
        lon1: Longitude of first point  
        lat2: Latitude of second point
        lon2: Longitude of second point
        
    Returns:
        Distance in meters
    """
    # Earth radius in meters
    R = 6371000
    
    # Convert degrees to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    
    # Differences
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    # Haversine formula
    a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    distance = R * c
    
    return distance 