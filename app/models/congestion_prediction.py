import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import json
from collections import defaultdict
import uuid
from scipy.spatial import distance
from dataclasses import dataclass
import random
import heapq


@dataclass
class TrafficSegment:
    """Data class for a traffic segment (road section)"""
    id: str
    name: str
    start_point: Tuple[float, float]  # lat, lng
    end_point: Tuple[float, float]  # lat, lng
    length: float  # in meters
    lanes: int
    speed_limit: float  # in km/h
    current_speed: float  # in km/h
    vehicle_count: int
    congestion_level: float  # 0-1 scale
    last_updated: datetime
    segment_type: str  # highway, arterial, local, etc.


class CongestionPredictionSystem:
    """System for predicting traffic congestion and suggesting alternate routes"""
    
    def __init__(self):
        """Initialize the congestion prediction system"""
        self.road_segments = {}  # Store road segments by ID
        self.historical_data = defaultdict(list)  # Historical data by segment ID
        self.traffic_patterns = {}  # Pre-computed traffic patterns by time and day
        self.congestion_thresholds = {
            'light': 0.3,
            'moderate': 0.6,
            'heavy': 0.8
        }
        
        # Storage for predicted congestion
        self.current_predictions = {}  # Current predictions by segment ID
        self.prediction_history = defaultdict(list)  # History of predictions
        
        # Graph representation of the road network
        self.road_graph = defaultdict(list)  # Adjacency list: segment_id -> [(segment_id, cost), ...]
        
        # Route cache to avoid recalculating common routes
        self.route_cache = {}  # (start, end) -> route
        
        # Time windows for predictions
        self.prediction_windows = [15, 30, 60]  # minutes ahead
    
    def register_segment(self, name: str, start_point: Tuple[float, float], 
                         end_point: Tuple[float, float], length: float, 
                         lanes: int, speed_limit: float, segment_type: str) -> str:
        """
        Register a new road segment in the system.
        
        Args:
            name: Name/identifier of the segment (e.g., "Main St Section 1")
            start_point: Starting coordinates (latitude, longitude)
            end_point: Ending coordinates (latitude, longitude)
            length: Length of the segment in meters
            lanes: Number of lanes
            speed_limit: Speed limit in km/h
            segment_type: Type of road (highway, arterial, local, etc.)
            
        Returns:
            ID of the registered segment
        """
        segment_id = str(uuid.uuid4())
        
        # Initialize with default values
        self.road_segments[segment_id] = TrafficSegment(
            id=segment_id,
            name=name,
            start_point=start_point,
            end_point=end_point,
            length=length,
            lanes=lanes,
            speed_limit=speed_limit,
            current_speed=speed_limit,  # Initialize with speed limit
            vehicle_count=0,
            congestion_level=0.0,
            last_updated=datetime.now(),
            segment_type=segment_type
        )
        
        return segment_id
    
    def add_segment_connection(self, segment_id: str, connected_segment_id: str, 
                              cost: Optional[float] = None) -> bool:
        """
        Add a connection between two road segments in the graph.
        
        Args:
            segment_id: ID of the first segment
            connected_segment_id: ID of the segment it connects to
            cost: Optional custom cost for this connection (if None, calculated from segment properties)
            
        Returns:
            True if connection was added successfully, False otherwise
        """
        if segment_id not in self.road_segments or connected_segment_id not in self.road_segments:
            return False
        
        # Calculate cost based on segment length and congestion if not provided
        if cost is None:
            segment = self.road_segments[connected_segment_id]
            # Base cost is travel time in seconds
            base_cost = (segment.length / 1000) / (segment.current_speed / 3600)
            # Adjust for congestion
            congestion_factor = 1 + (segment.congestion_level * 2)  # 1x to 3x multiplier
            cost = base_cost * congestion_factor
        
        # Add to graph in both directions (assuming bidirectional road)
        self.road_graph[segment_id].append((connected_segment_id, cost))
        
        return True
    
    def update_segment_status(self, segment_id: str, vehicle_count: int, 
                             current_speed: float) -> bool:
        """
        Update the current status of a road segment.
        
        Args:
            segment_id: ID of the segment to update
            vehicle_count: Current vehicle count
            current_speed: Current average speed in km/h
            
        Returns:
            True if update was successful, False otherwise
        """
        if segment_id not in self.road_segments:
            return False
        
        segment = self.road_segments[segment_id]
        
        # Update values
        segment.vehicle_count = vehicle_count
        segment.current_speed = current_speed
        segment.last_updated = datetime.now()
        
        # Calculate congestion level
        # 1. Speed-based congestion (lower speed = higher congestion)
        speed_ratio = current_speed / segment.speed_limit
        speed_congestion = max(0, min(1, 1 - speed_ratio))
        
        # 2. Density-based congestion (higher count = higher congestion)
        # Assuming capacity is roughly based on lanes and length
        capacity = segment.lanes * (segment.length / 10)  # Simplistic capacity model
        density_ratio = vehicle_count / capacity
        density_congestion = max(0, min(1, density_ratio))
        
        # Combine factors (can be weighted differently if needed)
        segment.congestion_level = 0.7 * speed_congestion + 0.3 * density_congestion
        
        # Add to historical data
        self.historical_data[segment_id].append({
            'timestamp': segment.last_updated.isoformat(),
            'vehicle_count': vehicle_count,
            'current_speed': current_speed,
            'congestion_level': segment.congestion_level
        })
        
        # Limit historical data size
        if len(self.historical_data[segment_id]) > 1000:
            self.historical_data[segment_id] = self.historical_data[segment_id][-1000:]
        
        # Update graph costs for routing
        self._update_graph_costs(segment_id)
        
        return True
    
    def _update_graph_costs(self, segment_id: str):
        """Update the cost of edges in the graph for a segment based on congestion"""
        if segment_id not in self.road_segments:
            return
        
        segment = self.road_segments[segment_id]
        
        # Base cost is the time to traverse the segment at speed limit
        base_cost = segment.length / segment.speed_limit
        
        # Congestion factor increases cost
        congestion_factor = 1 + (segment.congestion_level * 3)  # 1 (no congestion) to 4 (max congestion)
        
        new_cost = base_cost * congestion_factor
        
        # Update all edges pointing to this segment
        for source_id, connections in self.road_graph.items():
            for i, (target_id, _) in enumerate(connections):
                if target_id == segment_id:
                    self.road_graph[source_id][i] = (target_id, new_cost)
    
    def predict_congestion(self, segment_id: str, current_congestion: float = None, vehicle_count: int = None, segment_type: str = None) -> Dict:
        """
        Predict congestion level for a road segment in the future.
        
        Args:
            segment_id: ID of the segment
            current_congestion: Current congestion level (0-1 float value)
            vehicle_count: Current vehicle count on the segment (optional)
            segment_type: Type of road (highway, arterial, local, etc.) (optional)
            
        Returns:
            Dictionary with prediction information
        """
        if segment_id not in self.road_segments:
            return {
                'status': 'error',
                'message': 'Segment not found',
                'segment_id': segment_id,
                'predicted_level': 'medium'  # Default prediction
            }
        
        segment = self.road_segments[segment_id]
        
        # Get current time
        now = datetime.now()
        
        # Use provided current_congestion or get from segment
        congestion_value = current_congestion if current_congestion is not None else segment.congestion_level
        
        # Use provided segment_type or get from segment
        road_type = segment_type if segment_type is not None else segment.segment_type
        
        # Convert numeric congestion to categorical if needed (for internal processing)
        congestion_category = 'medium'
        if isinstance(congestion_value, (int, float)):
            if congestion_value > 0.66:
                congestion_category = 'high'
            elif congestion_value > 0.33:
                congestion_category = 'medium'
            else:
                congestion_category = 'low'
        else:
            congestion_category = str(congestion_value).lower()
            
        # Use segment's current speed
        current_speed = segment.current_speed
        
        # Get current hour
        time_of_day = now.hour
        
        # Calculate speed ratio - how much slower than speed limit
        speed_ratio = current_speed / segment.speed_limit
        
        # Check if we're in rush hour (7-9am or 4-7pm)
        is_rush_hour = (7 <= time_of_day <= 9) or (16 <= time_of_day <= 19)
        
        # Check if it's a weekend
        is_weekend = now.weekday() >= 5  # 5 and 6 are weekend days
        
        # Adjust based on road type
        road_type_factor = {
            'highway': 0.8,  # Highways generally have better flow
            'arterial': 1.0,
            'collector': 1.2,
            'local': 0.9,    # Local roads usually have less congestion
        }.get(road_type.lower(), 1.0)
        
        # Base prediction using current values
        if isinstance(congestion_value, (int, float)):
            base_prediction = congestion_value * 0.6 + (1 - speed_ratio) * 0.4
        else:
            # Convert string congestion to numeric value if needed
            string_to_value = {
                'low': 0.2,
                'medium': 0.5,
                'high': 0.8
            }
            numeric_congestion = string_to_value.get(congestion_category, 0.5)
            base_prediction = numeric_congestion * 0.6 + (1 - speed_ratio) * 0.4
        
        # Apply time-based factors
        time_factor = 1.2 if is_rush_hour and not is_weekend else 0.9
        
        # Calculate final prediction
        final_prediction = base_prediction * road_type_factor * time_factor
        
        # Clamp between 0 and 1
        final_prediction = max(0.0, min(1.0, final_prediction))
        
        # Convert to categorical level
        predicted_level = 'low'
        if final_prediction > 0.66:
            predicted_level = 'high'
        elif final_prediction > 0.33:
            predicted_level = 'medium'
        
        # Update prediction storage
        self.current_predictions[segment_id] = {
            'timestamp': now.isoformat(),
            'value': final_prediction,
            'level': predicted_level
        }
        
        # Store in history (limited to 100 entries per segment)
        self.prediction_history[segment_id].append({
            'timestamp': now.isoformat(),
            'value': final_prediction,
            'level': predicted_level
        })
        if len(self.prediction_history[segment_id]) > 100:
            self.prediction_history[segment_id].pop(0)
        
        return {
            'status': 'success',
            'segment_id': segment_id,
            'predicted_value': final_prediction,
            'predicted_level': predicted_level,
            'timestamp': now.isoformat()
        }
    
    def find_optimal_route(self, start_segment_id: str, end_segment_id: str, 
                          avoid_congestion: bool = True) -> Dict:
        """
        Find the optimal route between two segments.
        
        Args:
            start_segment_id: Starting segment ID
            end_segment_id: Ending segment ID
            avoid_congestion: Whether to prioritize avoiding congestion
            
        Returns:
            Dictionary with route information
        """
        if start_segment_id not in self.road_segments or end_segment_id not in self.road_segments:
            return {
                'status': 'error',
                'message': 'Start or end segment not found',
                'start': start_segment_id,
                'end': end_segment_id
            }
        
        # Check if route is in cache
        cache_key = (start_segment_id, end_segment_id, avoid_congestion)
        if cache_key in self.route_cache:
            cached_route = self.route_cache[cache_key]
            # Check if cache is still valid (< 5 minutes old)
            if datetime.now() - cached_route['timestamp'] < timedelta(minutes=5):
                return cached_route['route']
        
        # Compute route using Dijkstra's algorithm
        distances = {segment_id: float('infinity') for segment_id in self.road_segments}
        distances[start_segment_id] = 0
        previous = {segment_id: None for segment_id in self.road_segments}
        visited = set()
        
        priority_queue = [(0, start_segment_id)]
        
        while priority_queue:
            current_distance, current_segment = heapq.heappop(priority_queue)
            
            if current_segment == end_segment_id:
                break
                
            if current_segment in visited:
                continue
                
            visited.add(current_segment)
            
            for neighbor, cost in self.road_graph[current_segment]:
                if neighbor in visited:
                    continue
                
                # If avoiding congestion, increase cost for congested segments
                if avoid_congestion:
                    congestion_level = self.road_segments[neighbor].congestion_level
                    congestion_factor = 1 + (congestion_level * 3)  # 1x to 4x multiplier
                    adjusted_cost = cost * congestion_factor
                else:
                    adjusted_cost = cost
                    
                distance = current_distance + adjusted_cost
                
                if distance < distances[neighbor]:
                    distances[neighbor] = distance
                    previous[neighbor] = current_segment
                    heapq.heappush(priority_queue, (distance, neighbor))
        
        # Reconstruct path
        if distances[end_segment_id] == float('infinity'):
            return {
                'status': 'error',
                'message': 'No route found',
                'start': start_segment_id,
                'end': end_segment_id
            }
        
        path = []
        current = end_segment_id
        
        while current:
            path.append(current)
            current = previous[current]
            
        path.reverse()
        
        # Calculate route statistics
        total_distance = 0
        total_time = 0
        total_congestion = 0
        segment_details = []
        
        for i in range(len(path) - 1):
            current_id = path[i]
            next_id = path[i + 1]
            
            current_segment = self.road_segments[current_id]
            
            # Find cost between these segments
            for neighbor, cost in self.road_graph[current_id]:
                if neighbor == next_id:
                    segment_time = cost  # Cost is time in seconds
                    break
            else:
                segment_time = 0
            
            segment_distance = current_segment.length
            total_distance += segment_distance
            total_time += segment_time
            total_congestion += current_segment.congestion_level
            
            segment_details.append({
                'segment_id': current_id,
                'name': current_segment.name,
                'distance': segment_distance,
                'time': segment_time,
                'congestion_level': current_segment.congestion_level
            })
        
        # Add the last segment
        if path:
            last_segment = self.road_segments[path[-1]]
            segment_details.append({
                'segment_id': last_segment.id,
                'name': last_segment.name,
                'distance': 0,  # End segment has no additional distance
                'time': 0,
                'congestion_level': last_segment.congestion_level
            })
        
        # Prepare result
        route_result = {
            'status': 'success',
            'start': start_segment_id,
            'end': end_segment_id,
            'path': path,
            'segment_details': segment_details,
            'total_distance': total_distance,
            'total_time': total_time,
            'average_congestion': total_congestion / len(path) if path else 0,
            'avoid_congestion': avoid_congestion
        }
        
        # Cache the result
        self.route_cache[cache_key] = {
            'route': route_result,
            'timestamp': datetime.now()
        }
        
        return route_result
    
    def suggest_alternate_routes(self, start_segment_id: str, end_segment_id: str) -> Dict:
        """
        Suggest alternate routes to avoid congestion.
        
        Args:
            start_segment_id: Starting segment ID
            end_segment_id: Ending segment ID
            
        Returns:
            Dictionary with primary and alternate route information
        """
        # Get the main route (prioritizing speed)
        primary_route = self.find_optimal_route(
            start_segment_id, end_segment_id, avoid_congestion=False
        )
        
        if primary_route['status'] == 'error':
            return {
                'status': 'error',
                'message': f"Could not find primary route: {primary_route['message']}",
                'start': start_segment_id,
                'end': end_segment_id
            }
        
        # Get the congestion-avoiding route
        alternate_route = self.find_optimal_route(
            start_segment_id, end_segment_id, avoid_congestion=True
        )
        
        # Only return alternate if it's different from primary
        if alternate_route['status'] == 'success' and alternate_route['path'] != primary_route['path']:
            # Calculate the difference
            time_diff = primary_route['total_time'] - alternate_route['total_time']
            distance_diff = primary_route['total_distance'] - alternate_route['total_distance']
            congestion_diff = primary_route['average_congestion'] - alternate_route['average_congestion']
            
            alternatives = [{
                'route': alternate_route,
                'time_difference': abs(time_diff),
                'time_difference_percent': abs(time_diff / primary_route['total_time'] * 100) if primary_route['total_time'] else 0,
                'distance_difference': abs(distance_diff),
                'distance_difference_percent': abs(distance_diff / primary_route['total_distance'] * 100) if primary_route['total_distance'] else 0,
                'congestion_difference': abs(congestion_diff),
                'is_faster': time_diff > 0,
                'is_shorter': distance_diff > 0,
                'is_less_congested': congestion_diff > 0
            }]
        else:
            alternatives = []
        
        # Generate a more exploratory alternate route
        # In a real system, this would use more sophisticated methods
        # For simplicity, we'll just simulate a different route
        if len(primary_route['path']) > 2:
            # Try to find a route that avoids some segments in the primary route
            middle_segment = primary_route['path'][len(primary_route['path']) // 2]
            
            # Temporarily make this segment very costly
            temp_connections = []
            for source_id, connections in self.road_graph.items():
                for i, (target_id, cost) in enumerate(connections):
                    if target_id == middle_segment:
                        temp_connections.append((source_id, i, cost))
                        self.road_graph[source_id][i] = (target_id, cost * 100)  # Make very costly
            
            # Find another alternate route
            exploratory_route = self.find_optimal_route(
                start_segment_id, end_segment_id, avoid_congestion=True
            )
            
            # Restore costs
            for source_id, idx, original_cost in temp_connections:
                target_id = self.road_graph[source_id][idx][0]
                self.road_graph[source_id][idx] = (target_id, original_cost)
            
            # Check if route is valid and different
            is_new_route = exploratory_route['status'] == 'success' and exploratory_route['path'] != primary_route['path']
            already_found = False
            for alt in alternatives:
                if alt['route']['path'] == exploratory_route['path']:
                    already_found = True
                    break
            
            if is_new_route and not already_found:
                # Calculate differences
                time_diff = primary_route['total_time'] - exploratory_route['total_time']
                distance_diff = primary_route['total_distance'] - exploratory_route['total_distance']
                congestion_diff = primary_route['average_congestion'] - exploratory_route['average_congestion']
                
                alternatives.append({
                    'route': exploratory_route,
                    'time_difference': abs(time_diff),
                    'time_difference_percent': abs(time_diff / primary_route['total_time'] * 100) if primary_route['total_time'] else 0,
                    'distance_difference': abs(distance_diff),
                    'distance_difference_percent': abs(distance_diff / primary_route['total_distance'] * 100) if primary_route['total_distance'] else 0,
                    'congestion_difference': abs(congestion_diff),
                    'is_faster': time_diff > 0,
                    'is_shorter': distance_diff > 0,
                    'is_less_congested': congestion_diff > 0
                })
        
        return {
            'status': 'success',
            'start': start_segment_id,
            'end': end_segment_id,
            'primary_route': primary_route,
            'alternative_routes': alternatives,
            'alternatives_found': len(alternatives)
        }
    
    def get_segment_prediction_history(self, segment_id: str, limit: int = 10) -> List[Dict]:
        """
        Get the prediction history for a segment.
        
        Args:
            segment_id: ID of the segment
            limit: Maximum number of predictions to return
            
        Returns:
            List of prediction dictionaries
        """
        if segment_id not in self.prediction_history:
            return []
        
        # Sort by timestamp and return most recent
        history = sorted(
            self.prediction_history[segment_id],
            key=lambda p: datetime.fromisoformat(p['current_time']),
            reverse=True
        )[:limit]
        
        return history
    
    def generate_traffic_heatmap_data(self) -> List[Dict]:
        """
        Generate data for a traffic congestion heatmap.
        
        Returns:
            List of dictionaries with segment information for heatmap
        """
        heatmap_data = []
        
        for segment_id, segment in self.road_segments.items():
            # Get midpoint of the segment for heatmap center
            lat1, lng1 = segment.start_point
            lat2, lng2 = segment.end_point
            
            midpoint = ((lat1 + lat2) / 2, (lng1 + lng2) / 2)
            
            # Create heatmap point
            heatmap_data.append({
                'segment_id': segment_id,
                'name': segment.name,
                'position': {
                    'lat': midpoint[0],
                    'lng': midpoint[1]
                },
                'intensity': segment.congestion_level,
                'vehicle_count': segment.vehicle_count,
                'current_speed': segment.current_speed,
                'speed_limit': segment.speed_limit,
                'last_updated': segment.last_updated.isoformat()
            })
        
        return heatmap_data 