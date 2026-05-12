import json
import uuid
import io
import csv
import numpy as np
from datetime import datetime, timedelta
import cv2
import base64
import os
import asyncio
import aiofiles
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, BackgroundTasks, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from enum import Enum, auto
from scipy.spatial import distance

# Load environment variables from .env before anything else
from dotenv import load_dotenv
load_dotenv()

# New service imports
from app.services.openaq_service import openaq_service
from app.services.tomtom_service import tomtom_service, WORLD_SAMPLE_POINTS
from app.services.data_generator import generate_training_data
import app.database as db

# Import realtime tracking
from app.realtime_tracking import start_location_tracking, simulate_vehicle_movement

# AQI refresh interval (minutes) from env
_AQI_REFRESH_MINUTES: int = int(os.getenv("AQI_REFRESH_INTERVAL_MINUTES", "5"))

# TomTom traffic flow refresh interval (seconds)
_TOMTOM_REFRESH_SECONDS: int = 30

# Import models from the models package
from app.models import (
    traffic_prediction_model,
    adaptive_signal_controller,
    vehicle_detector,
    environmental_monitor,
    pedestrian_safety_system,
    congestion_prediction_system,
    traffic_vision_system,
    lstm_predictor,
)
from app.models.pedestrian_safety import PedestrianCrossing, PedestrianStatus
from app.models.environmental_monitoring import AirQualityReading

# ---------------------------------------------------------------------------
# App initialization
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Smart Traffic Management API",
    description=(
        "API for Smart Traffic Control System with adaptive signal timing, "
        "emergency vehicle priority, environmental monitoring, and real-time tracking."
    ),
    version="2.0.0",
)

# CORS – allow all origins for development; tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Ensure static result directory exists
os.makedirs("app/static/results", exist_ok=True)

# ---------------------------------------------------------------------------
# Pydantic data models
# ---------------------------------------------------------------------------

class Location(BaseModel):
    latitude: float
    longitude: float
    street_name: str
    city: str
    timestamp: datetime


class SignalHistory(BaseModel):
    signal_id: str
    signal_location: str
    passed_time: datetime
    status: str


class EmergencyVehicle(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: str  # ambulance, fire_truck, police_car
    current_location: Location
    status: str  # active, inactive
    priority_level: int = Field(1, ge=1, le=5)  # 1 (highest) to 5 (lowest)
    signal_history: List[SignalHistory] = []
    last_updated: datetime = Field(default_factory=datetime.now)
    vehicle_number: str
    driver_name: str
    destination: Optional[str] = None


class TrafficSignal(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    location: Location
    intersection_id: Optional[str] = None
    status: str = "red"  # red, yellow, green
    emergency_override: bool = False
    last_updated: datetime = Field(default_factory=datetime.now)
    vehicle_count: int = 0
    cycle_timing: Dict[str, int] = Field(
        default_factory=lambda: {"north_south": 30, "east_west": 30}
    )
    pedestrian_signals: Dict[str, str] = Field(
        default_factory=lambda: {"north": "red", "south": "red", "east": "red", "west": "red"}
    )


class IntersectionData(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    location: Location
    signals: List[str] = []  # list of signal IDs
    current_traffic_data: Dict[str, Any] = {}
    last_optimization: Optional[datetime] = None


class AirQualityData(BaseModel):
    aqi: float
    pm25: float
    pm10: float
    no2: float
    o3: float
    co: float
    so2: float
    temperature: float
    humidity: float
    location: Location
    source: str


class PedestrianCrossingRequest(BaseModel):
    crossing_id: str
    accessibility_mode: bool = False


class RoadSegmentRequest(BaseModel):
    name: str
    start_point: Tuple[float, float]  # lat, lng
    end_point: Tuple[float, float]    # lat, lng
    length: float   # metres
    lanes: int
    speed_limit: float  # km/h
    segment_type: str   # highway, arterial, local, etc.


class RoadSegmentUpdate(BaseModel):
    segment_id: str
    vehicle_count: int
    current_speed: float  # km/h


class RouteRequest(BaseModel):
    start_segment_id: str
    end_segment_id: str
    avoid_congestion: bool = True


# ---------------------------------------------------------------------------
# In-memory storage (replace with a database in production)
# ---------------------------------------------------------------------------

emergency_vehicles: Dict[str, EmergencyVehicle] = {}
traffic_signals: Dict[str, TrafficSignal] = {}
intersections: Dict[str, IntersectionData] = {}
pedestrian_crossings: Dict[str, Any] = {}
road_segments: Dict[str, Any] = {}
air_quality_readings: Dict[str, Any] = {}
detection_results: Dict[str, Any] = {}

# ---------------------------------------------------------------------------
# Sample-data loader
# ---------------------------------------------------------------------------

def load_sample_data() -> bool:
    """Load sample data from JSON files into memory."""
    global emergency_vehicles, traffic_signals, intersections
    global pedestrian_crossings, road_segments, air_quality_readings, detection_results

    try:
        # --- Emergency vehicles ---
        ev_path = os.path.join("app", "models", "data", "traffic", "sample_emergency_vehicles.json")
        if os.path.exists(ev_path):
            with open(ev_path) as f:
                ev_data = json.load(f)
            for v in ev_data.get("emergency_vehicles", []):
                v["current_location"]["timestamp"] = datetime.fromisoformat(
                    v["current_location"]["timestamp"]
                )
                v["last_updated"] = datetime.fromisoformat(v["last_updated"])
                for sh in v.get("signal_history", []):
                    sh["passed_time"] = datetime.fromisoformat(sh["passed_time"])
                emergency_vehicles[v["id"]] = EmergencyVehicle(**v)
            print(f"  Loaded {len(emergency_vehicles)} emergency vehicles")

        # --- Traffic signals ---
        sig_path = os.path.join("app", "models", "data", "traffic", "sample_signals.json")
        if os.path.exists(sig_path):
            with open(sig_path) as f:
                sig_data = json.load(f)
            for s in sig_data.get("signals", []):
                s["location"]["timestamp"] = datetime.fromisoformat(s["location"]["timestamp"])
                s["last_updated"] = datetime.fromisoformat(s["last_updated"])
                traffic_signals[s["id"]] = TrafficSignal(**s)
            print(f"  Loaded {len(traffic_signals)} traffic signals")

        # --- Intersections ---
        int_path = os.path.join("app", "models", "data", "traffic", "sample_intersections.json")
        if os.path.exists(int_path):
            with open(int_path) as f:
                int_data = json.load(f)
            for i in int_data.get("intersections", []):
                i["location"]["timestamp"] = datetime.fromisoformat(i["location"]["timestamp"])
                if i.get("current_traffic_data", {}).get("timestamp"):
                    i["current_traffic_data"]["timestamp"] = datetime.fromisoformat(
                        i["current_traffic_data"]["timestamp"]
                    )
                if i.get("last_optimization"):
                    i["last_optimization"] = datetime.fromisoformat(i["last_optimization"])
                intersections[i["id"]] = IntersectionData(**i)
            print(f"  Loaded {len(intersections)} intersections")

        # --- Pedestrian crossings ---
        ped_path = os.path.join("app", "models", "data", "pedestrian", "sample_pedestrian_crossings.json")
        if os.path.exists(ped_path):
            with open(ped_path) as f:
                ped_data = json.load(f)
            for c in ped_data.get("pedestrian_crossings", []):
                c["location"]["timestamp"] = datetime.fromisoformat(c["location"]["timestamp"])
                c["last_activated"] = datetime.fromisoformat(c["last_activated"])
                pedestrian_crossings[c["id"]] = c
            print(f"  Loaded {len(pedestrian_crossings)} pedestrian crossings")

        # --- Road segments ---
        road_path = os.path.join("app", "models", "data", "traffic", "sample_road_segments.json")
        if os.path.exists(road_path):
            with open(road_path) as f:
                road_data = json.load(f)
            for seg in road_data.get("road_segments", []):
                seg["timestamp"] = datetime.fromisoformat(seg["timestamp"])
                road_segments[seg["id"]] = seg
            print(f"  Loaded {len(road_segments)} road segments")

        # --- Air quality ---
        air_path = os.path.join("app", "models", "data", "environmental", "sample_air_quality.json")
        if os.path.exists(air_path):
            with open(air_path) as f:
                air_data = json.load(f)
            for r in air_data.get("air_quality_readings", []):
                r["location"]["timestamp"] = datetime.fromisoformat(r["location"]["timestamp"])
                r["timestamp"] = datetime.fromisoformat(r["timestamp"])
                air_quality_readings[r["id"]] = r
            print(f"  Loaded {len(air_quality_readings)} air quality readings")

        # --- Vehicle detection ---
        det_path = os.path.join("app", "models", "data", "vehicle_detection", "sample_detection_results.json")
        if os.path.exists(det_path):
            with open(det_path) as f:
                det_data = json.load(f)
            for session in det_data.get("detection_sessions", []):
                session["location"]["timestamp"] = datetime.fromisoformat(
                    session["location"]["timestamp"]
                )
                session["start_time"] = datetime.fromisoformat(session["start_time"])
                session["end_time"] = datetime.fromisoformat(session["end_time"])
                for res in session.get("detection_results", []):
                    res["timestamp"] = datetime.fromisoformat(res["timestamp"])
                for viol in session.get("detected_violations", []):
                    viol["timestamp"] = datetime.fromisoformat(viol["timestamp"])
                detection_results[session["session_id"]] = session
            for rec in det_data.get("license_plate_recognitions", []):
                rec["timestamp"] = datetime.fromisoformat(rec["timestamp"])
                key = f"{rec['session_id']}_lpr_{rec['frame_id']}"
                detection_results[key] = rec
            print(f"  Loaded {len(detection_results)} detection results")

        print("✓ Sample data loaded successfully")
        return True

    except Exception as exc:
        print(f"⚠  Error loading sample data: {exc}")
        return False

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def is_near_signal(vehicle_location: Location, signal_location: Location) -> bool:
    """Return True if vehicle is within ~100 m of a signal."""
    lat_diff = abs(vehicle_location.latitude - signal_location.latitude)
    lon_diff = abs(vehicle_location.longitude - signal_location.longitude)
    return lat_diff < 0.001 and lon_diff < 0.001


async def handle_emergency_vehicle_approach(
    signal_id: str, vehicle_type: str, priority_level: int
):
    """Give green light to an emergency vehicle approaching a signal."""
    if signal_id not in traffic_signals:
        return
    signal = traffic_signals[signal_id]
    signal.emergency_override = True
    signal.status = "green"
    signal.last_updated = datetime.now()

    if signal.intersection_id and signal.intersection_id in intersections:
        direction = signal.name.lower() if hasattr(signal, "name") else None
        await set_emergency_priority(signal.intersection_id, True, direction)

    override_duration = max(20, 60 - (priority_level * 10))
    await asyncio.sleep(override_duration)

    signal.emergency_override = False
    signal.last_updated = datetime.now()

    if signal.intersection_id and signal.intersection_id in intersections:
        await set_emergency_priority(signal.intersection_id, False)


async def run_pedestrian_countdown(crossing_id: str, seconds: int):
    async for update in pedestrian_safety_system.start_countdown(crossing_id, seconds):
        print(f"Pedestrian countdown: {update}")


# ---------------------------------------------------------------------------
# Root & health
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def read_root():
    """Serve the main dashboard."""
    return FileResponse(
        "app/static/index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/api/status", tags=["System"])
async def api_status():
    """Health-check endpoint."""
    return {
        "status": "ok",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/dashboard-stats", tags=["System"])
async def dashboard_stats():
    """Return live counts for the dashboard summary cards."""
    active_vehicles = sum(1 for v in emergency_vehicles.values() if v.status == "active")

    # Average AQI across all loaded readings
    avg_aqi = 0.0
    if air_quality_readings:
        avg_aqi = sum(
            r.get("aqi", 0) for r in air_quality_readings.values() if isinstance(r, dict)
        ) / len(air_quality_readings)

    # Count signals by status
    signal_status_counts = {"green": 0, "yellow": 0, "red": 0}
    for sig in traffic_signals.values():
        if sig.status in signal_status_counts:
            signal_status_counts[sig.status] += 1

    # Average congestion from road segments
    congestion_values = [
        s.get("congestion_level", 0) for s in road_segments.values() if isinstance(s, dict)
    ]
    avg_congestion = sum(congestion_values) / len(congestion_values) if congestion_values else 0.0

    return {
        "total_vehicles": len(emergency_vehicles),
        "active_vehicles": active_vehicles,
        "total_signals": len(traffic_signals),
        "signal_status": signal_status_counts,
        "total_intersections": len(intersections),
        "total_road_segments": len(road_segments),
        "avg_aqi": round(avg_aqi, 1),
        "avg_congestion": round(avg_congestion, 3),
        "pedestrian_crossings": len(pedestrian_crossings),
        "timestamp": datetime.now().isoformat(),
    }


# ---------------------------------------------------------------------------
# Emergency Vehicle Routes
# ---------------------------------------------------------------------------

@app.post("/emergency-vehicle/register", response_model=EmergencyVehicle, tags=["Emergency Vehicles"])
async def register_emergency_vehicle(vehicle: EmergencyVehicle):
    """Register a new emergency vehicle."""
    if vehicle.id in emergency_vehicles:
        raise HTTPException(status_code=400, detail="Vehicle already registered")
    if not vehicle.id:
        vehicle.id = str(uuid.uuid4())
    vehicle.last_updated = datetime.now()
    emergency_vehicles[vehicle.id] = vehicle
    # Persist to SQLite
    await db.save_vehicle(json.loads(vehicle.json()))
    return vehicle


@app.post("/emergency-vehicle/{vehicle_id}/update-location", tags=["Emergency Vehicles"])
async def update_vehicle_location(
    vehicle_id: str, location: Location, background_tasks: BackgroundTasks
):
    """Update the real-time location of an emergency vehicle."""
    if vehicle_id not in emergency_vehicles:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    vehicle = emergency_vehicles[vehicle_id]
    vehicle.current_location = location
    vehicle.last_updated = datetime.now()
    # Persist updated location to SQLite
    await db.update_vehicle_location(vehicle_id, json.loads(vehicle.json()))

    for signal in traffic_signals.values():
        if is_near_signal(location, signal.location):
            signal_history = SignalHistory(
                signal_id=signal.id,
                signal_location=signal.location.street_name,
                passed_time=datetime.now(),
                status=signal.status,
            )
            vehicle.signal_history.append(signal_history)
            signal.vehicle_count += 1
            background_tasks.add_task(
                handle_emergency_vehicle_approach,
                signal.id,
                vehicle.type,
                vehicle.priority_level,
            )
    return {"message": "Location updated successfully", "vehicle_id": vehicle_id}


@app.get("/emergency-vehicle/{vehicle_id}/history", tags=["Emergency Vehicles"])
async def get_vehicle_history(vehicle_id: str):
    """Return the complete history of a vehicle including signal passages."""
    if vehicle_id not in emergency_vehicles:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    vehicle = emergency_vehicles[vehicle_id]
    return {
        "vehicle_info": {
            "id": vehicle.id,
            "type": vehicle.type,
            "vehicle_number": vehicle.vehicle_number,
            "driver_name": vehicle.driver_name,
            "current_location": vehicle.current_location,
            "status": vehicle.status,
            "priority_level": vehicle.priority_level,
            "destination": vehicle.destination,
            "last_updated": vehicle.last_updated,
        },
        "signal_history": vehicle.signal_history,
    }


@app.get("/emergency-vehicle/{vehicle_id}/current-status", tags=["Emergency Vehicles"])
async def get_vehicle_status(vehicle_id: str):
    """Return the current status and location of a vehicle."""
    if vehicle_id not in emergency_vehicles:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    vehicle = emergency_vehicles[vehicle_id]
    return {
        "vehicle_id": vehicle.id,
        "type": vehicle.type,
        "current_location": vehicle.current_location,
        "status": vehicle.status,
        "priority_level": vehicle.priority_level,
        "last_updated": vehicle.last_updated,
        "destination": vehicle.destination,
    }


@app.post("/emergency-vehicle/{vehicle_id}/request-priority", tags=["Emergency Vehicles"])
async def request_priority(vehicle_id: str):
    """Grant priority green-light passage for an emergency vehicle."""
    if vehicle_id not in emergency_vehicles:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    vehicle = emergency_vehicles[vehicle_id]
    nearest_signals = [
        signal
        for signal in traffic_signals.values()
        if is_near_signal(vehicle.current_location, signal.location)
    ]
    for signal in nearest_signals:
        signal.status = "green"
        signal.emergency_override = True
        signal.last_updated = datetime.now()
    return {
        "message": "Priority passage granted",
        "vehicle_id": vehicle_id,
        "affected_signals": [s.id for s in nearest_signals],
    }


@app.get("/emergency-vehicles", response_model=List[EmergencyVehicle], tags=["Emergency Vehicles"])
async def get_emergency_vehicles():
    """Return all registered emergency vehicles."""
    return list(emergency_vehicles.values())


# ---------------------------------------------------------------------------
# Traffic Signal Routes
# ---------------------------------------------------------------------------

@app.get("/traffic-signals", response_model=List[TrafficSignal], tags=["Traffic Signals"])
async def get_traffic_signals():
    """Return all traffic signals."""
    return list(traffic_signals.values())


@app.post("/traffic-signal/register", response_model=TrafficSignal, tags=["Traffic Signals"])
async def register_traffic_signal(signal: TrafficSignal):
    """Register a new traffic signal."""
    if signal.id in traffic_signals:
        raise HTTPException(status_code=400, detail="Signal already registered")
    signal.last_updated = datetime.now()
    traffic_signals[signal.id] = signal
    if signal.intersection_id and signal.intersection_id in intersections:
        intersection = intersections[signal.intersection_id]
        if signal.id not in intersection.signals:
            intersection.signals.append(signal.id)
    # Persist to SQLite
    await db.save_signal(json.loads(signal.json()))
    return signal


@app.get("/traffic-signal/{signal_id}", tags=["Traffic Signals"])
async def get_traffic_signal(signal_id: str):
    """Return details of a specific traffic signal."""
    if signal_id not in traffic_signals:
        raise HTTPException(status_code=404, detail="Traffic signal not found")
    return traffic_signals[signal_id]


@app.put("/traffic-signal/{signal_id}", tags=["Traffic Signals"])
async def update_traffic_signal(signal_id: str, signal_update: dict):
    """Update traffic signal parameters."""
    if signal_id not in traffic_signals:
        raise HTTPException(status_code=404, detail="Traffic signal not found")
    signal = traffic_signals[signal_id]
    for key, value in signal_update.items():
        if hasattr(signal, key) and key != "id":
            setattr(signal, key, value)
    signal.last_updated = datetime.now()
    return traffic_signals[signal_id]


# ---------------------------------------------------------------------------
# WebSocket Routes
# ---------------------------------------------------------------------------

@app.websocket("/ws/track/{vehicle_id}")
async def websocket_track(websocket: WebSocket, vehicle_id: str):
    """Real-time vehicle location tracking via WebSocket."""
    await start_location_tracking(vehicle_id, websocket)


@app.websocket("/ws/traffic-signal/{signal_id}")
async def websocket_signal(websocket: WebSocket, signal_id: str):
    """Real-time traffic signal status via WebSocket."""
    try:
        await websocket.accept()
        if signal_id not in traffic_signals:
            await websocket.send_json({"error": "Traffic signal not found"})
            await websocket.close()
            return

        signal = traffic_signals[signal_id]
        await websocket.send_json({
            "type": "signal_status",
            "signal_id": signal_id,
            "status": signal.status,
            "emergency_override": signal.emergency_override,
            "vehicle_count": signal.vehicle_count,
            "last_updated": signal.last_updated.isoformat(),
        })

        while True:
            await asyncio.sleep(1)
            signal = traffic_signals[signal_id]
            await websocket.send_json({
                "type": "signal_status",
                "signal_id": signal_id,
                "status": signal.status,
                "emergency_override": signal.emergency_override,
                "vehicle_count": signal.vehicle_count,
                "last_updated": signal.last_updated.isoformat(),
            })
    except WebSocketDisconnect:
        print(f"Client disconnected from signal {signal_id}")
    except Exception as exc:
        print(f"WebSocket error for signal {signal_id}: {exc}")


@app.post("/emergency-vehicle/{vehicle_id}/simulate-movement", tags=["Emergency Vehicles"])
async def simulate_movement(vehicle_id: str, start_location: Location, end_location: Location):
    """Simulate vehicle movement between two geographic points."""
    if vehicle_id not in emergency_vehicles:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    asyncio.create_task(
        simulate_vehicle_movement(vehicle_id, start_location.dict(), end_location.dict())
    )
    return {"message": "Movement simulation started"}


# ---------------------------------------------------------------------------
# Intersection Management Routes
# ---------------------------------------------------------------------------

@app.post("/intersection/register", response_model=IntersectionData, tags=["Intersections"])
async def register_intersection(intersection: IntersectionData):
    if intersection.id in intersections:
        raise HTTPException(status_code=400, detail="Intersection already registered")
    intersections[intersection.id] = intersection
    phases = intersection.current_traffic_data.get("phases", ["north_south", "east_west"])
    adaptive_signal_controller.register_intersection(intersection.id, phases)
    return intersection


@app.get("/intersections", response_model=List[IntersectionData], tags=["Intersections"])
async def get_intersections():
    return list(intersections.values())


@app.get("/intersection/{intersection_id}", tags=["Intersections"])
async def get_intersection(intersection_id: str):
    if intersection_id not in intersections:
        raise HTTPException(status_code=404, detail="Intersection not found")
    return intersections[intersection_id]


@app.post("/intersection/{intersection_id}/update-traffic", tags=["Intersections"])
async def update_intersection_traffic(intersection_id: str, traffic_data: Dict):
    if intersection_id not in intersections:
        raise HTTPException(status_code=404, detail="Intersection not found")
    intersection = intersections[intersection_id]
    intersection.current_traffic_data.update(traffic_data)
    optimal_timing = adaptive_signal_controller.calculate_optimal_timing(
        intersection_id, intersection.current_traffic_data
    )
    current_phase = traffic_data.get("current_phase", "north_south")
    for signal_id in intersection.signals:
        if signal_id in traffic_signals:
            signal = traffic_signals[signal_id]
            if not signal.emergency_override:
                signal.cycle_timing.update(optimal_timing)
                if current_phase == "north_south":
                    signal.status = "green" if signal.name.lower() in ["north", "south"] else "red"
                elif current_phase == "east_west":
                    signal.status = "green" if signal.name.lower() in ["east", "west"] else "red"
                signal.last_updated = datetime.now()
    intersection.last_optimization = datetime.now()
    return {
        "intersection_id": intersection_id,
        "optimal_timing": optimal_timing,
        "updated_signals": intersection.signals,
    }


# ---------------------------------------------------------------------------
# Adaptive Signal Timing Routes
# ---------------------------------------------------------------------------

@app.post("/traffic-signal/{signal_id}/optimize", response_model=Dict, tags=["Traffic Signals"])
async def optimize_signal_timing(signal_id: str, traffic_data: Dict):
    """Optimize signal timing based on real-time traffic data."""
    if signal_id not in traffic_signals:
        raise HTTPException(status_code=404, detail="Traffic signal not found")
    signal = traffic_signals[signal_id]
    intersection_id = signal.intersection_id
    if not intersection_id or intersection_id not in intersections:
        prediction = traffic_prediction_model.predict_traffic_density(
            f"signal_{signal_id}", {"vehicle_count": traffic_data.get("vehicle_count", 0)}
        )
        duration = max(15, min(60, int(30 * (1 + prediction))))
        phase = traffic_data.get("current_phase", "north_south")
        signal.cycle_timing[phase] = duration
        signal.last_updated = datetime.now()
        return {
            "signal_id": signal_id,
            "predicted_density": prediction,
            "optimal_duration": duration,
            "cycle_timing": signal.cycle_timing,
        }
    return await update_intersection_traffic(intersection_id, traffic_data)


# ---------------------------------------------------------------------------
# Emergency Vehicle Priority at Intersections
# ---------------------------------------------------------------------------

@app.post("/intersection/{intersection_id}/emergency-priority", tags=["Intersections"])
async def set_emergency_priority(
    intersection_id: str,
    enable: bool = True,
    direction: Optional[str] = None,
    vehicle_id: Optional[str] = None,
):
    """Enable or disable emergency priority mode at an intersection."""
    if intersection_id not in intersections:
        raise HTTPException(status_code=404, detail="Intersection not found")
    adaptive_signal_controller.set_emergency_mode(intersection_id, enable, direction)
    intersection = intersections[intersection_id]
    for signal_id in intersection.signals:
        if signal_id in traffic_signals:
            signal = traffic_signals[signal_id]
            signal.emergency_override = enable
            if enable and direction:
                signal.status = "green" if signal.name.lower() == direction.lower() else "red"
            signal.last_updated = datetime.now()
    return {
        "intersection_id": intersection_id,
        "emergency_mode": enable,
        "direction": direction,
        "vehicle_id": vehicle_id,
        "affected_signals": intersection.signals,
    }


# ---------------------------------------------------------------------------
# Environmental Monitoring Routes
# ---------------------------------------------------------------------------

@app.post("/environmental/air-quality", tags=["Environment"])
async def add_air_quality_reading(data: AirQualityData):
    reading = AirQualityReading(
        timestamp=datetime.now(),
        aqi=data.aqi,
        pm25=data.pm25,
        pm10=data.pm10,
        no2=data.no2,
        o3=data.o3,
        co=data.co,
        so2=data.so2,
        temperature=data.temperature,
        humidity=data.humidity,
        latitude=data.location.latitude,
        longitude=data.location.longitude,
        source=data.source,
    )
    location_id = f"{data.location.latitude:.3f}_{data.location.longitude:.3f}"
    environmental_monitor.add_reading(location_id, reading)
    return {"status": "success", "location_id": location_id}


@app.get("/environmental/air-quality/{location_id}", tags=["Environment"])
async def get_air_quality(location_id: str):
    reading = environmental_monitor.get_latest_reading(location_id)
    if not reading:
        raise HTTPException(status_code=404, detail="No air quality data found for this location")
    recommendations = environmental_monitor.get_traffic_recommendation(location_id)
    return {
        "location_id": location_id,
        "reading": {
            "timestamp": reading.timestamp.isoformat(),
            "aqi": reading.aqi,
            "pm25": reading.pm25,
            "pm10": reading.pm10,
            "no2": reading.no2,
            "o3": reading.o3,
            "co": reading.co,
            "so2": reading.so2,
            "temperature": reading.temperature,
            "humidity": reading.humidity,
            "coordinates": {"latitude": reading.latitude, "longitude": reading.longitude},
            "source": reading.source,
        },
        "aqi_level": environmental_monitor.get_aqi_level(reading.aqi),
        "recommendations": recommendations,
    }


@app.post("/environmental/simulate", tags=["Environment"])
async def simulate_air_quality(latitude: float, longitude: float, base_aqi: float = 50.0):
    reading = environmental_monitor.simulate_reading(latitude, longitude, base_aqi)
    location_id = f"{latitude:.3f}_{longitude:.3f}"
    environmental_monitor.add_reading(location_id, reading)
    return {
        "location_id": location_id,
        "reading": {
            "timestamp": reading.timestamp.isoformat(),
            "aqi": reading.aqi,
            "aqi_level": environmental_monitor.get_aqi_level(reading.aqi),
            "coordinates": {"latitude": reading.latitude, "longitude": reading.longitude},
        },
    }


@app.get("/environmental/air-quality", tags=["Environment"])
async def get_all_air_quality():
    """Return all cached air quality readings."""
    return list(air_quality_readings.values())


# ---------------------------------------------------------------------------
# Pedestrian Safety Routes
# ---------------------------------------------------------------------------

@app.post("/pedestrian/crossing/register", tags=["Pedestrian Safety"])
async def register_pedestrian_crossing(
    name: str,
    latitude: float,
    longitude: float,
    traffic_signal_id: str,
    accessibility_features: Optional[List[str]] = None,
):
    if traffic_signal_id not in traffic_signals:
        raise HTTPException(status_code=404, detail="Traffic signal not found")
    location = {"latitude": latitude, "longitude": longitude}
    crossing_id = pedestrian_safety_system.register_crossing(
        name=name,
        location=location,
        traffic_signal_id=traffic_signal_id,
        accessibility_features=accessibility_features,
    )
    return {"crossing_id": crossing_id, "status": "registered"}


@app.get("/pedestrian/crossings", tags=["Pedestrian Safety"])
async def get_pedestrian_crossings_list():
    return pedestrian_safety_system.get_all_crossings()


@app.post("/pedestrian/crossing/request", tags=["Pedestrian Safety"])
async def request_pedestrian_crossing(request: PedestrianCrossingRequest):
    result = pedestrian_safety_system.request_crossing(
        request.crossing_id, request.accessibility_mode
    )
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("message", "Crossing not found"))
    return result


@app.post("/pedestrian/crossing/{crossing_id}/activate", tags=["Pedestrian Safety"])
async def activate_pedestrian_crossing(crossing_id: str, background_tasks: BackgroundTasks):
    result = pedestrian_safety_system.activate_crossing(crossing_id)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("message", "Crossing not found"))
    background_tasks.add_task(run_pedestrian_countdown, crossing_id, result.get("crossing_time", 20))
    return result


@app.post("/pedestrian/crossing/{crossing_id}/alert", tags=["Pedestrian Safety"])
async def alert_pedestrian_crossing(crossing_id: str, vehicle_info: Dict):
    result = pedestrian_safety_system.alert_emergency_vehicle(crossing_id, vehicle_info)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("message", "Crossing not found"))
    return result


# ---------------------------------------------------------------------------
# Congestion Prediction & Rerouting Routes
# ---------------------------------------------------------------------------

@app.post("/traffic/segment/register", tags=["Congestion"])
async def register_road_segment(segment: RoadSegmentRequest):
    segment_id = congestion_prediction_system.register_segment(
        name=segment.name,
        start_point=segment.start_point,
        end_point=segment.end_point,
        length=segment.length,
        lanes=segment.lanes,
        speed_limit=segment.speed_limit,
        segment_type=segment.segment_type,
    )
    return {"segment_id": segment_id, "status": "registered"}


@app.post("/traffic/segment/connect", tags=["Congestion"])
async def connect_road_segments(
    segment_id: str, connected_segment_id: str, cost: Optional[float] = None
):
    result = congestion_prediction_system.add_segment_connection(segment_id, connected_segment_id, cost)
    if not result:
        raise HTTPException(status_code=404, detail="One or both segments not found")
    return {"status": "connected", "segment_id": segment_id, "connected_to": connected_segment_id}


@app.post("/traffic/segment/update", tags=["Congestion"])
async def update_road_segment(update: RoadSegmentUpdate):
    result = congestion_prediction_system.update_segment_status(
        update.segment_id, update.vehicle_count, update.current_speed
    )
    if not result:
        raise HTTPException(status_code=404, detail="Segment not found")
    predictions = {}
    for minutes in [15, 30, 60]:
        prediction = congestion_prediction_system.predict_congestion(update.segment_id, minutes)
        if prediction.get("status") != "error":
            predictions[f"{minutes}_min"] = prediction
    return {
        "segment_id": update.segment_id,
        "status": "updated",
        "congestion_predictions": predictions,
    }


@app.post("/traffic/route/find", tags=["Congestion"])
async def find_optimal_route(request: RouteRequest):
    result = congestion_prediction_system.find_optimal_route(
        request.start_segment_id, request.end_segment_id, request.avoid_congestion
    )
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("message", "Route not found"))
    return result


@app.post("/traffic/route/alternatives", tags=["Congestion"])
async def find_alternative_routes(request: RouteRequest):
    result = congestion_prediction_system.suggest_alternate_routes(
        request.start_segment_id, request.end_segment_id
    )
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("message", "Routes not found"))
    return result


@app.get("/traffic/heatmap", tags=["Congestion"])
async def get_traffic_heatmap():
    heatmap_data = congestion_prediction_system.generate_traffic_heatmap_data()
    return {"heatmap_data": heatmap_data}


# ---------------------------------------------------------------------------
# Computer Vision & Vehicle Detection Routes
# ---------------------------------------------------------------------------

@app.post("/vision/process-image", tags=["Computer Vision"])
async def process_traffic_image(file: UploadFile = File(...)):
    """Process a traffic image with YOLOv8 to detect vehicles and congestion."""
    temp_file_path = f"temp_{uuid.uuid4()}.jpg"
    try:
        contents = await file.read()
        with open(temp_file_path, "wb") as f_out:
            f_out.write(contents)
        image = cv2.imread(temp_file_path)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        det = vehicle_detector.detect_vehicles(image)
        for detection in det.get("detections", []):
            x1, y1, x2, y2 = detection["box"]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        result_filename = f"results_{uuid.uuid4()}.jpg"
        result_path = f"app/static/results/{result_filename}"
        cv2.imwrite(result_path, image)
        return {
            "detection_results": det,
            "vehicle_count": det.get("vehicle_count", 0),
            "emergency_vehicles": det.get("emergency_vehicles", []),
            "result_image_url": f"/static/results/{result_filename}",
        }
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


# ---------------------------------------------------------------------------
# Consolidated list endpoints
# ---------------------------------------------------------------------------

@app.get("/pedestrian-crossings", tags=["Pedestrian Safety"])
async def get_pedestrian_crossings_all():
    """Return all cached pedestrian crossings (from sample data)."""
    return list(pedestrian_crossings.values())


@app.get("/road-segments", tags=["Congestion"])
async def get_road_segments():
    """Return all road segments."""
    return list(road_segments.values())


# ---------------------------------------------------------------------------
# Traffic Flow Routes (TomTom)
# ---------------------------------------------------------------------------

@app.get("/api/traffic-flow", tags=["Traffic Flow"])
async def get_traffic_flow(
    lat: float = Query(..., description="Latitude of the location", ge=-90.0, le=90.0),
    lng: float = Query(..., description="Longitude of the location", ge=-180.0, le=180.0),
):
    """
    Fetch real-time traffic flow data for a given coordinate.

    Returns currentSpeed, freeFlowSpeed, congestionPct, and congestionLevel
    (Low / Moderate / High) sourced from the TomTom Traffic Flow API.
    Falls back to simulated data when TOMTOM_API_KEY is not set.
    """
    result = await tomtom_service.get_flow(lat=lat, lng=lng)
    return result


@app.get("/api/traffic-flow/map-data", tags=["Traffic Flow"])
async def get_traffic_flow_map_data():
    """
    Return cached traffic flow data for all monitored world points.
    Used by the interactive world map to render congestion markers.
    Also includes the list of well-known world sample cities.
    """
    cached = tomtom_service.get_all_cached()
    return {
        "points": cached,
        "refresh_interval_seconds": _TOMTOM_REFRESH_SECONDS,
        "timestamp": datetime.now().isoformat(),
        "total": len(cached),
    }


@app.get("/api/traffic-flow/sample-cities", tags=["Traffic Flow"])
async def get_sample_cities():
    """Return the list of pre-defined world sample cities for map initialisation."""
    return {"cities": WORLD_SAMPLE_POINTS}


# ---------------------------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    print("🚦 Smart Traffic Management API starting …")

    # (1) Init SQLite — creates tables if they don't exist
    await db.init_db()

    # (2) Load sample JSON data into memory (fast in-memory queries)
    load_sample_data()

    # (3) Patch in any previously persisted records from SQLite
    await _load_db_into_memory()

    # (4) Launch background tasks
    asyncio.create_task(run_periodic_tasks())
    asyncio.create_task(_openaq_polling_loop())
    asyncio.create_task(_tomtom_polling_loop())

    print("🚦 Ready — visit http://localhost:8000")


async def _load_db_into_memory():
    """Overlay SQLite-persisted records on top of the in-memory sample data."""
    global emergency_vehicles, traffic_signals, intersections, road_segments
    try:
        from app.models.pedestrian_safety import PedestrianCrossing
        # Emergency vehicles
        for v in await db.load_all_vehicles():
            try:
                v["current_location"]["timestamp"] = datetime.fromisoformat(
                    v["current_location"]["timestamp"]
                ) if isinstance(v["current_location"]["timestamp"], str) else v["current_location"]["timestamp"]
                v["last_updated"] = datetime.fromisoformat(v["last_updated"]) if isinstance(v["last_updated"], str) else v["last_updated"]
                for sh in v.get("signal_history", []):
                    if isinstance(sh.get("passed_time"), str):
                        sh["passed_time"] = datetime.fromisoformat(sh["passed_time"])
                emergency_vehicles[v["id"]] = EmergencyVehicle(**v)
            except Exception as exc:
                print(f"[DB] Skip vehicle {v.get('id')}: {exc}")
        # Traffic signals
        for s in await db.load_all_signals():
            try:
                s["location"]["timestamp"] = datetime.fromisoformat(s["location"]["timestamp"]) if isinstance(s["location"]["timestamp"], str) else s["location"]["timestamp"]
                s["last_updated"] = datetime.fromisoformat(s["last_updated"]) if isinstance(s["last_updated"], str) else s["last_updated"]
                traffic_signals[s["id"]] = TrafficSignal(**s)
            except Exception as exc:
                print(f"[DB] Skip signal {s.get('id')}: {exc}")
        # Road segments
        for seg in await db.load_all_segments():
            try:
                road_segments[seg["id"]] = seg
            except Exception as exc:
                print(f"[DB] Skip segment {seg.get('id')}: {exc}")
        print(f"[DB] Overlaid persisted data: {len(emergency_vehicles)} vehicles, "
              f"{len(traffic_signals)} signals, {len(road_segments)} segments")
    except Exception as exc:
        print(f"[DB] Error loading from SQLite: {exc}")


async def _openaq_polling_loop():
    """Poll OpenAQ every N minutes and ingest readings into environmental_monitor."""
    while True:
        try:
            await _refresh_openaq_aqi()
        except Exception as exc:
            print(f"[OpenAQ] Polling error: {exc}")
        await asyncio.sleep(_AQI_REFRESH_MINUTES * 60)


async def _tomtom_polling_loop():
    """
    Refresh TomTom traffic flow data for all world sample cities every 30 s.
    Pre-warms the in-memory cache so the map endpoint always has fresh data.
    """
    # Small initial delay so startup logs remain clean
    await asyncio.sleep(3)
    while True:
        try:
            results = await tomtom_service.get_bulk_flow(WORLD_SAMPLE_POINTS)
            print(f"[TomTom] Refreshed {len(results)} world city flow readings")
        except Exception as exc:
            print(f"[TomTom] Polling error: {exc}")
        await asyncio.sleep(_TOMTOM_REFRESH_SECONDS)


async def _refresh_openaq_aqi() -> Dict[str, Any]:
    """Fetch live Mumbai AQI from OpenAQ and ingest into environmental_monitor + SQLite."""
    from app.models.environmental_monitoring import AirQualityReading as AQR
    raw_readings = await openaq_service.refresh_all_mumbai_aqi()
    ingested = 0
    if raw_readings:
        for r in raw_readings:
            location_id = f"{r['latitude']:.3f}_{r['longitude']:.3f}"
            reading = AQR(
                timestamp=datetime.now(),
                aqi=r["aqi"],
                pm25=r["pm25"],
                pm10=r["pm10"],
                no2=r["no2"],
                o3=r["o3"],
                co=r["co"],
                so2=r["so2"],
                temperature=0.0,   # OpenAQ doesn't always provide temp
                humidity=0.0,
                latitude=r["latitude"],
                longitude=r["longitude"],
                source=r["source"],
            )
            environmental_monitor.add_reading(location_id, reading)
            reading_dict = {
                "location_id": location_id,
                "station_name": r.get("station_name", ""),
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                "aqi": r["aqi"],
                "pm25": r["pm25"],
                "pm10": r["pm10"],
                "no2": r["no2"],
                "o3": r["o3"],
                "co": r["co"],
                "so2": r["so2"],
                "source": r["source"],
                "timestamp": datetime.now().isoformat(),
            }
            await db.save_aqi_reading(reading_dict)
            air_quality_readings[location_id] = reading_dict
            ingested += 1
    else:
        # Fallback: simulate for a representative Mumbai location
        sim = environmental_monitor.simulate_reading(19.076, 72.877, base_aqi=85.0)
        location_id = "19.076_72.877"
        environmental_monitor.add_reading(location_id, sim)
        ingested = 0
    return {"ingested": ingested, "source": "openaq" if raw_readings else "simulation"}


async def run_periodic_tasks():
    """Background task that optimises signals and updates congestion every 5 min."""
    while True:
        try:
            await optimize_all_traffic_signals()
            await update_congestion_predictions()
            await asyncio.sleep(300)
        except Exception as exc:
            print(f"Periodic task error: {exc}")
            await asyncio.sleep(60)


async def optimize_all_traffic_signals():
    for signal_id, signal in traffic_signals.items():
        try:
            new_timing = adaptive_signal_controller.optimize_signal(
                signal_id=signal_id,
                current_status=signal.status,
                vehicle_count=signal.vehicle_count,
                current_timing=signal.cycle_timing,
            )
            signal.cycle_timing = new_timing
            signal.last_updated = datetime.now()
        except Exception as exc:
            print(f"Signal optimisation error ({signal_id}): {exc}")


async def update_congestion_predictions():
    for segment_id, segment in road_segments.items():
        try:
            prediction = congestion_prediction_system.predict_congestion(
                segment_id=segment_id,
                current_congestion=segment.get("congestion_level", 0),
                segment_type=segment.get("segment_type", "arterial"),
            )
            segment["predicted_congestion"] = prediction.get("predicted_level", 0)
            segment["prediction_timestamp"] = datetime.now().isoformat()
        except Exception as exc:
            print(f"Congestion prediction error ({segment_id}): {exc}")


# ---------------------------------------------------------------------------
# Live AQI API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/aqi/live", tags=["AQI Live"])
async def get_live_aqi():
    """Manually trigger an OpenAQ refresh and return the latest Mumbai AQI data."""
    result = await _refresh_openaq_aqi()
    latest = await db.load_all_aqi_latest()
    return {
        "refresh": result,
        "stations_updated": len(latest),
        "readings": latest[:20],   # cap at 20 for readability
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/aqi/stations", tags=["AQI Live"])
async def list_aqi_stations():
    """List all known OpenAQ monitoring stations near Mumbai."""
    stations = await openaq_service.get_station_list()
    return {
        "total": len(stations),
        "stations": stations,
        "api_key_configured": bool(os.getenv("OPENAQ_API_KEY")),
    }


@app.get("/api/aqi/history/{location_id}", tags=["AQI Live"])
async def get_aqi_history(location_id: str, hours: int = 24):
    """Return time-series AQI readings for a location from the last N hours (SQLite)."""
    readings = await db.load_recent_aqi(location_id, hours=hours)
    if not readings:
        raise HTTPException(status_code=404, detail="No historical AQI data for this location")
    return {"location_id": location_id, "hours": hours, "count": len(readings), "readings": readings}


# ---------------------------------------------------------------------------
# Database Stats & Export Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/db/stats", tags=["Database"])
async def get_database_stats():
    """Return SQLite table row counts and DB file size."""
    return await db.get_db_stats()


@app.get("/api/db/export", tags=["Database"])
async def export_database():
    """Export all current in-memory data as a JSON download snapshot."""
    return JSONResponse(
        content={
            "exported_at": datetime.now().isoformat(),
            "emergency_vehicles": [json.loads(v.json()) for v in emergency_vehicles.values()],
            "traffic_signals": [json.loads(s.json()) for s in traffic_signals.values()],
            "intersections": [json.loads(i.json()) for i in intersections.values()],
            "road_segments": list(road_segments.values()),
            "air_quality_readings": list(air_quality_readings.values()),
        },
        headers={"Content-Disposition": "attachment; filename=traffic_export.json"},
    )


# ---------------------------------------------------------------------------
# ML / LSTM Endpoints
# ---------------------------------------------------------------------------

class MLPredictRequest(BaseModel):
    segment_ids: Optional[List[str]] = None
    horizon_hours: int = Field(6, ge=1, le=24)


@app.post("/api/ml/train", tags=["ML"])
async def train_lstm_model(background_tasks: BackgroundTasks, days: int = 30, epochs: int = 50):
    """
    Train the LSTM model on synthetic Mumbai traffic data.
    Training runs in the background (~10–30 s on CPU).
    Poll /api/ml/status to check when done.
    """
    async def _train_task():
        try:
            print(f"[LSTM] Generating {days}-day synthetic dataset …")
            records = generate_training_data(days=days)
            print(f"[LSTM] Training for {epochs} epochs …")
            meta = lstm_predictor.train(records, epochs=epochs)
            await db.save_model_metadata(
                model_name="lstm_traffic",
                trained_at=meta["trained_at"],
                accuracy=meta["accuracy"],
                epochs=meta["epochs"],
                samples=meta["samples"],
                model_path=meta["model_path"],
            )
            print("[LSTM] Training complete — model saved.")
        except Exception as exc:
            print(f"[LSTM] Training error: {exc}")

    background_tasks.add_task(_train_task)
    return {
        "message": "LSTM training started in background",
        "days": days,
        "epochs": epochs,
        "status_endpoint": "/api/ml/status",
    }


@app.post("/api/ml/predict", tags=["ML"])
async def predict_congestion(request: MLPredictRequest):
    """
    Predict traffic congestion for the next N hours using the LSTM model.
    Uses recent road segment data as the input sequence.
    Falls back to the heuristic predictor if LSTM is not yet trained.
    """
    # Build an input sequence from current road segment states
    sequence = []
    target_segments = request.segment_ids or list(road_segments.keys())[:5]

    for seg_id in target_segments:
        seg = road_segments.get(seg_id)
        if seg:
            sequence.append({
                "timestamp": seg.get("timestamp", datetime.now().isoformat()),
                "vehicle_count": seg.get("vehicle_count", 0),
                "congestion_level": seg.get("congestion_level", 0.5),
            })

    if not sequence:
        # No segment data — use generic current-time record
        sequence = [{"timestamp": datetime.now().isoformat(), "vehicle_count": 20, "congestion_level": 0.4}]

    horizon_predictions = lstm_predictor.predict_horizon(sequence, horizon_steps=request.horizon_hours)

    return {
        "horizon_hours": request.horizon_hours,
        "segments_used": target_segments,
        "predictions": [
            {
                "hour_offset": i + 1,
                "predicted_congestion": v,
                "level": "high" if v > 0.7 else "medium" if v > 0.4 else "low",
            }
            for i, v in enumerate(horizon_predictions)
        ],
        "model_trained": lstm_predictor.is_trained,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/ml/status", tags=["ML"])
async def get_ml_status():
    """Return the current LSTM model metadata (trained, accuracy, trained_at)."""
    status = lstm_predictor.get_status()
    db_meta = await db.load_model_metadata("lstm_traffic")
    return {
        "lstm": status,
        "db_metadata": db_meta,
        "random_forest_available": True,   # always as fallback
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)