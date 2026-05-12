# Smart Traffic Control System — Mumbai

A real-time Smart Traffic Management System built with **FastAPI** backend and an interactive **Leaflet.js** dashboard.

## Features

- 🚦 **Adaptive Signal Timing** — AI-optimised traffic light cycles based on vehicle density  
- 🚑 **Emergency Vehicle Priority** — Automatic green-light corridor for ambulances, fire trucks and police  
- 🛰 **Real-time Tracking** — WebSocket-based live vehicle location updates  
- 🌍 **Global Traffic Flow** — Live congestion data using TomTom Traffic Flow API  
- 🌿 **Environmental Monitoring** — AQI, PM2.5, PM10, NO₂ tracking  
- 🚶 **Pedestrian Safety** — Smart crossings with accessibility support  
- 📈 **Congestion Prediction** — ML-powered route optimisation and heatmap  
- 🎥 **Computer Vision** — YOLOv8 vehicle detection via image upload  

## Quick Start

### 1. Create & activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. API Configuration

Create or edit the `.env` file in the root directory:

```env
OPENAQ_API_KEY=your_openaq_key_here
TOMTOM_API_KEY=your_tomtom_key_here
AQI_REFRESH_INTERVAL_MINUTES=5
DB_PATH=app/data/traffic.db
```

> [!NOTE]
> If keys are left blank, the system will automatically use **simulated data** for demonstration.

### 4. Run the development server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open in browser

| URL | Description |
|-----|-------------|
| <http://localhost:8000> | Live dashboard |
| <http://localhost:8000/docs> | Interactive Swagger API docs |
| <http://localhost:8000/redoc> | ReDoc documentation |
| <http://localhost:8000/api/status> | Health check |
| <http://localhost:8000/api/dashboard-stats> | Live dashboard statistics |

## Project Structure

```
OK/
├── app/
│   ├── main.py                  # FastAPI application & all routes
│   ├── realtime_tracking.py     # WebSocket location tracking
│   ├── models/
│   │   ├── __init__.py          # Model singletons
│   │   ├── traffic_prediction.py
│   │   ├── vehicle_detection.py
│   │   ├── environmental_monitoring.py
│   │   ├── pedestrian_safety.py
│   │   ├── congestion_prediction.py
│   │   ├── computer_vision.py
│   │   └── data/                # Sample JSON data files
│   └── static/
│       └── index.html           # Dashboard frontend
├── requirements.txt
├── yolov8n.pt                   # YOLOv8 nano weights
└── README.md
```

## Key API Endpoints

### System
- `GET /api/status` — health check  
- `GET /api/dashboard-stats` — live counts for dashboard cards  

### Emergency Vehicles
- `POST /emergency-vehicle/register` — register a new vehicle  
- `GET  /emergency-vehicles` — list all vehicles  
- `POST /emergency-vehicle/{id}/update-location` — push live location  
- `POST /emergency-vehicle/{id}/request-priority` — grant green-light priority  

### Traffic Signals
- `GET  /traffic-signals` — list all signals  
- `POST /traffic-signal/register` — add a new signal  
- `POST /traffic-signal/{id}/optimize` — AI-optimise timing  

### Intersections
- `GET  /intersections` — list intersections  
- `POST /intersection/{id}/emergency-priority` — set emergency mode  

### Environment
- `POST /environmental/air-quality` — submit AQI reading  
- `GET  /environmental/air-quality/{location_id}` — get latest reading  
- `GET  /environmental/air-quality` — all readings  

### Congestion & Routing
- `POST /traffic/route/find` — find optimal route  
- `POST /traffic/route/alternatives` — suggest alternate routes  
- `GET  /traffic/heatmap` — congestion heatmap data  

### Computer Vision
- `POST /vision/process-image` — detect vehicles in a traffic image (JPEG/PNG)  

## WebSocket Endpoints

| Endpoint | Description |
|----------|-------------|
| `ws://localhost:8000/ws/track/{vehicle_id}` | Real-time vehicle location |
| `ws://localhost:8000/ws/traffic-signal/{signal_id}` | Real-time signal status |