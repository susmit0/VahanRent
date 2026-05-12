"""
OpenAQ v3 API Service — async client for live Mumbai AQI data.

OpenAQ v3 docs: https://docs.openaq.org/
Free API key: https://openaq.org/developers

Mumbai bounding box: lat 18.8–19.3, lon 72.7–73.1
"""

import os
import asyncio
import httpx
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any

# ── Import inside function to avoid circular imports ──────────────────────────
# AirQualityReading is imported where needed.


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OPENAQ_BASE_URL = "https://api.openaq.org/v3"

# Approximate bounding box for Greater Mumbai
MUMBAI_BBOX = {
    "lat_min": 18.85,
    "lat_max": 19.30,
    "lon_min": 72.75,
    "lon_max": 72.98,
}

# Named monitoring stations (known OpenAQ location IDs for Mumbai)
# Fallback list — the service also discovers stations dynamically
MUMBAI_KNOWN_STATIONS: List[Dict[str, Any]] = [
    {"id": 8118,  "name": "Bandra",         "lat": 19.0596, "lon": 72.8295},
    {"id": 8119,  "name": "Borivali",        "lat": 19.2288, "lon": 72.8564},
    {"id": 8120,  "name": "Chembur",         "lat": 19.0522, "lon": 72.9005},
    {"id": 8121,  "name": "Colaba",          "lat": 18.9064, "lon": 72.8150},
    {"id": 8122,  "name": "Kurla",           "lat": 19.0728, "lon": 72.8826},
    {"id": 8123,  "name": "Mazgaon",         "lat": 18.9717, "lon": 72.8438},
    {"id": 8124,  "name": "Sion",            "lat": 19.0390, "lon": 72.8619},
    {"id": 8125,  "name": "Worli",           "lat": 19.0176, "lon": 72.8178},
    {"id": 8683,  "name": "Andheri",         "lat": 19.1136, "lon": 72.8697},
    {"id": 8684,  "name": "Mulund",          "lat": 19.1740, "lon": 72.9570},
]

# Parameters we care about (OpenAQ parameter names)
TARGET_PARAMS = {"pm25", "pm10", "no2", "o3", "co", "so2"}


# ---------------------------------------------------------------------------
# OpenAQService
# ---------------------------------------------------------------------------

class OpenAQService:
    """
    Async client for the OpenAQ v3 REST API.

    Usage:
        service = OpenAQService(api_key="...")
        readings = await service.refresh_all_mumbai_aqi()
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAQ_API_KEY", "")
        self._stations: List[Dict[str, Any]] = []
        self._last_station_fetch: Optional[datetime] = None
        self._headers = {"X-API-Key": self.api_key} if self.api_key else {}

    # ── Internal helpers ────────────────────────────────────────────────────

    async def _get(self, path: str, params: Dict = None) -> Optional[Dict]:
        """Perform an async GET against the OpenAQ v3 API."""
        if not self.api_key:
            return None
        url = f"{OPENAQ_BASE_URL}{path}"
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(url, headers=self._headers, params=params or {})
            if resp.status_code == 200:
                return resp.json()
            print(f"[OpenAQ] HTTP {resp.status_code} for {path}: {resp.text[:200]}")
        except Exception as exc:
            print(f"[OpenAQ] Request error for {path}: {exc}")
        return None

    # ── Public API ──────────────────────────────────────────────────────────

    async def fetch_mumbai_stations(self, force: bool = False) -> List[Dict[str, Any]]:
        """
        Discover OpenAQ monitoring stations inside the Mumbai bounding box.
        Results are cached for 1 hour. Falls back to MUMBAI_KNOWN_STATIONS if
        the API key is missing or the request fails.
        """
        # Cache for 1 hour
        if (
            not force
            and self._stations
            and self._last_station_fetch
            and datetime.now() - self._last_station_fetch < timedelta(hours=1)
        ):
            return self._stations

        data = await self._get(
            "/locations",
            params={
                "bbox": (
                    f"{MUMBAI_BBOX['lon_min']},{MUMBAI_BBOX['lat_min']},"
                    f"{MUMBAI_BBOX['lon_max']},{MUMBAI_BBOX['lat_max']}"
                ),
                "limit": 50,
                "page": 1,
            },
        )

        if data and "results" in data and data["results"]:
            self._stations = [
                {
                    "id": loc["id"],
                    "name": loc.get("name", f"Station {loc['id']}"),
                    "lat": loc["coordinates"]["latitude"],
                    "lon": loc["coordinates"]["longitude"],
                }
                for loc in data["results"]
                if loc.get("coordinates")
            ]
            self._last_station_fetch = datetime.now()
            print(f"[OpenAQ] Discovered {len(self._stations)} Mumbai stations")
        else:
            # Graceful fallback
            self._stations = MUMBAI_KNOWN_STATIONS
            print(f"[OpenAQ] Using {len(self._stations)} fallback Mumbai stations")

        return self._stations

    async def fetch_latest_readings(self, location_id: int) -> Dict[str, float]:
        """
        Fetch the most recent sensor readings for a given OpenAQ location_id.

        Returns dict like: {"pm25": 45.2, "pm10": 78.1, "no2": 22.0, ...}
        All missing parameters default to 0.0.
        """
        data = await self._get(f"/locations/{location_id}/sensors")
        result: Dict[str, float] = {p: 0.0 for p in TARGET_PARAMS}

        if not data or "results" not in data:
            return result

        for sensor in data["results"]:
            param = sensor.get("parameter", {}).get("name", "").lower()
            if param in TARGET_PARAMS:
                value = sensor.get("latest", {}).get("value")
                if value is not None:
                    result[param] = float(value)

        return result

    async def refresh_all_mumbai_aqi(self) -> List[Dict[str, Any]]:
        """
        Refresh AQI data for all Mumbai stations.

        Returns a list of dicts ready to be converted to AirQualityReading objects.
        If API key is not set, returns an empty list (caller should use simulation).
        """
        if not self.api_key:
            print("[OpenAQ] No API key — skipping live fetch, using simulation.")
            return []

        stations = await self.fetch_mumbai_stations()
        readings: List[Dict[str, Any]] = []

        # Fetch all stations concurrently
        tasks = [self.fetch_latest_readings(s["id"]) for s in stations]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for station, sensor_data in zip(stations, results):
            if isinstance(sensor_data, Exception):
                print(f"[OpenAQ] Error for station {station['name']}: {sensor_data}")
                continue
            if not isinstance(sensor_data, dict):
                continue

            # Build a reading dict (to be hydrated as AirQualityReading by the caller)
            readings.append({
                "station_id": station["id"],
                "station_name": station["name"],
                "latitude": station["lat"],
                "longitude": station["lon"],
                "pm25": sensor_data.get("pm25", 0.0),
                "pm10": sensor_data.get("pm10", 0.0),
                "no2": sensor_data.get("no2", 0.0),
                "o3": sensor_data.get("o3", 0.0),
                "co": sensor_data.get("co", 0.0),
                "so2": sensor_data.get("so2", 0.0),
                # AQI is not directly from OpenAQ V3 — we derive it from PM2.5
                "aqi": _pm25_to_aqi(sensor_data.get("pm25", 0.0)),
                "source": f"openaq_station_{station['id']}",
                "fetched_at": datetime.now().isoformat(),
            })

        print(f"[OpenAQ] Fetched {len(readings)} station readings for Mumbai")
        return readings

    async def get_station_list(self) -> List[Dict[str, Any]]:
        """Public method to list all known Mumbai stations (for the /api/aqi/stations endpoint)."""
        return await self.fetch_mumbai_stations()


# ---------------------------------------------------------------------------
# AQI Calculation Utility (US EPA standard, PM2.5 based)
# ---------------------------------------------------------------------------

def _pm25_to_aqi(pm25: float) -> float:
    """
    Convert PM2.5 concentration (μg/m³) to US AQI.
    Uses the standard EPA breakpoints.
    """
    breakpoints = [
        # (C_lo, C_hi, I_lo, I_hi)
        (0.0,   12.0,   0,   50),
        (12.1,  35.4,  51,  100),
        (35.5,  55.4, 101,  150),
        (55.5, 150.4, 151,  200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ]
    pm25 = max(0.0, pm25)
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= pm25 <= c_hi:
            return round(((i_hi - i_lo) / (c_hi - c_lo)) * (pm25 - c_lo) + i_lo, 1)
    return 500.0  # Hazardous cap


# ---------------------------------------------------------------------------
# Module-level singleton (imported by main.py)
# ---------------------------------------------------------------------------

openaq_service = OpenAQService()
