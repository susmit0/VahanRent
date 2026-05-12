"""
TomTom Traffic Flow Service — async client for live global traffic flow data.

TomTom Traffic Flow API v5 docs:
  https://developer.tomtom.com/traffic-api/documentation/traffic-flow/flow-segment-data

Free tier: 2 500 requests/day at developer.tomtom.com
Set TOMTOM_API_KEY in .env to enable live data; falls back to simulation otherwise.

Congestion formula:
  congestion_pct = (1 - currentSpeed / freeFlowSpeed) * 100
Levels:
  Low      → congestion_pct < 30
  Moderate → 30 ≤ congestion_pct < 70
  High     → congestion_pct ≥ 70
"""

from __future__ import annotations

import os
import random
import asyncio
import httpx
from datetime import datetime, timedelta
from typing import Dict, Optional, Any, List, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOMTOM_BASE_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"

# Cache TTL — don't hammer the API on repeated identical lookups
_CACHE_TTL_SECONDS = 30

# Congestion thresholds (%)
_CONGESTION_LOW_MAX = 30.0
_CONGESTION_MOD_MAX = 70.0

# Sample world cities pre-loaded to populate the world map on startup
WORLD_SAMPLE_POINTS: List[Dict[str, Any]] = [
    {"name": "Mumbai",          "lat": 19.0760,  "lng": 72.8777},
    {"name": "New York",        "lat": 40.7128,  "lng": -74.0060},
    {"name": "London",          "lat": 51.5074,  "lng": -0.1278},
    {"name": "Tokyo",           "lat": 35.6762,  "lng": 139.6503},
    {"name": "Sydney",          "lat": -33.8688, "lng": 151.2093},
    {"name": "São Paulo",       "lat": -23.5505, "lng": -46.6333},
    {"name": "Cairo",           "lat": 30.0444,  "lng": 31.2357},
    {"name": "Berlin",          "lat": 52.5200,  "lng": 13.4050},
    {"name": "Singapore",       "lat": 1.3521,   "lng": 103.8198},
    {"name": "Los Angeles",     "lat": 34.0522,  "lng": -118.2437},
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _congestion_level(pct: float) -> str:
    """Map a congestion percentage to a human-readable level."""
    if pct < _CONGESTION_LOW_MAX:
        return "Low"
    if pct < _CONGESTION_MOD_MAX:
        return "Moderate"
    return "High"


def _cache_key(lat: float, lng: float) -> str:
    """Round coords to 3 dp for cache key (~110 m resolution)."""
    return f"{round(lat, 3)},{round(lng, 3)}"


def _simulate_flow(lat: float, lng: float) -> Dict[str, Any]:
    """
    Generate deterministic-ish simulated traffic flow when no API key is set.
    Uses lat/lon hash so the same location always returns similar values.
    """
    seed = int(abs(lat * 1000) + abs(lng * 1000)) % 100
    random.seed(seed)
    free_flow = random.uniform(40.0, 120.0)
    current = free_flow * random.uniform(0.2, 1.05)
    current = min(current, free_flow)
    congestion_pct = max(0.0, (1 - current / free_flow) * 100)
    return {
        "currentSpeed": round(current, 1),
        "freeFlowSpeed": round(free_flow, 1),
        "congestionPct": round(congestion_pct, 1),
        "congestionLevel": _congestion_level(congestion_pct),
        "source": "simulated",
    }


# ---------------------------------------------------------------------------
# TomTomTrafficService
# ---------------------------------------------------------------------------

class TomTomTrafficService:
    """
    Async client for the TomTom Traffic Flow Segment Data API.

    Usage:
        service = TomTomTrafficService(api_key="...")
        data = await service.get_flow(lat=19.076, lng=72.877)
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key: str = api_key or os.getenv("TOMTOM_API_KEY", "")
        # Cache: key → (timestamp, payload)
        self._cache: Dict[str, Tuple[datetime, Dict[str, Any]]] = {}

    # ── Internal ─────────────────────────────────────────────────────────────

    def _get_cached(self, key: str) -> Optional[Dict[str, Any]]:
        entry = self._cache.get(key)
        if entry and datetime.now() - entry[0] < timedelta(seconds=_CACHE_TTL_SECONDS):
            return entry[1]
        return None

    def _set_cache(self, key: str, payload: Dict[str, Any]) -> None:
        self._cache[key] = (datetime.now(), payload)

    async def _fetch_tomtom(self, lat: float, lng: float) -> Optional[Dict[str, Any]]:
        """Call TomTom Flow Segment Data endpoint and return raw JSON."""
        params = {
            "key": self.api_key,
            "point": f"{lat},{lng}",
            "unit": "KMPH",
            "openLr": "false",
        }
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(TOMTOM_BASE_URL, params=params)
            if resp.status_code == 200:
                return resp.json()
            print(f"[TomTom] HTTP {resp.status_code} for ({lat},{lng}): {resp.text[:200]}")
        except Exception as exc:
            print(f"[TomTom] Request error for ({lat},{lng}): {exc}")
        return None

    # ── Public API ────────────────────────────────────────────────────────────

    async def get_flow(self, lat: float, lng: float) -> Dict[str, Any]:
        """
        Fetch traffic flow data for the given coordinate.

        Returns a dict with:
            latitude, longitude, currentSpeed, freeFlowSpeed,
            congestionPct, congestionLevel, source, timestamp
        """
        key = _cache_key(lat, lng)

        # 1. Check cache first
        cached = self._get_cached(key)
        if cached:
            return {**cached, "cached": True}

        # 2. Simulated fallback if no API key
        if not self.api_key:
            payload = _simulate_flow(lat, lng)
            payload.update({
                "latitude": lat,
                "longitude": lng,
                "timestamp": datetime.now().isoformat(),
                "cached": False,
            })
            self._set_cache(key, payload)
            return payload

        # 3. Live TomTom API call
        raw = await self._fetch_tomtom(lat, lng)
        if raw and "flowSegmentData" in raw:
            fsd = raw["flowSegmentData"]
            current_speed = float(fsd.get("currentSpeed", 0))
            free_flow = float(fsd.get("freeFlowSpeed", 1))
            if free_flow == 0:
                free_flow = 1.0
            congestion_pct = max(0.0, (1 - current_speed / free_flow) * 100)
            payload = {
                "latitude": lat,
                "longitude": lng,
                "currentSpeed": round(current_speed, 1),
                "freeFlowSpeed": round(free_flow, 1),
                "congestionPct": round(congestion_pct, 1),
                "congestionLevel": _congestion_level(congestion_pct),
                "roadName": fsd.get("@version", ""),
                "confidence": fsd.get("confidence", 1.0),
                "source": "tomtom",
                "timestamp": datetime.now().isoformat(),
                "cached": False,
            }
            self._set_cache(key, payload)
            return payload

        # 4. Graceful fallback: simulate if API call failed
        print(f"[TomTom] Falling back to simulation for ({lat},{lng})")
        payload = _simulate_flow(lat, lng)
        payload.update({
            "latitude": lat,
            "longitude": lng,
            "timestamp": datetime.now().isoformat(),
            "cached": False,
        })
        self._set_cache(key, payload)
        return payload

    async def get_bulk_flow(self, points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Concurrently fetch flow data for a list of {name, lat, lng} dicts.
        Returns a list of enriched flow dicts including the location name.
        """
        tasks = [self.get_flow(p["lat"], p["lng"]) for p in points]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        enriched = []
        for point, result in zip(points, results):
            if isinstance(result, Exception):
                print(f"[TomTom] Bulk error for {point.get('name')}: {result}")
                continue
            enriched.append({**result, "name": point.get("name", "Unknown")})
        return enriched

    def get_all_cached(self) -> List[Dict[str, Any]]:
        """Return all currently cached flow readings (for the map data endpoint)."""
        now = datetime.now()
        result = []
        for key, (ts, payload) in self._cache.items():
            age_s = (now - ts).total_seconds()
            result.append({**payload, "age_seconds": round(age_s)})
        return result

    def invalidate_cache(self) -> None:
        """Clear all cached entries (forces fresh fetch on next call)."""
        self._cache.clear()


# ---------------------------------------------------------------------------
# Module-level singleton (imported by main.py)
# ---------------------------------------------------------------------------

tomtom_service = TomTomTrafficService()
