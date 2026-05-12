"""
SQLite async database module.

Uses aiosqlite for non-blocking I/O so the FastAPI event loop is never blocked.
The DB file is created automatically on first startup.

Schema
------
  emergency_vehicles   — all registered emergency vehicles (JSON blob + indexed fields)
  traffic_signals      — signal state + cycle timing (JSON blob)
  air_quality_readings — time-series AQI data (indexed by location + timestamp)
  road_segments        — road segment data + congestion level (JSON blob)
  intersections        — intersection config (JSON blob)
"""

import json
import os
import aiosqlite
from datetime import datetime
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DB_PATH: str = os.getenv("DB_PATH", "app/data/traffic.db")

# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_CREATE_TABLES = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS emergency_vehicles (
    id              TEXT PRIMARY KEY,
    vehicle_number  TEXT NOT NULL,
    vehicle_type    TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'active',
    priority_level  INTEGER NOT NULL DEFAULT 1,
    driver_name     TEXT,
    destination     TEXT,
    last_updated    TEXT NOT NULL,
    data_json       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS traffic_signals (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'red',
    intersection_id TEXT,
    vehicle_count   INTEGER DEFAULT 0,
    last_updated    TEXT NOT NULL,
    data_json       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS intersections (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    last_updated    TEXT NOT NULL,
    data_json       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS air_quality_readings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    location_id     TEXT NOT NULL,
    station_name    TEXT,
    latitude        REAL,
    longitude       REAL,
    aqi             REAL,
    pm25            REAL,
    pm10            REAL,
    no2             REAL,
    o3              REAL,
    co              REAL,
    so2             REAL,
    source          TEXT,
    timestamp       TEXT NOT NULL,
    data_json       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_aqi_location_time
    ON air_quality_readings(location_id, timestamp);

CREATE TABLE IF NOT EXISTS road_segments (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    segment_type    TEXT,
    congestion_level REAL DEFAULT 0.0,
    vehicle_count   INTEGER DEFAULT 0,
    last_updated    TEXT NOT NULL,
    data_json       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ml_model_metadata (
    model_name      TEXT PRIMARY KEY,
    trained_at      TEXT,
    accuracy        REAL,
    epochs          INTEGER,
    samples         INTEGER,
    model_path      TEXT
);
"""

# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

async def init_db() -> None:
    """Create the database file and all tables if they don't already exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(_CREATE_TABLES)
        await db.commit()
    print(f"[DB] Initialised SQLite database at '{DB_PATH}'")


# ---------------------------------------------------------------------------
# Emergency Vehicles
# ---------------------------------------------------------------------------

async def save_vehicle(vehicle_dict: Dict[str, Any]) -> None:
    """Insert or replace an emergency vehicle record."""
    data_json = json.dumps(vehicle_dict, default=str)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT OR REPLACE INTO emergency_vehicles
                (id, vehicle_number, vehicle_type, status, priority_level,
                 driver_name, destination, last_updated, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                vehicle_dict["id"],
                vehicle_dict.get("vehicle_number", ""),
                vehicle_dict.get("type", "unknown"),
                vehicle_dict.get("status", "active"),
                vehicle_dict.get("priority_level", 1),
                vehicle_dict.get("driver_name", ""),
                vehicle_dict.get("destination", ""),
                vehicle_dict.get("last_updated", datetime.now().isoformat()),
                data_json,
            ),
        )
        await db.commit()


async def load_all_vehicles() -> List[Dict[str, Any]]:
    """Load all emergency vehicles from the database."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT data_json FROM emergency_vehicles") as cursor:
            rows = await cursor.fetchall()
    return [json.loads(row["data_json"]) for row in rows]


async def update_vehicle_location(vehicle_id: str, vehicle_dict: Dict[str, Any]) -> None:
    """Update location + last_updated for an existing vehicle."""
    await save_vehicle(vehicle_dict)  # INSERT OR REPLACE handles the update


# ---------------------------------------------------------------------------
# Traffic Signals
# ---------------------------------------------------------------------------

async def save_signal(signal_dict: Dict[str, Any]) -> None:
    """Insert or replace a traffic signal record."""
    data_json = json.dumps(signal_dict, default=str)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT OR REPLACE INTO traffic_signals
                (id, name, status, intersection_id, vehicle_count, last_updated, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                signal_dict["id"],
                signal_dict.get("name", ""),
                signal_dict.get("status", "red"),
                signal_dict.get("intersection_id"),
                signal_dict.get("vehicle_count", 0),
                signal_dict.get("last_updated", datetime.now().isoformat()),
                data_json,
            ),
        )
        await db.commit()


async def load_all_signals() -> List[Dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT data_json FROM traffic_signals") as cursor:
            rows = await cursor.fetchall()
    return [json.loads(row["data_json"]) for row in rows]


# ---------------------------------------------------------------------------
# Intersections
# ---------------------------------------------------------------------------

async def save_intersection(intersection_dict: Dict[str, Any]) -> None:
    data_json = json.dumps(intersection_dict, default=str)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT OR REPLACE INTO intersections (id, name, last_updated, data_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                intersection_dict["id"],
                intersection_dict.get("name", ""),
                intersection_dict.get("last_optimization", datetime.now().isoformat()),
                data_json,
            ),
        )
        await db.commit()


async def load_all_intersections() -> List[Dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT data_json FROM intersections") as cursor:
            rows = await cursor.fetchall()
    return [json.loads(row["data_json"]) for row in rows]


# ---------------------------------------------------------------------------
# Air Quality Readings
# ---------------------------------------------------------------------------

async def save_aqi_reading(reading_dict: Dict[str, Any]) -> None:
    """Append an air quality reading (time-series, never replaced)."""
    data_json = json.dumps(reading_dict, default=str)
    location_id = reading_dict.get("location_id", "unknown")
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO air_quality_readings
                (location_id, station_name, latitude, longitude,
                 aqi, pm25, pm10, no2, o3, co, so2, source, timestamp, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                location_id,
                reading_dict.get("station_name", ""),
                reading_dict.get("latitude", 0.0),
                reading_dict.get("longitude", 0.0),
                reading_dict.get("aqi", 0.0),
                reading_dict.get("pm25", 0.0),
                reading_dict.get("pm10", 0.0),
                reading_dict.get("no2", 0.0),
                reading_dict.get("o3", 0.0),
                reading_dict.get("co", 0.0),
                reading_dict.get("so2", 0.0),
                reading_dict.get("source", ""),
                reading_dict.get("timestamp", datetime.now().isoformat()),
                data_json,
            ),
        )
        await db.commit()


async def load_recent_aqi(location_id: str, hours: int = 24) -> List[Dict[str, Any]]:
    """Load AQI readings for a location from the last N hours."""
    cutoff = (datetime.now() - __import__("datetime").timedelta(hours=hours)).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT data_json FROM air_quality_readings
            WHERE location_id = ? AND timestamp >= ?
            ORDER BY timestamp DESC
            """,
            (location_id, cutoff),
        ) as cursor:
            rows = await cursor.fetchall()
    return [json.loads(row["data_json"]) for row in rows]


async def load_all_aqi_latest() -> List[Dict[str, Any]]:
    """Load the single most-recent reading per location."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT data_json FROM air_quality_readings
            WHERE id IN (
                SELECT MAX(id) FROM air_quality_readings GROUP BY location_id
            )
            ORDER BY timestamp DESC
            """
        ) as cursor:
            rows = await cursor.fetchall()
    return [json.loads(row["data_json"]) for row in rows]


# ---------------------------------------------------------------------------
# Road Segments
# ---------------------------------------------------------------------------

async def save_road_segment(segment_dict: Dict[str, Any]) -> None:
    data_json = json.dumps(segment_dict, default=str)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT OR REPLACE INTO road_segments
                (id, name, segment_type, congestion_level, vehicle_count,
                 last_updated, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                segment_dict["id"],
                segment_dict.get("name", ""),
                segment_dict.get("segment_type", "local"),
                segment_dict.get("congestion_level", 0.0),
                segment_dict.get("vehicle_count", 0),
                segment_dict.get("timestamp", datetime.now().isoformat()),
                data_json,
            ),
        )
        await db.commit()


async def load_all_segments() -> List[Dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT data_json FROM road_segments") as cursor:
            rows = await cursor.fetchall()
    return [json.loads(row["data_json"]) for row in rows]


# ---------------------------------------------------------------------------
# ML Model Metadata
# ---------------------------------------------------------------------------

async def save_model_metadata(
    model_name: str,
    trained_at: str,
    accuracy: float,
    epochs: int,
    samples: int,
    model_path: str,
) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT OR REPLACE INTO ml_model_metadata
                (model_name, trained_at, accuracy, epochs, samples, model_path)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (model_name, trained_at, accuracy, epochs, samples, model_path),
        )
        await db.commit()


async def load_model_metadata(model_name: str) -> Optional[Dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM ml_model_metadata WHERE model_name = ?", (model_name,)
        ) as cursor:
            row = await cursor.fetchone()
    if row:
        return dict(row)
    return None


# ---------------------------------------------------------------------------
# Stats helper (for /api/db/stats endpoint)
# ---------------------------------------------------------------------------

async def get_db_stats() -> Dict[str, Any]:
    """Return row counts per table and the DB file size."""
    tables = [
        "emergency_vehicles",
        "traffic_signals",
        "intersections",
        "air_quality_readings",
        "road_segments",
        "ml_model_metadata",
    ]
    counts: Dict[str, int] = {}
    async with aiosqlite.connect(DB_PATH) as db:
        for tbl in tables:
            async with db.execute(f"SELECT COUNT(*) FROM {tbl}") as cur:
                row = await cur.fetchone()
                counts[tbl] = row[0] if row else 0

    size_bytes = os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0
    return {
        "db_path": DB_PATH,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024, 1),
        "table_counts": counts,
        "timestamp": datetime.now().isoformat(),
    }
