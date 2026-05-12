"""
Synthetic Mumbai traffic data generator.

Generates realistic 30-day hourly traffic records for training the LSTM model.
Mumbai-specific patterns:
  • Rush hours: 7–10 AM and 5–8 PM (Mon–Fri peak; weekends ~60 % of weekday)
  • Night-time (11 PM – 5 AM): very sparse traffic
  • Random rain events (15 % chance per day): adds 20–35 % congestion spike
  • Monsoon months (Jun–Sep): higher base congestion
"""

import math
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any


# ---------------------------------------------------------------------------
# Mumbai road segment reference data
# ---------------------------------------------------------------------------

MUMBAI_SEGMENTS = [
    {"id": "seg_001", "name": "Western Express Highway",  "speed_limit": 80, "lanes": 6},
    {"id": "seg_002", "name": "Eastern Express Highway",  "speed_limit": 80, "lanes": 6},
    {"id": "seg_003", "name": "Bandra-Worli Sea Link",    "speed_limit": 80, "lanes": 4},
    {"id": "seg_004", "name": "CST Road",                 "speed_limit": 50, "lanes": 4},
    {"id": "seg_005", "name": "LBS Marg",                 "speed_limit": 60, "lanes": 4},
    {"id": "seg_006", "name": "Andheri-Kurla Road",       "speed_limit": 50, "lanes": 4},
    {"id": "seg_007", "name": "Sion-Panvel Highway",      "speed_limit": 80, "lanes": 6},
    {"id": "seg_008", "name": "S.V. Road",                "speed_limit": 50, "lanes": 4},
    {"id": "seg_009", "name": "Tulsi Pipe Road",          "speed_limit": 50, "lanes": 2},
    {"id": "seg_010", "name": "P. D'Mello Road",          "speed_limit": 40, "lanes": 2},
]


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

def _base_congestion(hour: int, weekday: int, is_monsoon: bool) -> float:
    """Return base congestion (0–1) for a given hour and weekday."""
    is_weekend = weekday >= 5

    # Baseline traffic curve (0–1 over 24 hours)
    if 0 <= hour < 5:
        base = 0.05
    elif hour == 5:
        base = 0.10
    elif hour == 6:
        base = 0.30
    elif 7 <= hour <= 9:
        base = 0.85   # Morning peak
    elif 10 <= hour <= 11:
        base = 0.55
    elif 12 <= hour <= 14:
        base = 0.50
    elif 15 <= hour <= 16:
        base = 0.60
    elif 17 <= hour <= 19:
        base = 0.90   # Evening peak
    elif hour == 20:
        base = 0.70
    elif hour == 21:
        base = 0.50
    elif hour == 22:
        base = 0.30
    else:  # 23
        base = 0.15

    if is_weekend:
        # Weekends: peaks are smaller, shift slightly later
        weekend_factor = {
            7: 0.55, 8: 0.60, 9: 0.65,
            17: 0.70, 18: 0.75, 19: 0.70,
        }.get(hour, 0.65)
        base *= weekend_factor

    if is_monsoon:
        base = min(1.0, base * 1.20)   # 20 % bump in monsoon months

    return base


def generate_training_data(
    days: int = 30,
    start_date: datetime = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Generate a synthetic 30-day hourly traffic dataset for all Mumbai segments.

    Returns
    -------
    List of dicts, each representing one hourly observation.
    Each dict has the keys expected by LSTMTrafficPredictor.train():
      timestamp, vehicle_count, speed_kmh, congestion_level,
      is_weekend, segment_id, segment_name
    """
    random.seed(seed)
    if start_date is None:
        start_date = datetime.now() - timedelta(days=days)

    records: List[Dict[str, Any]] = []
    current = start_date.replace(minute=0, second=0, microsecond=0)

    # Pre-generate rain event days (15 % chance each day)
    total_hours = days * 24
    rain_days = set(
        random.randint(0, days - 1)
        for _ in range(int(days * 0.15))
    )

    for seg in MUMBAI_SEGMENTS:
        for hour_offset in range(total_hours):
            ts = current + timedelta(hours=hour_offset)
            day_idx = hour_offset // 24

            is_monsoon = 6 <= ts.month <= 9
            is_rain = day_idx in rain_days
            weekday = ts.weekday()

            # Compute congestion
            base = _base_congestion(ts.hour, weekday, is_monsoon)
            noise = random.gauss(0, 0.04)
            rain_spike = random.uniform(0.15, 0.30) if is_rain and ts.hour in range(7, 20) else 0.0
            congestion = max(0.0, min(1.0, base + noise + rain_spike))

            # Derive vehicle count (max capacity ~180 veh/hour for 4-lane segment)
            capacity = seg["lanes"] * 45
            vehicle_count = int(congestion * capacity + random.gauss(0, 3))
            vehicle_count = max(0, vehicle_count)

            # Derive speed (inverse of congestion, bounded by speed limit)
            speed_factor = 1.0 - (congestion * 0.75)  # maintain min ~25 % of limit
            speed_kmh = round(seg["speed_limit"] * max(0.2, speed_factor) + random.gauss(0, 2), 1)

            records.append({
                "timestamp": ts.isoformat(),
                "segment_id": seg["id"],
                "segment_name": seg["name"],
                "vehicle_count": vehicle_count,
                "speed_kmh": speed_kmh,
                "congestion_level": round(congestion, 4),
                "is_weekend": int(weekday >= 5),
                "is_rain": int(is_rain),
                "is_monsoon": int(is_monsoon),
                "hour": ts.hour,
                "day_of_week": weekday,
            })

    records.sort(key=lambda r: r["timestamp"])
    print(f"[DataGen] Generated {len(records)} training records ({days} days × {len(MUMBAI_SEGMENTS)} segments)")
    return records


def generate_quick_dataset(samples: int = 1000) -> List[Dict[str, Any]]:
    """
    Faster version: generates `samples` records for a single generic segment.
    Useful for quick integration testing.
    """
    days = math.ceil(samples / 24) + 1
    all_records = generate_training_data(days=days, seed=99)
    # All from a single segment to keep it simple
    single_seg = [r for r in all_records if r["segment_id"] == "seg_001"]
    return single_seg[:samples]
