"""Pure-CPU deterministic rule fallback for fault-tolerant ETA serving."""

from __future__ import annotations

import logging
from typing import Mapping

logger = logging.getLogger(__name__)

# Conservative average speeds (mph) for NYC taxi zones and rush hours when lookup is absent
DEFAULT_FALLBACK_SPEED_MPH: float = 15.0
AIRPORT_LOCATION_IDS: frozenset[int] = frozenset({132, 138})
AIRPORT_FALLBACK_SPEED_MPH: float = 24.0
RUSH_HOUR_SPEED_FACTOR: float = 0.85


def cpu_rule_fallback(
    trip_distance: float,
    pu_location_id: int | None = None,
    do_location_id: int | None = None,
    pickup_hour: int | None = None,
    zone_speed_lookup: Mapping[tuple[int, int], float] | None = None,
    pu_speed_lookup: Mapping[int, float] | None = None,
    default_speed_mph: float = DEFAULT_FALLBACK_SPEED_MPH,
) -> float:
    """Compute a fast pure-CPU fallback ETA in minutes without ML model inference.

    Priority for speed estimation:
    1. Precomputed historical route speed `(PULocationID, DOLocationID)` if provided.
    2. Precomputed pickup zone speed `PULocationID` if provided.
    3. Airport express heuristic (24 mph) if pickup or dropoff is JFK/LGA.
    4. Global default speed (`15.0 mph`), adjusted slightly during peak rush hours.

    Returns:
        Estimated trip duration in minutes, clamped to `[1.0, 180.0]`.
    """
    speed_mph = default_speed_mph

    if (
        zone_speed_lookup is not None
        and pu_location_id is not None
        and do_location_id is not None
        and (pu_location_id, do_location_id) in zone_speed_lookup
    ):
        speed_mph = float(zone_speed_lookup[(pu_location_id, do_location_id)])
    elif pu_speed_lookup is not None and pu_location_id is not None and pu_location_id in pu_speed_lookup:
        speed_mph = float(pu_speed_lookup[pu_location_id])
    elif (pu_location_id in AIRPORT_LOCATION_IDS) or (do_location_id in AIRPORT_LOCATION_IDS):
        speed_mph = AIRPORT_FALLBACK_SPEED_MPH
    elif pickup_hour is not None and pickup_hour in (8, 9, 17, 18, 19):
        speed_mph = default_speed_mph * RUSH_HOUR_SPEED_FACTOR

    safe_speed_mph = max(speed_mph, 3.0)
    safe_distance = max(float(trip_distance), 0.05)
    eta_minutes = (safe_distance / safe_speed_mph) * 60.0
    return float(max(1.0, min(180.0, round(eta_minutes, 3))))
