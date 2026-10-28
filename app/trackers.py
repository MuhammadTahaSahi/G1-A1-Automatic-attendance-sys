"""Allowlisted, independently runnable SG4 profiles; no recognition imports."""
import json
from .common import ROOT

DEFAULT_TRACKER='observation'
TRACKER_CONFIGS={
    'observation': ROOT/'modules/sg4_tracking/config/observation.json',
    'legacy': ROOT/'modules/sg4_tracking/config/default.json',
    # Observation association plus opt-in SG4 re-entry identity memory.
    'reentry': ROOT/'modules/sg4_tracking/config/observation_reentry.json',
}
TRACKER_ALGORITHMS={'observation':'observation','legacy':'legacy','reentry':'observation'}


def validate_tracker(value):
    if not isinstance(value,str) or value not in TRACKER_CONFIGS:
        raise ValueError('Choose Observation tracker, Observation + re-entry memory or Legacy tracker')
    return value


def tracker_config(value):
    path=TRACKER_CONFIGS[validate_tracker(value)]
    return json.loads(path.read_text(encoding='utf-8'))
