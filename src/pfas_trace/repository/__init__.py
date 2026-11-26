"""Repositories: the only code that knows table names and where data lives."""

from pfas_trace.repository.facilities import FacilityRepository
from pfas_trace.repository.predictions import PredictionRepository

__all__ = ["FacilityRepository", "PredictionRepository"]
