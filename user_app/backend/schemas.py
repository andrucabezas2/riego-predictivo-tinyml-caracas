"""
schemas.py
==========
Esquemas Pydantic de validacion estricta para la API REST local del invernadero.
Los rangos coinciden exactamente con las validaciones de la PWA y del ESP32.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=32, examples=["operador", "agronomo"])
    pin: str = Field(..., min_length=4, max_length=32, examples=["1234", "2025"])


class ManualIrrigateRequest(BaseModel):
    duration_sec: int = Field(..., ge=5, le=600)


class ModeChangeRequest(BaseModel):
    mode: str = Field(..., pattern="^(AUTO_TINYML|MANUAL|MAINTENANCE)$")


class EmergencyRequest(BaseModel):
    active: bool


class ConfigUpdateRequest(BaseModel):
    crop_name: Optional[str] = Field(None, min_length=2, max_length=60)
    soil_opt_min: Optional[float] = Field(None, ge=25.0, le=80.0)
    soil_opt_max: Optional[float] = Field(None, ge=40.0, le=92.0)
    soil_critical: Optional[float] = Field(None, ge=15.0, le=65.0)
    hysteresis_pct: Optional[float] = Field(None, ge=0.5, le=10.0)
    drip_flow_l_min: Optional[float] = Field(None, ge=0.2, le=20.0)
    max_irrigation_sec: Optional[int] = Field(None, ge=15, le=600)
    bed_area_m2: Optional[float] = Field(None, ge=0.2, le=500.0)
    root_depth_cm: Optional[float] = Field(None, ge=5.0, le=80.0)
    adc_dry: Optional[int] = Field(None, ge=500, le=4095)
    adc_wet: Optional[int] = Field(None, ge=100, le=3800)


class ScenarioRequest(BaseModel):
    scenario: str = Field(
        ...,
        pattern="^(hot_dry_day|cloudy_humid_day|power_outage_2h|soil_sensor_fault|internet_outage|recover_normal)$",
    )


class RetrainRequest(BaseModel):
    source: str = Field("baseline_dataset", pattern="^(uploaded_csv|local_db|baseline_dataset)$")
    csv_content: Optional[str] = None
    epochs: int = Field(25, ge=5, le=60)
    force_replace: bool = False


class DeployEsp32Request(BaseModel):
    esp32_ip: str = Field("192.168.4.1", min_length=7, max_length=64)
    admin_pin: str = Field("2025", min_length=4, max_length=32)
