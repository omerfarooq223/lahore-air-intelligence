"""Invert legacy US EPA 2012 PM2.5 AQI breakpoints for Lahore sensor data.

The sensor network records Batch-2 readings as AQI; the historical paired sensor
data indicates the legacy EPA 2012 breakpoints were used for this subindex.
This decoder is for the historical encoded data, not a replacement
for current EPA 2024 guidance. AQI is assumed to be the PM2.5 pollutant subindex.
"""
from math import isfinite, nan

# (AQI lower, AQI upper, PM2.5 lower, PM2.5 upper), PM2.5 in µg/m^3.
US_EPA_PM25_AQI_2012 = (
    (0, 50, 0.0, 12.0),
    (51, 100, 12.1, 35.4),
    (101, 150, 35.5, 55.4),
    (151, 200, 55.5, 150.4),
    (201, 300, 150.5, 250.4),
    (301, 400, 250.5, 350.4),
    (401, 500, 350.5, 500.4),
)


def aqi_to_pm25(aqi: float | int | None) -> float:
    """Estimate PM2.5 from integer-valued PM2.5 AQI; return NaN for missing.

    AQI is rounded, so a precise original concentration is not recoverable.
    Values outside 0..500 are unsupported by this supplied breakpoint table.
    """
    if aqi is None:
        return nan
    value = float(aqi)
    if not isfinite(value) or value == -999:
        return nan
    if not value.is_integer():
        raise ValueError(f'Expected integer AQI index, got {value}')
    for aqi_lo, aqi_hi, pm_lo, pm_hi in US_EPA_PM25_AQI_2012:
        if aqi_lo <= value <= aqi_hi:
            return pm_lo + (value - aqi_lo) * (pm_hi - pm_lo) / (aqi_hi - aqi_lo)
    raise ValueError(f'AQI outside supported range 0..500: {value}')


if __name__ == '__main__':
    assert aqi_to_pm25(0) == 0
    assert aqi_to_pm25(50) == 12.0
    assert aqi_to_pm25(200) == 150.4
    assert aqi_to_pm25(201) == 150.5
    assert aqi_to_pm25(300) == 250.4
    assert aqi_to_pm25(-999) != aqi_to_pm25(-999)  # NaN
    print('Legacy AQI converter self-tests passed')
