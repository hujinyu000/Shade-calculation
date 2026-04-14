#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Urban Shade

Minimal three-stage urban shade pipeline:
- `config`: repository-relative configuration
- `main`: pipeline entry point for DSM -> LUT -> Shade
- `dsm`: DSM construction from DEM, buildings, and CHM
- `lut`: horizon-angle lookup-table generation
- `shade`: time-aware shade computation and aggregation
- `utils`: shared helpers for dates, GPU checks, and file writes
"""

__all__ = [
    "config",
]
