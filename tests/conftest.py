"""Test-session set-up: hermetic GDAL/PROJ data."""

import os

# A PROJ_LIB / PROJ_DATA / GDAL_DATA variable set globally by another GIS stack
# (PostGIS, OSGeo4W) makes the rasterio wheel load an incompatible proj.db and
# fail to resolve EPSG codes. The tests must use the data bundled with the
# wheels, so the variables are dropped before rasterio is first imported.
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)
