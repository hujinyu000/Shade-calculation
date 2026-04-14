# Urban Shade

Urban Shade is an open-source pipeline for city-scale shadow analysis based on
terrain, buildings, vegetation, and solar geometry. The workflow has three
stages: `DSM`, which builds a digital surface model from DEM, building, and
canopy inputs; `LUT`, which computes horizon-angle lookup tables across
azimuths; and `Shade`, which evaluates time-varying solar obstruction and
aggregates shade ratios to the target output grid. The code is designed for
batch processing of urban tiles and supports both CPU execution and optional
CUDA-based acceleration. Each stage can be run independently or as a full
pipeline, and the main outputs are DSM rasters, LUT Zarr stores, and
time-resolved shade datasets for downstream urban climate, radiation, and
exposure analyses. Repository defaults are publication-friendly: paths are
relative, machine-specific settings have been removed, and outputs are written
to standardized directories.

## Contact

Hu Jinyu  
Department of Environmental Science and Engineering, Fudan University  
Email: hujy24@m.fudan.edu.cn

## Repository Layout

The code expects a structure similar to:

```text
urban_shade/
|-- __init__.py
|-- config.py
|-- main.py
|-- dsm.py
|-- lut.py
|-- shade.py
|-- utils.py
|-- data/
|   |-- DEM/
|   |   `-- DEM.tif
|   |-- CHM/
|   |-- LoD1/
|   |-- boundary/
|   |   `-- net/
|   |       |-- net_c.shp
|   |       `-- net_c_bf.shp
|   |-- index/
|   |   |-- dem_nid_index2km.csv
|   |   |-- chm_nid_index2km.csv
|   |   `-- lod1_nid_index.json
|   `-- lod1_crs_index.json
`-- outputs/
```

If your data live elsewhere, use environment variables such as
`URBAN_SHADE_BASE_DIR`, `URBAN_SHADE_OUTPUT_DIR`, `URBAN_SHADE_NET_SHP`, or
edit the defaults in [config.py](config.py).

## Requirements

- Python 3.9+
- `numpy`
- `pandas`
- `rasterio`
- `geopandas`
- `shapely`
- `pyproj`
- `zarr`
- `numcodecs`
- `pysolar`
- `pytz`
- `tqdm`
- `numba` for GPU execution

Example installation:

```bash
pip install -r requirements.txt
```

CUDA is optional. If CUDA is unavailable, the pipeline falls back to CPU code
for the stages that support it.

## Configuration

This project is configuration-driven. It does not use a command-line argument
parser. Before running the pipeline, update [config.py](config.py)
to match your dataset and task.

Important fields:

- `TASK`: one of `dsm`, `lut`, `shade`, or `all`
- `NID`: single target grid ID
- `GRID_LIST`: CSV file for batch processing; the first column must be the NID
- `MERGED_DEM_FILE`: merged DEM raster path
- `LOD1_DIR`: directory containing LoD1 GeoJSON tiles
- `LOD1_INDEX_JSON`: JSON mapping NIDs to LoD1 tiles
- `CHM_DIR`: directory containing CHM rasters
- `CHM_INDEX`: CSV mapping NIDs to CHM files
- `NET_SHP`: original grid boundary shapefile
- `NET_BUFFER_SHP`: buffered grid boundary shapefile
- `OUTPUT_DIR`: root folder for DSM and LUT outputs
- `SHADE_OUTPUT_DIR`: root folder for shade outputs

Key numerical settings:

- `DSM_RESOLUTION`: DSM resolution in meters
- `LUT_RESOLUTION`: LUT resolution in meters
- `LUT_AZIMUTH_STEP`: azimuth step in degrees
- `LUT_SEARCH_RADIUS`: ray-tracing search distance in meters
- `SHADE_TIME_STEP`: temporal step in minutes
- `DATE_INPUT`: `0` for full year, `MMDD` for one day, `MMDD-MMDD` for a range,
  or comma-separated dates such as `0321,0621,0922,1221`
- `SHADE_OUTPUT_RESOLUTION_DEG`: output spatial resolution in degrees
- `SHADE_PIXELS_PER_GRID`: alternative output size control per grid

## Running The Pipeline

Run the package entry point from the directory that contains the
`urban_shade` package:

```bash
python -m urban_shade.main
```

Typical usage patterns:

- Set `TASK = "all"` to run the full workflow.
- Set `TASK = "dsm"` to build DSM outputs only.
- Set `TASK = "lut"` to build LUT outputs only.
- Set `TASK = "shade"` to compute shade from existing LUT outputs.
- Set `NID` for a single grid, or `GRID_LIST` for batch mode.

Multi-GPU execution is controlled by:

- `USE_GPU`
- `USE_MULTI_GPU`
- `GPU_IDS`
- `GPU_BLOCK_SIZE`

## Inputs

### DEM

- Format: GeoTIFF
- Role: terrain elevation
- Notes: the code reprojects the DEM into a WGS84 grid for each target tile

### LoD1 Building Data

- Format: GeoJSON tiles
- Expected CRS: `EPSG:3857`
- Expected height field: `height` by default
- Mapping file: `LOD1_INDEX_JSON`

### CHM

- Format: GeoTIFF
- Role: vegetation / canopy height
- Mapping file: `CHM_INDEX`

### Grid Boundaries

- Format: Shapefile
- Required field: `NID`
- Expected CRS: `EPSG:4326`
- Two versions are used:
  - `NET_SHP`: original grid extent
  - `NET_BUFFER_SHP`: buffered extent used for DSM construction

## Outputs

### DSM

Path:

```text
{OUTPUT_DIR}/DSM/dsm_{NID}.tif
```

Content:

- Band 1: DEM
- Band 2: building height
- Band 3: canopy height
- Data type: `uint16`
- Unit: decimeters

### LUT

Path:

```text
{OUTPUT_DIR}/LUT/lut_{NID}.zarr
```

Content:

- `horizon_angles`: `[azimuth, y, x]`, `uint8`
- `azimuths`
- `transform`
- root attributes including CRS and LUT resolution

### Shade

Path:

```text
{SHADE_OUTPUT_DIR}/shade/shade_{NID}.zarr
```

Content:

- `shade_ratio`: `[day, hour, y, x]`, `uint8`
- `time`
- `hour`
- `transform`
- root attributes including CRS, `grid_id`, and temporal metadata

## Notes

- The repository does not include the underlying DEM, LoD1, CHM, or boundary
  datasets.
- The current code stores all time coordinates in UTC.
- `lod1_crs_index.json` is optional. If it is missing, the code falls back to
  CRS inference from sample geometries.

## References

- Wu, S., Chen, B., Song, Y., An, J., Lin, C., & Gong, P. (2025). *Shade watch:
  Mapping citywide shade dynamics through ray tracing and LiDAR data in Hong
  Kong's complex 3-D built environment*. *Sustainable Cities and Society*, 118,
  106011. https://doi.org/10.1016/j.scs.2024.106011
- Wu, S., Chen, B., An, J., Lin, C., & Gong, P. (2024). *The interplay of cloud
  cover and 3D urban structures reduces human access to sunlight*. *Nature
  Cities*, 1, 686-694. https://doi.org/10.1038/s44284-024-00120-x
- Lindberg, F., Holmer, B., & Thorsson, S. (2008). *SOLWEIG 1.0: Modelling
  spatial variations of 3D radiant fluxes and mean radiant temperature in
  complex urban settings*. *International Journal of Biometeorology*, 52(7),
  697-713. https://doi.org/10.1007/s00484-008-0162-7
- Aleksandrowicz, O., Zur, S., Lebendiger, Y., & Lerman, Y. (2020). *Shade maps
  for prioritizing municipal microclimatic action in hot climates: Learning
  from Tel Aviv-Yafo*. *Sustainable Cities and Society*, 53, 101931.
  https://doi.org/10.1016/j.scs.2019.101931
- Lindberg, F., Grimmond, C. S. B., Gabey, A., Huang, B., Kent, C. W., Sun, T.,
  Theeuwes, N. E., Järvi, L., Ward, H. C., Capel-Timms, I., Chang, Y.,
  Jonsson, P., Krave, N., Liu, D., Meyer, D., Olofson, K. F. G., Tan, J.,
  Wästberg, D., Xue, L., & Zhang, Z. (2018). *Urban Multi-scale Environmental
  Predictor (UMEP): An integrated tool for city-based climate services*.
  *Environmental Modelling & Software*, 99, 70-87.
  https://doi.org/10.1016/j.envsoft.2017.09.020

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
