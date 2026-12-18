from pathlib import Path
import xml.etree.ElementTree as ET
import webbrowser
import re
import json

import requests
import folium

from pyproj import Transformer
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import triangulate


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT = BASE_DIR / "geo_results"

OUTPUT.mkdir(exist_ok=True)

LAT = 48.137
LON = 11.575

AREA_RADIUS = 350

DEFAULT_HEIGHT = 12.0

print("Starting geographic digital twin...")


# ==========================================
# 2. GPS COORDINATE TRANSFORMATION
# ==========================================

forward = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32632",
    always_xy=True
)

inverse = Transformer.from_crs(
    "EPSG:32632",
    "EPSG:4326",
    always_xy=True
)

origin_x, origin_y = forward.transform(LON, LAT)


def gps_to_local(lon, lat):

    x, y = forward.transform(lon, lat)

    return x - origin_x, y - origin_y


def local_to_gps(x, y):

    lon, lat = inverse.transform(
        x + origin_x,
        y + origin_y
    )

    return lat, lon


# ==========================================
# 3. DOWNLOAD OPENSTREETMAP DATA
# ==========================================

south, west = local_to_gps(
    -AREA_RADIUS,
    -AREA_RADIUS
)

north, east = local_to_gps(
    AREA_RADIUS,
    AREA_RADIUS
)

bbox = f"{west},{south},{east},{north}"

osm_file = OUTPUT / "city_data.osm"

if not osm_file.exists():

    print("Downloading real building data...")

    response = requests.get(
        "https://api.openstreetmap.org/api/0.6/map",
        params={"bbox": bbox},
        headers={
            "User-Agent":
            "SionnaResearchPrototype/1.0"
        },
        timeout=120
    )

    response.raise_for_status()

    osm_file.write_bytes(response.content)

else:

    print("Using saved OpenStreetMap data.")


root = ET.parse(osm_file).getroot()


# ==========================================
# 4. EXTRACT GEOGRAPHICAL NODES
# ==========================================

nodes = {}

for node in root.findall("node"):

    node_id = node.attrib["id"]

    lat = float(node.attrib["lat"])

    lon = float(node.attrib["lon"])

    nodes[node_id] = (lon, lat)


# ==========================================
# 5. CREATE INTERACTIVE CITY MAP
# ==========================================

city_map = folium.Map(
    location=[LAT, LON],
    zoom_start=16,
    tiles="OpenStreetMap"
)

building_layer = folium.FeatureGroup(
    name="3D Building Footprints"
)

vertices = []

faces = []

building_count = 0

building_data = []


# ==========================================
# 6. BUILDING HEIGHT ESTIMATION
# ==========================================

def get_height(tags):

    height = tags.get("height")

    if height:

        match = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s*(?:m)?",
            height.strip()
        )

        if match:

            return max(
                3.0,
                float(match.group(1))
            )

    levels = tags.get("building:levels")

    if levels:

        try:

            return max(
                3.0,
                float(levels) * 3.0
            )

        except ValueError:

            pass

    return DEFAULT_HEIGHT


# ==========================================
# 7. EXTRACT REAL BUILDINGS
# ==========================================

for way in root.findall("way"):

    tags = {
        tag.attrib["k"]: tag.attrib["v"]
        for tag in way.findall("tag")
    }

    if tags.get("building", "no") == "no":

        continue

    refs = [
        nd.attrib["ref"]
        for nd in way.findall("nd")
    ]

    if len(refs) < 4 or refs[0] != refs[-1]:

        continue

    if any(ref not in nodes for ref in refs):

        continue

    gps_points = [
        nodes[ref]
        for ref in refs
    ]

    local_points = [
        gps_to_local(lon, lat)
        for lon, lat in gps_points
    ]

    polygon = Polygon(local_points)

    if not polygon.is_valid:

        continue

    if polygon.area < 2:

        continue

    polygon = orient(polygon, sign=1.0)

    height = get_height(tags)

    coords = list(polygon.exterior.coords)[:-1]

    n = len(coords)

    start = len(vertices)


    # Bottom vertices

    for x, y in coords:

        vertices.append((x, y, 0.0))


    # Top vertices

    for x, y in coords:

        vertices.append((x, y, height))


    # Building walls

    for i in range(n):

        j = (i + 1) % n

        faces.append((
            start + i,
            start + j,
            start + j + n
        ))

        faces.append((
            start + i,
            start + j + n,
            start + i + n
        ))


    # Building roof

    for triangle in triangulate(polygon):

        if not polygon.covers(triangle):

            continue

        roof_points = list(
            orient(
                triangle,
                sign=1.0
            ).exterior.coords
        )[:3]

        roof_start = len(vertices)

        for x, y in roof_points:

            vertices.append((x, y, height))

        faces.append((
            roof_start,
            roof_start + 1,
            roof_start + 2
        ))


    # Add footprints to geographical map

    folium.Polygon(
        locations=[
            (lat, lon)
            for lon, lat in gps_points
        ],
        color="#2563eb",
        weight=1,
        fill=True,
        fill_opacity=0.35,
        tooltip=f"Modelled height: {height:.1f} m"
    ).add_to(building_layer)

    building_count += 1

    building_data.append({
        "osm_id": way.attrib["id"],
        "height": height,
        "footprint": coords
    })


if building_count == 0:

    raise RuntimeError(
        "No valid building footprints found."
    )


# ==========================================
# 8. SAVE 3D GEOMETRY AS PLY
# ==========================================

def save_ply(filename, verts, triangles):

    with open(filename, "w") as file:

        file.write("ply\n")

        file.write("format ascii 1.0\n")

        file.write(
            f"element vertex {len(verts)}\n"
        )

        file.write("property float x\n")
        file.write("property float y\n")
        file.write("property float z\n")

        file.write(
            f"element face {len(triangles)}\n"
        )

        file.write(
            "property list uchar int vertex_indices\n"
        )

        file.write("end_header\n")

        for x, y, z in verts:

            file.write(f"{x} {y} {z}\n")

        for a, b, c in triangles:

            file.write(f"3 {a} {b} {c}\n")


save_ply(
    OUTPUT / "buildings.ply",
    vertices,
    faces
)


# ==========================================
# 9. GENERATE GROUND
# ==========================================

ground_vertices = [
    (-500, -500, 0),
    (500, -500, 0),
    (500, 500, 0),
    (-500, 500, 0)
]

ground_faces = [
    (0, 1, 2),
    (0, 2, 3)
]

save_ply(
    OUTPUT / "ground.ply",
    ground_vertices,
    ground_faces
)


# ==========================================
# 10. CREATE SIONNA XML SCENE
# ==========================================

scene_xml = """
<scene version="3.0.0">

    <bsdf type="diffuse" id="mat-itu_concrete">
        <rgb name="reflectance"
             value="0.5, 0.5, 0.5"/>
    </bsdf>

    <shape type="ply" id="buildings">
        <string name="filename"
                value="buildings.ply"/>
        <ref id="mat-itu_concrete"/>
    </shape>

    <shape type="ply" id="ground">
        <string name="filename"
                value="ground.ply"/>
        <ref id="mat-itu_concrete"/>
    </shape>

</scene>
"""

xml_file = OUTPUT / "real_city.xml"

xml_file.write_text(
    scene_xml,
    encoding="utf-8"
)


# ==========================================
# 11. ADD VIRTUAL NETWORK TOWERS
# ==========================================

towers = [
    {
        "name": "Tower 1",
        "x": -70.0,
        "y": -40.0,
        "z": 50.0
    },
    {
        "name": "Tower 2",
        "x": 70.0,
        "y": 40.0,
        "z": 50.0
    }
]

for tower in towers:

    lat, lon = local_to_gps(
        tower["x"],
        tower["y"]
    )

    folium.Marker(
        location=[lat, lon],
        popup=(
            f'{tower["name"]}<br>'
            f'Height: {tower["z"]} m'
        ),
        tooltip=tower["name"],
        icon=folium.Icon(
            color="red",
            icon="signal"
        )
    ).add_to(city_map)


building_layer.add_to(city_map)

folium.LayerControl().add_to(city_map)


# ==========================================
# 12. SAVE MAP AND GEOGRAPHICAL METADATA
# ==========================================

map_file = OUTPUT / "real_city_map.html"

city_map.save(str(map_file))

metadata = {
    "latitude": LAT,
    "longitude": LON,
    "crs": "EPSG:32632",
    "origin_x": origin_x,
    "origin_y": origin_y,
    "building_count": building_count,
    "towers": towers,
    "buildings": building_data,
    "data_source": "OpenStreetMap contributors"
}

with open(
    OUTPUT / "geo_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)


# ==========================================
# 13. VERIFY SIONNA SCENE
# ==========================================

print("Loading geographical scene in Sionna...")

from sionna.rt import load_scene

scene = load_scene(str(xml_file))

scene.frequency = 3.5e9

print("\nGEOGRAPHIC DIGITAL TWIN RESULTS")

print("Buildings:", building_count)

print("Vertices:", len(vertices))

print("Triangles:", len(faces))

print("3D scene:", xml_file)

print("Interactive map:", map_file)

print("\nSionna scene loaded successfully!")

print("Geographic digital twin completed!")

webbrowser.open(map_file.as_uri())