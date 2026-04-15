import pandas as pd
from shapely import wkt
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from network import RoadNetwork
from roadLink import RoadLink
from constants import JAM_DENSITY, ROAD_CLASS_TO_CATEGORY

def load_rtm_network(path):
    """
    Loads RTM road network and parses LINESTRING geometry.
    """
    df = pd.read_csv(path)
    df = df[df["HORIZON YEAR"] == 2028]
    
    # get rid of non car roads
    df = df[df["CLASS DESCRIPTION"] != "Bike/ pedestrian Pathway"] 
    df = df[df["CLASS DESCRIPTION"] != "Pedestrian only (Mainly Downtown)"]
    df = df[df["CLASS DESCRIPTION"] != "Bus only roads (e.g. bus only crossings)"]
    df = df[df["CLASS DESCRIPTION"] != "LRT Line (except downtown)"]
    df = df[df["CLASS DESCRIPTION"] != "Regional Commuter Trains"]
    df = df[df["CLASS DESCRIPTION"] != "Transit only (7th Avenue)"]
    
    df = df[df["POSTED SPEED"] != "0"]
    df = df[df["NUMBER OF LANES"] != "0"]
    
    df["RTM_Geometry"] = df["line"].apply(wkt.loads)
    gdf_rtm = gpd.GeoDataFrame(df, geometry="RTM_Geometry")
    gdf_rtm = gdf_rtm.set_crs("EPSG:4326", allow_override=True)
    return gdf_rtm


def load_traffic_counts(path):
    """
    Loads traffic count data and parses MULTILINESTRING geometry.
    Handles comma-separated volume values.
    """
    df = pd.read_csv(path)
    df["Counts_Geometry"] = df["multilinestring"].apply(wkt.loads)
    
    # Parse volume - remove commas and convert to float
    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].astype(str).str.replace(',', '').astype(float)
    
    gdf_count = gpd.GeoDataFrame(df, geometry="Counts_Geometry")
    gdf_count = gdf_count.set_crs("EPSG:4326", allow_override=True)
    return gdf_count


def explode_multilines(gdf):
    """Explode multilinestrings into individual linestrings."""
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    return gdf


def get_line_bearing(line):
    """
    Calculate the bearing/direction of a linestring in degrees [0, 180).
    Uses start and end points.
    """
    coords = list(line.coords)
    if len(coords) < 2:
        return 0
    
    start = np.array(coords[0])
    end = np.array(coords[-1])
    
    # calculate angle
    diff = end - start
    angle = np.arctan2(diff[1], diff[0]) * 180 / np.pi
    angle = angle % 180
    
    return angle


def angle_difference(angle1, angle2):
    """
    Calculate the minimum angular difference between two bearings.
    Handles the fact that 0° and 180° are the same direction.
    """
    diff = abs(angle1 - angle2)
    if diff > 90:
        diff = 180 - diff
    return diff


def segments_are_aligned(rtm_geom, count_geom, max_angle_diff=30, max_distance=1e-3):
    """
    Check if an RTM segment is aligned with a traffic count segment.
    Uses bearing similarity and proximity.
    """
    # check if segments are close enough
    distance = rtm_geom.distance(count_geom)
    if distance > max_distance:
        return False
    
    # check if bearings are similar
    rtm_bearing = get_line_bearing(rtm_geom)
    count_bearing = get_line_bearing(count_geom)
    angle_diff = angle_difference(rtm_bearing, count_bearing)
    
    return angle_diff <= max_angle_diff


def map_match_counts_to_network(counts_gdf, rtm_network_gdf, 
                                 max_distance=1e-3,
                                 max_angle_diff=30):
    """
    Match traffic count segments to RTM network segments.
    
    This handles the case where:
    - One long traffic count segment may match MULTIPLE short RTM segments
    - RTM segments are broken up by speed limits, lanes, etc.
    
    Args:
        counts_gdf: GeoDataFrame with traffic count data
        rtm_network_gdf: GeoDataFrame with RTM network
        max_distance: Maximum distance for proximity (degrees)
        max_angle_diff: Maximum angle difference in degrees
    
    Returns:
        GeoDataFrame with RTM segments that have matching traffic count data
    """
    # copy gdf
    rtm_network_gdf = rtm_network_gdf.copy()
    counts_gdf = counts_gdf.copy()
    
    # add unique IDs
    rtm_network_gdf['RTM_ID'] = range(len(rtm_network_gdf))
    
    # ensure geometry columns are active
    if rtm_network_gdf.geometry.name != "RTM_Geometry":
        rtm_network_gdf = rtm_network_gdf.set_geometry("RTM_Geometry")
    
    if counts_gdf.geometry.name != "Counts_Geometry":
        counts_gdf = counts_gdf.set_geometry("Counts_Geometry")
    
    # explode MULTILINESTRINGs into individual segments
    print("Exploding traffic count multilinestrings...")
    counts_exploded = explode_multilines(counts_gdf)
    print(f"Exploded into {len(counts_exploded)} individual count segments")
    
    # ensure same CRS
    if counts_exploded.crs != rtm_network_gdf.crs:
        counts_exploded = counts_exploded.to_crs(rtm_network_gdf.crs)
    
    # get candidate matches using spatial proximity
    print("Finding candidate matches using spatial join...")
    counts_buffered = counts_exploded.copy()
    counts_buffered["geometry"] = counts_buffered['Counts_Geometry'].buffer(max_distance)
    counts_buffered = counts_buffered.set_geometry("geometry")
    
    # columns to keep from traffic counts
    count_cols_to_keep = ["Counts_Geometry"]
    for col in ["Volume", "Section Name", "SECTION_NAME", "section_name", "Section", "YEAR"]:
        if col in counts_buffered.columns and col not in count_cols_to_keep:
            count_cols_to_keep.append(col)
    
    counts_join = gpd.GeoDataFrame(
        counts_buffered[count_cols_to_keep + ['geometry']],
        geometry='geometry',
        crs=counts_buffered.crs,
    )
    
    # spatial join to get all candidate matches
    candidates = gpd.sjoin(
        rtm_network_gdf,
        counts_join,
        how="inner",
        predicate="intersects",
    )
    
    print(f"Found {len(candidates)} candidate RTM-count pairs")
    
    # filter by bearing alignment
    print("Filtering by bearing alignment...")
    matched_rtm_ids = set()
    matched_rows = []
    
    for _, row in candidates.iterrows():
        rtm_geom = row['RTM_Geometry']
        count_geom = row['Counts_Geometry']
        
        # check if aligned
        if segments_are_aligned(rtm_geom, count_geom, max_angle_diff, max_distance):
            rtm_id = row['RTM_ID']
            
            # if RTM segment is already matched to another count segment,
            # keep the closer match
            if rtm_id in matched_rtm_ids:
                # find existing match
                existing_idx = None
                for i, existing_row in enumerate(matched_rows):
                    if existing_row['RTM_ID'] == rtm_id:
                        existing_idx = i
                        break
                
                if existing_idx is not None:
                    existing_dist = existing_row['RTM_Geometry'].distance(existing_row['Counts_Geometry'])
                    new_dist = rtm_geom.distance(count_geom)
                    
                    # replace if new match is closer
                    if new_dist < existing_dist:
                        matched_rows[existing_idx] = row.to_dict()
            else:
                matched_rtm_ids.add(rtm_id)
                matched_rows.append(row.to_dict())
    
    print(f"Found {len(matched_rows)} aligned matches")
    
    if len(matched_rows) == 0:
        print("\nWARNING: No matches found!")
        print("Try adjusting parameters:")
        print(f"  - Current max_distance: {max_distance} degrees")
        print(f"  - Current max_angle_diff: {max_angle_diff} degrees")
        print("  - Consider increasing both values")
        return gpd.GeoDataFrame()
    
    # build result dataframe and cleanup
    result = gpd.GeoDataFrame(matched_rows)
    cols_to_drop = ['RTM_ID', 'index_right', 'geometry']
    cols_to_drop = [c for c in cols_to_drop if c in result.columns]
    result = result.drop(columns=cols_to_drop)
    result = result.reset_index(drop=True)
    
    # set geometry back to RTM_Geometry
    result = result.set_geometry('RTM_Geometry')
    
    return result


def graph_data(df):
    """Visualize the matched network with both geometries."""
    if len(df) == 0:
        print("No data to plot!")
        return
        
    gdf_rtm = gpd.GeoDataFrame(df, geometry="RTM_Geometry")
    gdf_count = gpd.GeoDataFrame(df, geometry="Counts_Geometry")

    # create plot
    _, ax = plt.subplots(figsize=(14, 12))

    # plot traffic count segments (red, thicker, transparent)
    gdf_count.plot(ax=ax, color="red", linewidth=1.5, 
                   label="Traffic Count Segments", alpha=0.4)

    # plot RTM roads (blue, thinner)
    gdf_rtm.plot(ax=ax, color="blue", linewidth=0.8, 
                 label="Matched RTM Segments", alpha=0.8)

    ax.set_title("Matched RTM Network Segments (blue) with Traffic Count Segments (red)",
                 fontsize=12)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig("model/matched_plot.")
    plt.show()

def main():
    counts_path = "data/traffic_counts.csv"
    rtm_network_path = "data/RTM_Road_Network_Scenarios_20251116.csv"
    
    # load data
    print("Loading data...")
    counts_gdf = load_traffic_counts(counts_path)
    rtm_network_gdf = load_rtm_network(rtm_network_path)
    
    print(f"Original RTM network size: {len(rtm_network_gdf)}")
    print(f"Traffic count segments (before exploding): {len(counts_gdf)}")
    
    # match together
    print("\nPerforming geometry-based matching...")
    df = map_match_counts_to_network(
        counts_gdf, 
        rtm_network_gdf,
        max_distance=1e-3,      # 1e-3 degrees ≈ 110m at Calgary
        max_angle_diff=30        # Max 30 degree bearing difference
    )

    if len(df) == 0:
        return

    # print stats
    print("\n" + "=" * 70)
    print("MATCHING RESULTS")
    print("=" * 70)
    print(f"Matched RTM segments: {len(df)}")
    print(f"Match rate: {len(df) / len(rtm_network_gdf) * 100:.2f}% of RTM network")
    
    # count how many RTM segments per traffic count segment
    if 'Counts_Geometry' in df.columns:
        counts_per_segment = df.groupby(df['Counts_Geometry'].apply(str)).size()
        print(f"\nRTM segments per traffic count segment:")
        print(f"  Mean: {counts_per_segment.mean():.1f}")
        print(f"  Median: {counts_per_segment.median():.1f}")
        print(f"  Max: {counts_per_segment.max()}")
    
    print("\n" + "=" * 70)
    print("SAMPLE MATCHED DATA")
    print("=" * 70)
    print(df[['ROAD CLASS', 'CLASS DESCRIPTION', 'POSTED SPEED', 
              'NUMBER OF LANES', 'Volume']].head(10))
    
    print("\n" + "=" * 70)
    print("VOLUME STATISTICS")
    print("=" * 70)
    print(df['Volume'].describe())
    
    # visualize full network
    print("\nGenerating visualizations...")
    graph_data(df)
        
    
def build_network_from_matched_data(matched_gdf):
    """
    Build a RoadNetwork from matched GeoDataFrame.
    
    Args:
        matched_gdf: GeoDataFrame with matched RTM and traffic count data
        network_module: Module containing RoadNetwork and RoadLink classes
                      (if None, imports from current directory)
    
    Returns:
        RoadNetwork object populated with RoadLink objects
    """
    
    network = RoadNetwork()
    
    # extract node IDs (start and end points) from geometry endpoints
    for idx, row in matched_gdf.iterrows():
        geom = row['RTM_Geometry']
        
        # get start and end coordinates
        coords = list(geom.coords)
        if len(coords) < 2:
            continue
        
        start_coord = coords[0]
        end_coord = coords[-1]
        
        # create node IDs from coordinates (rounded to avoid floating point issues)
        start_node = f"node_{round(start_coord[0], 6)}_{round(start_coord[1], 6)}"
        end_node = f"node_{round(end_coord[0], 6)}_{round(end_coord[1], 6)}"
        
        # get link properties
        link_id = f"link_{idx}"
        length_km = geom.length * 111.0  # 1 degree ≈ 111 km
        lanes = row.get('NUMBER OF LANES', 1)
        if pd.isna(lanes) or lanes == '':
            lanes = 1
        lanes = int(lanes)
        
        volume = row.get('Volume', 0.0)
        if pd.isna(volume):
            volume = 0.0
        
        # get posted speed if available
        posted_speed = row.get('POSTED SPEED', 40)
        speed_kmh = float(posted_speed)
        
        # get road identifying information
        section_name = row.get('Section Name', None)
        if pd.isna(section_name) or section_name == '':
            section_name = None
        
        road_class = row.get('ROAD CLASS', None)
        road_class = None if pd.isna(road_class) or road_class == '' else str(road_class)
        
        # estimate jam density based on road class (if available)
        category = ROAD_CLASS_TO_CATEGORY.get(road_class, 'ARTERIAL')
        jam_density_vpkm = JAM_DENSITY[category]
        
        # create link
        link = RoadLink(
            link_id=link_id,
            start_node=start_node,
            end_node=end_node,
            length_km=length_km,
            lanes=lanes,
            volume=volume,
            speed_kmh=speed_kmh,
            jam_density_vpkm=jam_density_vpkm,
            active=True,
            section_name=section_name,
            posted_speed=posted_speed
        )
        
        network.add_link(link)
    
    return network


if __name__ == "__main__":
    main()