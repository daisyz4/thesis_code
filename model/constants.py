JAM_DENSITY = {
    'HIGHWAY': 160.0,
    'ARTERIAL': 140.0,
    'COLLECTOR': 125.0,
    'LOCAL': 110.0,
    'SPECIAL': 95.0,
}

ROAD_CLASS_TO_CATEGORY = {
    # Highways
    12: 'HIGHWAY',  # Primary Highway
    13: 'HIGHWAY',  # Secondary Highway

    # Arterials
    504: 'ARTERIAL', # Parkway
    104: 'ARTERIAL',
    204: 'ARTERIAL',
    304: 'ARTERIAL',
    105: 'ARTERIAL',  # Skeletal Road

    # Collectors
    2: 'COLLECTOR',
    7: 'COLLECTOR',
    404: 'COLLECTOR',

    # Local
    14: 'LOCAL',
    18: 'LOCAL',
    3: 'LOCAL',
    16: 'LOCAL',

    # Special / edge cases
    10: 'SPECIAL',  # Ramps
    15: 'SPECIAL',  # Ramp (Region)
    17: 'SPECIAL',  # Gravel
}

CLASS_DESCRIPTOR_TO_ROAD_CLASS = {
    'Special Local': 18,
    'Arterial Street': 104,
    'Ramps': 10,
    'Secondary Highway': 13,
    'Urban Boulevard': 304,
    'Collector': 2,
    'Urban Roads in towns': 16,
    'Primary Highway': 12,
    'Gravel': 17,
    'Transit only (7th Avenue)': 9,
    'Neighbourhood Boulevard': 404,
    'Ramp (Region)': 15,
    'Industrial Arterial': 204,
    'Bike/ pedestrian Pathway': 20,
    'Skeletal Road': 105,
    'Rural Local': 14,
    'Parkway': 504,
    'Rural (in City)': 3,
    'Pedestrian Only (Mainly Downtown)': 19,
    'Special Collector': 7,
    'LRT Line (except downtown)': 21
}