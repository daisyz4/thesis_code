"""
roadLink.py

RoadLink class representing a road segment (edge) in the network.
Each link connects two nodes (intersections) and has traffic flow properties.
"""
class RoadLink:
    def __init__(self, link_id, start_node, end_node, length_km, lanes, volume=0.0, speed_kmh=None, 
                 jam_density_vpkm=None, active=True, section_name=None, posted_speed=None):
        """
        Initialize a road link.
        
        Args:
            link_id: Unique identifier for the link
            start_node: Starting node (intersection) ID
            end_node: Ending node (intersection) ID
            length_km: Length of the road segment in kilometers
            lanes: Number of lanes
            volume: Traffic volume (vehicles) in the time window
            speed_kmh: Observed speed in km/h (if available), None otherwise
            jam_density_vpkm: Jam density for this link (veh/km/lane). If None, will use default from model.
            active: Whether the link is currently active (not blocked)
            section_name: Road section name (e.g., "14STSW1", "16AV/TCH10") for identification
            posted_speed: Posted speed limit
        """
        self.id = link_id
        self.start = start_node
        self.end = end_node
        self.length_km = float(length_km) if length_km is not None else None
        self.lanes = int(lanes) if lanes is not None else 1
        self.volume = float(volume) if volume is not None else 0.0
        self.speed_kmh = float(speed_kmh) if speed_kmh is not None else None
        self.jam_density_vpkm = float(jam_density_vpkm) if jam_density_vpkm is not None else None
        self.active = active
        self.section_name = section_name
        self.posted_speed = posted_speed
        
        # computed properties (set by simulation)
        self.flow_per_hr = None  # vehicles per hour
        self.travel_time_hr = None  # travel time in hours
