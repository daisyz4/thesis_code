"""
network.py

RoadNetwork class manages the road network graph structure.
Uses NetworkX for efficient routing and graph operations.
"""
import networkx as nx
import math
from roadLink import RoadLink


class RoadNetwork:
    def __init__(self):
        """
        Initialize an empty road network.
        """
        self.links = {}  # link_id -> RoadLink
        self.G = nx.DiGraph()

    def add_link(self, link: RoadLink):
        """
        Add a link to the network.
        
        Args:
            link: RoadLink object to add
        """
        self.links[link.id] = link
        
        # add edge to graph with link_id as attribute
        if link.active:
            self.G.add_edge(link.start, link.end, link_id=link.id, 
                          weight=link.travel_time_hr if link.travel_time_hr else float('inf'))

    def disable_link(self, link_id):
        """
        Temporarily disable a link (block it) but keep it in the network.
        
        Args:
            link_id: ID of link to disable
        """
        if link_id in self.links:
            self.links[link_id].active = False
            self.links[link_id].flow_per_hr = 0.0
            
            # remove edge from graph
            link = self.links[link_id]
            if self.G.has_edge(link.start, link.end):
                # check if this edge corresponds to this link_id
                self.G.remove_edge(link.start, link.end)

    def enable_link(self, link_id):
        """
        Re-enable a previously disabled link.
        
        Args:
            link_id: ID of link to enable
        """
        if link_id in self.links:
            self.links[link_id].active = True
            
            # re-add edge to graph
            link = self.links[link_id]
            if not self.G.has_edge(link.start, link.end):
                self.G.add_edge(link.start, link.end, link_id=link.id,
                              weight=link.travel_time_hr if link.travel_time_hr else float('inf'))

    def update_graph_weights(self):
        """Update edge weights in graph based on current travel times."""
        for _, link in self.links.items():
            if link.active and link.travel_time_hr is not None:
                if self.G.has_edge(link.start, link.end):
                    self.G[link.start][link.end]['weight'] = link.travel_time_hr
            elif self.G.has_edge(link.start, link.end):
                self.G[link.start][link.end]['weight'] = float("inf")

    def shortest_path(self, source, target, weight='weight'):
        """
        Find shortest path between two nodes.
        
        Args:
            source: Source node ID
            target: Target node ID
            weight: Edge weight attribute to use ('weight' for travel time)
            
        Returns:
            List of link IDs forming the shortest path, or None if no path exists
        """
        try:
            # find shortest path
            path_nodes = nx.shortest_path(self.G, source, target, weight=weight)
            
            # convert node path to link IDs
            link_path = []
            for i in range(len(path_nodes) - 1):
                u, v = path_nodes[i], path_nodes[i + 1]
                edge_data = self.G.get_edge_data(u, v)
                if edge_data:
                    link_id = edge_data.get('link_id')
                    if link_id and link_id in self.links:
                        link_path.append(link_id)
            
            return link_path if link_path else None
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def shortest_path_length(self, source, target, weight='weight'):
        """
        Get shortest path length (travel time) between two nodes.
        
        Args:
            source: Source node ID
            target: Target node ID
            weight: Edge weight attribute
            
        Returns:
            Total travel time in hours, or float('inf') if no path exists
        """
        try:
            return nx.shortest_path_length(self.G, source, target, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return float('inf')

    def parallel_edges_between(self, u, v):
        """
        Return list of link IDs that connect nodes u and v.
        
        Args:
            u: First node ID
            v: Second node ID
            
        Returns:
            List of link IDs connecting u and v
        """
        result = []
        for link_id, link in self.links.items():
            if {link.start, link.end} == {u, v}:
                result.append(link_id)
        return result

    def active_links(self):
        """Return list of all active links."""
        return [link for link in self.links.values() if link.active]

    def total_flow(self):
        """Calculate total flow in the network."""
        active = self.active_links()
        return sum(link.flow_per_hr for link in active if link.flow_per_hr is not None)

    def avg_speed(self):
        """Calculate average speed across all active links."""
        active = self.active_links()
        speeds = [link.speed_kmh for link in active if link.speed_kmh is not None and link.speed_kmh > 0]
        if not speeds:
            return 0.0
        return sum(speeds) / len(speeds)

    def speed_sd(self):
        """Calculate weighted standard deviation"""
        # total flow (acts as total weight)
        total_flow = self.total_flow()

        if total_flow == 0:
            return 0.0

        # weighted mean speed
        mean_speed = sum(link.speed_kmh * link.flow_per_hr for link in self.links.values()) / total_flow

        # weighted variance
        variance = sum(
            link.flow_per_hr * (link.speed_kmh - mean_speed) ** 2
            for link in self.links.values()
        ) / total_flow

        return math.sqrt(variance)

    def weighted_avg_travel_time(self):
        """Calculate flow-weighted average travel time."""
        active = self.active_links()
        total_flow = 0
        weighted_time = 0
        
        for link in active:
            if link.flow_per_hr and link.flow_per_hr > 0 and link.travel_time_hr:
                weighted_time += link.flow_per_hr * link.travel_time_hr
                total_flow += link.flow_per_hr
        
        if total_flow == 0:
            return float('inf')
        return weighted_time / total_flow

    def total_travel_time(self):
        """Sum of (flow × travel time) over active links with positive flow."""
        active = self.active_links()
        total = 0.0
        for link in active:
            q = link.flow_per_hr
            t = link.travel_time_hr
            if q and q > 0 and t is not None and t != float("inf") and not (
                isinstance(t, float) and t != t
            ):
                total += float(q) * float(t)
        return total
