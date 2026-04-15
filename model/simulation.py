"""
simulation.py

TrafficSimulation class handles traffic flow assignment and Braess paradox experiments.
Uses Greenshields model to estimate speeds and computes route assignments.
"""
from greenshields import GreenshieldsModel
from network import RoadNetwork
import numpy as np
from itertools import combinations


def _merge_od_demands(od_chunks):
    """Merge duplicate (origin, destination) pairs by summing demand."""
    merged = {}
    for item in od_chunks:
        if len(item) != 3:
            continue
        o, d, q = item
        try:
            q = float(q)
        except (TypeError, ValueError):
            continue
        if q <= 0:
            continue
        key = (o, d)
        merged[key] = merged.get(key, 0.0) + q
    return [(o, d, q) for (o, d), q in merged.items()]


class TrafficSimulation:
    def __init__(self, network: RoadNetwork, model: GreenshieldsModel, time_window_hours=24.0):
        """
        Initialize traffic simulation.
        
        Args:
            network: RoadNetwork object
            model: GreenshieldsModel object
            time_window_hours: Time window for volume measurements (default 1 hour)
        """
        self.network = network
        self.model = model
        self.time_window_hours = time_window_hours

    def compute_link_properties(self):
        """
        Compute speed, density, and travel time for all links using Greenshields model.
        This is called after volumes are assigned to links.
        Uses link-specific parameters if available, otherwise falls back to model defaults.
        """
        for link in self.network.links.values():
            if not link.active:
                link.speed_kmh = 0.0
                link.travel_time_hr = float('inf')
                link.flow_per_hr = 0.0
                continue

            # convert volume to flow (vehicles per hour)
            if link.flow_per_hr is None:
                link.flow_per_hr = link.volume / self.time_window_hours if link.volume > 0 else 0.0
            q_lane = (link.flow_per_hr) / max(1, link.lanes)

            # validate parameters
            def is_valid(x):
                return x is not None and x > 0

            # get link-specific parameters or use model defaults
            vf = link.posted_speed if is_valid(link.posted_speed) else self.model.vf
            kj = link.jam_density_vpkm if is_valid(link.jam_density_vpkm) else self.model.kj

            if vf > 0 and kj > 0:
                k = self.model.density_from_flow(q_lane, branch='low', vf=vf, kj=kj)
            else:
                k = None

            # compute speed using Greenshields
            if k is None or np.isnan(k):
                # Fallback: free-flow speed 
                v = vf
                k = q_lane / v if v > 0 else 0.0
            else:
                v = self.model.speed(k, vf=vf, kj=kj)

            # ensure speed is positive
            if v <= 0:
                v = 0
                k = q_lane / v if v > 0 else 0.0

            link.speed_kmh = float(v)
            
            # compute travel time
            if is_valid(link.length_km) and link.speed_kmh != 0:
                link.travel_time_hr = link.length_km / link.speed_kmh
            else:
                link.travel_time_hr = float('inf')

        # update graph weights
        self.network.update_graph_weights()

    def _snapshot_background_state(self):
        """Snapshot the *background* state: active flags and background flows."""
        state = {}
        for link_id, link in self.network.links.items():
            state[link_id] = {
                "active": bool(link.active),
                "background_flow_per_hr": link.flow_per_hr,
            }
        return state

    def _restore_background_state(self, background_state):
        """Restore active flags and background flows from a snapshot."""
        for link_id, st in (background_state or {}).items():
            if link_id not in self.network.links:
                print(link_id, "not in network")
                continue
            link = self.network.links[link_id]
            link.active = bool(st.get("active", True))
            link.flow_per_hr = float(st.get("background_flow_per_hr", 0.0))
            link.additional_flow = 0
        self.compute_link_properties()

    def _validate_reroute_paths(self, od_list):
        """Return an error message if any positive OD has no path; else None."""
        for o, d, q in od_list:
            if q <= 0:
                continue
            if self.network.shortest_path(o, d) is None:
                return (
                    f'No detour for displaced traffic between {o} and {d} '
                    f'({q:.2f} veh/hr)'
                )
        return None
    
    def assign_vehicles(self, od_demands, increments=100):
        if not od_demands:
            return
        
        od_list = _merge_od_demands(list(od_demands))
        
        # assign each one by one
        for o, d, q in od_list:
            for _ in range(0, int(q), increments):
                path_links = self.network.shortest_path(o, d)
                for link_id in path_links:
                    self.network.links[link_id].flow_per_hr += increments
                
                # update graph
                self.compute_link_properties()
    
    def assign_user_equillibrium(self, od_demands, background_state, max_iterations=100, tolerance=1e-3):
        if not od_demands:
            return
        
        od_list = _merge_od_demands(list(od_demands))
        
        new_flow = {link_id: 0.0 for link_id in self.network.links}
        
        # shortest paths
        for k in range(1, max_iterations+1):
            # update the total flows
            for link_id in self.network.links:
                if not self.network.links[link_id].active:
                    continue
                self.network.links[link_id].flow_per_hr = background_state[link_id].get("background_flow_per_hr", 0) + new_flow[link_id]
            
            # update graph
            self.compute_link_properties()
            
            y_flow = {link_id: 0.0 for link_id in self.network.links}
            
            # loop through the demands
            for o, d, q in od_list:                
                # find current shortest path
                path_links = self.network.shortest_path(o, d)
                
                for link_id in path_links:
                    y_flow[link_id] += q
            
            # MSA update
            step_size = 1.0 / k
            max_diff = 0.0
            
            for link_id in self.network.links:
                old = new_flow[link_id]
                new = old + step_size * (y_flow[link_id] - old)
                new_flow[link_id] = new
                max_diff = max(max_diff, abs(new - old))
            
            if max_diff < tolerance:
                break

        # update the total flows
        for link_id in self.network.links:
            if not self.network.links[link_id].active:
                continue
            self.network.links[link_id].flow_per_hr = background_state[link_id].get("background_flow_per_hr", 0) + new_flow[link_id]
                
        # update graph
        self.compute_link_properties()


    def test_braess_paradox(self, od_demands, num_links_to_block=1, equilibrium_assignment=True, max_combinations=10000):
        """
        Test Braess paradox by comparing network performance with and without blocked link(s).
        A scenario is flagged when total vehicle-hours (sum of flow × travel time on active
        links) drops after blocking — not when the unweighted mean link speed ticks up, which
        is not comparable across different active-link sets.

        Displaced-flow rerouting logic:
        - We first compute a *baseline* UE assignment with the provided OD demand (if any)
          on top of the background traffic (e.g., observed counts).
        - For each blocked scenario, we restore the same background traffic, block link(s),
          and then add an extra OD commodity per blocked link from that link's tail to head.
          The extra OD demand equals the *baseline* flow on that link, so the cars that used
          the blocked link must detour between the same endpoints.

        This supports two experiment modes:
        - **Reroute-only** (e.g. num_od_pairs==0): set OD demand to 0. Then the only effect
          is rerouting displaced link-flows via detours; we do not require any arbitrary
          origin/destination pair to be connected.
        - **Add-demand + reroute** (num_od_pairs!=0): the baseline includes added OD flow,
          and displaced flows come from that baseline-with-demand state.
        
        Args:
            od_demands: list of (origin, destination, demand_veh_per_hr) representing the
                        "added flow" scenario to compare against blocking+routing.
            num_links_to_block: Maximum number of links to block simultaneously (default: 1)
        Returns:
            Dictionary with results comparing baseline vs blocked scenarios
        """
        # snapshot background state
        background_state = self._snapshot_background_state()
        
        background_metrics = {
            'avg_speed_kmh': self.network.avg_speed(),
            'speed_std': self.network.speed_sd(),
            'total_flow_per_hr': self.network.total_flow(),
            'total_travel_time': self.network.total_travel_time(),
        }

        # compute the baseline equilibrium for all OD pairs
        if equilibrium_assignment:
            self.assign_user_equillibrium(od_demands, background_state)
        else:
            self.assign_vehicles(od_demands)

        baseline_state = self._snapshot_background_state()
        
        baseline_metrics = {
            'avg_speed_kmh': self.network.avg_speed(),
            'speed_std': self.network.speed_sd(),
            'total_flow_per_hr': self.network.total_flow(),
            'total_travel_time': self.network.total_travel_time(),
        }
        
        # determine which links to test
        candidate_links = list(self.network.links.keys())
        # candidate_links = ["link_114","link_132", "link_315", "link_602", "link_609", "link_753", "link_1304", "link_1305", "link_1876", "link_2711"]
        print("NUMBER OF LINKS", len(candidate_links))
        
        results = []
        # test blocking 1 link
        if num_links_to_block == 1:
            for i in range(len(candidate_links)):
                if i % 500 == 0:
                    print(f"Analyzed {i} links")
                
                link_id = candidate_links[i]
                if equilibrium_assignment:
                    self._restore_background_state(background_state)
                else:
                    self._restore_background_state(baseline_state)
                result = self._test_single_block(
                    link_id,
                    baseline_metrics,
                    background_state,
                    od_demands,
                    equilibrium_assignment,
                )
                results.append(result)

        # test multiple links at the same time
        else:
            # generate combinations
            link_combinations = list(combinations(candidate_links, num_links_to_block))[:max_combinations]
            
            # test each combination
            for i in range(len(link_combinations)):
                if i % 500 == 0:
                    print(f"Analyzed {i} link combinations")
                combo = link_combinations[i]
                if equilibrium_assignment:
                    self._restore_background_state(background_state)
                else:
                    self._restore_background_state(baseline_state)
                result = self._test_multiple_blocks(
                    combo,
                    baseline_metrics,
                    background_state,
                    od_demands,
                    equilibrium_assignment,
                )
                results.append(result)

        # after exploring blocked scenarios, restore baseline state
        self._restore_background_state(background_state)

        return {'background': background_metrics, 'baseline': baseline_metrics, 'blocked_scenarios': results}

    def _test_single_block(self, link_id, baseline_metrics, background_state, base_od_demands, equilibrium_assignment):
        """
        Helper method to test blocking a single link.
        """
        # block link
        if link_id not in self.network.links:
            return {'link_id': link_id, 'error': 'Link not found'}
        
        self.network.disable_link(link_id)
        self.network.update_graph_weights()

        additional_od = [(self.network.links[link_id].start, self.network.links[link_id].end, background_state[link_id].get("background_flow_per_hr", 0))]
        reroute_err = self._validate_reroute_paths(additional_od)
        if reroute_err:
            self.network.enable_link(link_id)
            self.network.update_graph_weights()
            return {'link_id': link_id, 'error': reroute_err, 'improvement': False}

        # assign vehicles
        if equilibrium_assignment:
            blocked_od = _merge_od_demands(base_od_demands + additional_od)
            self.assign_user_equillibrium(blocked_od, background_state)
        else:
            blocked_od = additional_od
            self.assign_vehicles(blocked_od)
        
        blocked_metrics = {
            'avg_speed_kmh': self.network.avg_speed(),
            'speed_std': self.network.speed_sd(),
            'total_flow_per_hr': self.network.total_flow(),
            'total_travel_time': self.network.total_travel_time(),
        }
        
        # get results and see if there is improvement
        v0 = baseline_metrics['total_travel_time']
        v1 = blocked_metrics['total_travel_time']
        tol = max(1e-3, 1e-4 * v0) if v0 > 0 else 1e-6
        vht_improvement = v1 < v0 - tol

        speed_improvement = blocked_metrics['avg_speed_kmh'] > baseline_metrics['avg_speed_kmh']

        result = {
            'blocked_links': [link_id],
            'blocked_names': [self.network.links[link_id].section_name],
            'num_links_blocked': 1,
            'metrics': blocked_metrics,
            'speed_improvement': speed_improvement,
            'vht_improvement': vht_improvement,
            'braess_paradox': vht_improvement,
            'speed_change_pct': ((blocked_metrics['avg_speed_kmh'] - baseline_metrics['avg_speed_kmh']) 
                                / baseline_metrics['avg_speed_kmh'] * 100) if baseline_metrics['avg_speed_kmh'] > 0 else 0,
            'vht_change_pct': ((v1 - v0) / v0 * 100) if v0 > 0 else 0.0,
        }
        
        self.network.enable_link(link_id)
        self.network.update_graph_weights()
        return result
    
    def _test_multiple_blocks(self, link_ids, baseline_metrics, background_state, base_od_demands, equilibrium_assignment):
        """
        Helper method to test blocking multiple links simultaneously.
        
        Args:
            origin: Origin node ID
            destination: Destination node ID
            demand_veh_per_hr: Traffic demand in vehicles per hour
            link_ids: Tuple or list of link IDs to block simultaneously
            baseline_metrics: Baseline metrics dictionary
            
        Returns:
            Dictionary with results
        """
        # block all specified links
        additional_od = []
        for link_id in link_ids:
            if link_id not in self.network.links:
                return {
                    'blocked_links': link_ids,
                    'num_links_blocked': len(link_ids),
                    'error': f'Link {link_id} not found'
                }
            self.network.disable_link(link_id)
            
            additional_od.append((self.network.links[link_id].start, self.network.links[link_id].end, background_state[link_id].get("background_flow_per_hr", 0)))

        self.network.update_graph_weights()

        reroute_err = self._validate_reroute_paths(additional_od)
        if reroute_err:
            for link_id in link_ids:
                self.network.enable_link(link_id)
                self.network.update_graph_weights()
            return {
                'blocked_links': link_ids,
                'num_links_blocked': len(link_ids),
                'error': reroute_err,
                'improvement': False,
            }

        # assign vehicles
        if equilibrium_assignment:
            blocked_od = _merge_od_demands(base_od_demands + additional_od)
            self.assign_user_equillibrium(blocked_od, background_state)
        else:
            blocked_od = additional_od
            self.assign_vehicles(blocked_od)
        
        blocked_metrics = {
            'avg_speed_kmh': self.network.avg_speed(),
            'speed_std': self.network.speed_sd(),
            'total_flow_per_hr': self.network.total_flow(),
            'total_travel_time': self.network.total_travel_time(),
        }
        
        # get results and see if there is improvement
        v0 = baseline_metrics['total_travel_time']
        v1 = blocked_metrics['total_travel_time']
        tol = max(1e-3, 1e-4 * v0) if v0 > 0 else 1e-6
        vht_improvement = v1 < v0 - tol

        speed_improvement = blocked_metrics['avg_speed_kmh'] > baseline_metrics['avg_speed_kmh']

        result = {
            'blocked_links': link_ids,
            'blocked_names': [self.network.links[link_id].section_name for link_id in link_ids],
            'num_links_blocked': len(link_ids),
            'metrics': blocked_metrics,
            'speed_improvement': speed_improvement,
            'vht_improvement': vht_improvement,
            'braess_paradox': vht_improvement,
            'speed_change_pct': ((blocked_metrics['avg_speed_kmh'] - baseline_metrics['avg_speed_kmh']) 
                                / baseline_metrics['avg_speed_kmh'] * 100) if baseline_metrics['avg_speed_kmh'] > 0 else 0,
            'vht_change_pct': ((v1 - v0) / v0 * 100) if v0 > 0 else 0.0,
        }

        for link_id in link_ids:
            self.network.enable_link(link_id)
        
        self.network.update_graph_weights()
        return result
