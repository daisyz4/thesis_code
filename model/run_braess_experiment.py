"""
run_braess_experiment.py

Main script to run Braess paradox experiments.
Tests whether blocking roads can improve traffic flow.

This version also saves structured results to disk so that they can be
visualized later by `plot_braess_results.py`.
"""
import sys
import os
import argparse
import json
from datetime import datetime
import random

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from read_data import load_rtm_network, load_traffic_counts, map_match_counts_to_network, build_network_from_matched_data
from greenshields import GreenshieldsModel
from simulation import TrafficSimulation

def find_origin_destination_nodes(network, num_candidates=10):
    """
    Find good origin-destination pairs for testing Braess paradox.
    Ranks nodes by total observed volume on incident links (sum of each
    adjacent link's traffic count).
    
    Args:
        network: RoadNetwork object
        num_candidates: Number of candidate OD pairs to return
        
    Returns:
        List of (origin, destination) tuples
    """
    node_volume = {}
    for link in network.links.values():
        v = getattr(link, "volume", 0.0) or 0.0
        node_volume[link.start] = node_volume.get(link.start, 0.0) + float(v)
        node_volume[link.end] = node_volume.get(link.end, 0.0) + float(v)

    sorted_nodes = sorted(node_volume.items(), key=lambda x: x[1], reverse=True)
    
    top_nodes = [node for node, _ in sorted_nodes[:num_candidates]]
    random.shuffle(top_nodes)
    
    # create random OD pairs from top nodes -- most nodes will probably be used once
    od_pairs = []
    for i, origin in enumerate(top_nodes):
        for destination in top_nodes[i+1:]:
            # check if path exists
            if network.shortest_path(origin, destination):
                od_pairs.append((origin, destination))
                break
        if len(od_pairs) >= num_candidates/2:
            break
    
    return od_pairs


def estimate_demand_from_network(network):
    """
    Estimate total traffic demand from network volumes.
    
    Args:
        network: RoadNetwork object
        
    Returns:
        Estimated demand in vehicles per hour
    """
    total_volume = sum(link.volume for link in network.links.values())
    return total_volume / len(network.links) if network.links else 0.0


def get_link_display_info(network, link_id):
    """
    Get human-readable information about a link.
    
    Args:
        network: RoadNetwork object
        link_id: Link ID to look up
        
    Returns:
        String with link identifying information
    """
    if link_id not in network.links:
        return link_id
    
    link = network.links[link_id]
    info_parts = [link_id]
    
    if link.section_name:
        info_parts.append(f"Section: {link.section_name}")
    if link.posted_speed:
        info_parts.append(f"Speed: {link.posted_speed} km/h")
    if link.length_km:
        info_parts.append(f"Length: {link.length_km:.3f} km")
    
    return " | ".join(info_parts)


def display_single_od_results(results, od_pair_str, network=None):
    """
    Display results for a single OD pair experiment.
    
    Args:
        results: Results dictionary from test_braess_paradox
        od_pair_str: String describing the OD pair
        network: RoadNetwork object (optional, for displaying link info)
    """
    print(f"\n{'=' * 70}")
    print(f"RESULTS FOR {od_pair_str}")
    print("=" * 70)
    
    print("\nBASELINE (All links active):")
    baseline = results['baseline']
    print(f"  Average speed: {baseline['avg_speed_kmh']:.2f} km/h")
    print(f"  Total flow: {baseline['total_flow_per_hr']:.2f} veh/hr")
    print(f"  Total vehicle-hours (system cost): {baseline.get('total_travel_time', float('nan')):.4f}")
    
    # find Braess paradox cases
    braess_cases = [r for r in results['blocked_scenarios'] 
                    if r.get('braess_paradox', False) and 'error' not in r]
    
    print(f"\nBRAESS PARADOX CASES FOUND: {len(braess_cases)}")
    print("(Counted when total vehicle-hours fall after blocking; see simulation docstring.)")
    
    if braess_cases:
        print("\nBlocking scenarios that improve traffic:")
        print("(Negative vht_change_pct means lower system travel cost.)")
        # sort by time improvement (most negative = best)
        sorted_cases = sorted(
            braess_cases,
            key=lambda x: x.get('vht_change_pct', x.get('time_change_pct', 0)),
        )
        for case in sorted_cases[:30]:  # Show top 10
            if 'blocked_links' in case:
                # multi-link blocking
                blocked_links = case['blocked_links']
                if network:
                    link_infos = [get_link_display_info(network, lid) for lid in blocked_links]
                    links_str = '\n    '.join(link_infos)
                    print(f"\n  Links blocked ({case['num_links_blocked']}):")
                    print(f"    {links_str}")
                else:
                    links_str = ', '.join(blocked_links)
                    print(f"\n  Links blocked ({case['num_links_blocked']}): {links_str}")
            else:
                # single-link blocking (backward compatibility)
                link_id = case.get('link_id', 'unknown')
                if network:
                    link_info = get_link_display_info(network, link_id)
                    print(f"\n  Link: {link_info}")
                else:
                    print(f"\n  Link: {link_id}")

            print(f"    Speed change (link-mean): {case['speed_change_pct']:+.2f}%")
            print(f"    VHT change: {case.get('vht_change_pct', float('nan')):+.4f}% (negative = lower system cost)")
            print(f"    New avg speed: {case['metrics']['avg_speed_kmh']:.2f} km/h")
    else:
        print("\n  No Braess paradox cases found for this OD pair.")


def _ensure_results_dir():
    """Return path to results directory, creating it if needed."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    return results_dir


def _json_default(obj):
    """Fallback converter for non-JSON-serializable objects."""
    # Avoid importing optional deps here; just coerce common scalar-like types.
    try:
        if hasattr(obj, "item") and callable(obj.item):
            return obj.item()
    except Exception:
        pass

    # Convert NaN/inf to string so JSON stays valid
    if isinstance(obj, float) and (obj != obj or obj in (float('inf'), float('-inf'))):
        return str(obj)

    return str(obj)


def main():
    """
    Main function to run Braess paradox experiments.
    """
    # parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Run Braess paradox experiments on road network',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Examples:
            # Test 0 OD pairs, only rerouting existing flows (default)
            python run_braess_experiment.py
            
            # Test blocking up to 3 links simultaneously
            python run_braess_experiment.py --max-links-to-block 3
            
            # Test 5 OD pairs with up to 2 links blocked
            python run_braess_experiment.py --num-od-pairs 5 --max-links-to-block 2
        """
    )
    parser.add_argument(
        '--num-od-pairs',
        type=int,
        default=0,
        help='Number of OD pairs to test (default: rerouting existing flows only).'
    )
    parser.add_argument(
        '--num-links-to-block',
        type=int,
        default=1,
        help='Number of links to block simultaneously (default: 1). '
    )
    parser.add_argument(
        '--equilibrium-assignment',
        type=int,
        default=1,
        help='Whether to assign vehicles with msa or not, 1 is MSA and 0 is sequential (default: 1). '
    )
        
    args = parser.parse_args()
    
    print("=" * 70)
    print("BRAESS PARADOX EXPERIMENT")
    print("=" * 70)
    print(f"Mode: Testing {args.num_od_pairs} OD pair(s)")
    print(f"Max links to block simultaneously: {args.num_links_to_block}")
    
    # load data
    print("\n1. Loading data...")
    counts_path = "data/traffic_counts.csv"
    rtm_network_path = "data/RTM_Road_Network_Scenarios_20251116.csv"
    
    counts_gdf = load_traffic_counts(counts_path)
    rtm_network_gdf = load_rtm_network(rtm_network_path)
    
    print(f"   RTM network segments: {len(rtm_network_gdf)}")
    print(f"   Traffic count segments: {len(counts_gdf)}")
    
    # match traffic counts to network
    print("\n2. Matching traffic counts to network...")
    matched_gdf = map_match_counts_to_network(
        counts_gdf,
        rtm_network_gdf,
        max_distance=1e-3,
        max_angle_diff=30
    )
    
    if len(matched_gdf) == 0:
        print("ERROR: No matches found. Cannot proceed.")
        return
    
    print(f"   Matched segments: {len(matched_gdf)}")
    
    filtered_rows = matched_gdf[matched_gdf['POSTED SPEED'] == 0]["Counts_Geometry"]
    print("0 SPEED POSTED", filtered_rows)
    
    # build network
    print("\n3. Building road network...")
    network = build_network_from_matched_data(matched_gdf)
    print(f"   Network links: {len(network.links)}")
    print(f"   Network nodes: {len(network.G.nodes())}")
    
    # initialize Greenshields model
    print("\n4. Initializing Greenshields model...")
    greenshields_model = GreenshieldsModel(
        free_flow_speed_kmh=40.0,
        jam_density_vpkm=130.0
    )
    print(f"   Free-flow speed: {greenshields_model.vf} km/h")
    print(f"   Jam density: {greenshields_model.kj} veh/km/lane")
    
    # initialize simulation
    print("\n5. Initializing traffic simulation...")
    simulation = TrafficSimulation(network, greenshields_model, time_window_hours=24.0)
    
    # compute initial link properties
    print("\n6. Computing initial link properties...")
    simulation.compute_link_properties()
    
    print(f"   Average speed: {network.avg_speed():.2f} km/h")
    print(f"   Total flow: {network.total_flow():.2f} veh/hr")
    
    # find origin-destination pairs
    print("\n7. Finding origin-destination pairs...")
    if args.num_od_pairs > 0:
        search_candidates = args.num_od_pairs * 2
        od_pairs = find_origin_destination_nodes(network, num_candidates=search_candidates)
        od_pairs = od_pairs[:args.num_od_pairs]
    else:
        od_pairs = []
    
    if args.num_od_pairs > 0 and not od_pairs:
        print("ERROR: No valid OD pairs found.")
        return
    
    if args.num_od_pairs > 0:
        print(f"   Found {len(od_pairs)} OD pairs")
    
    # estimate demand
    demand = estimate_demand_from_network(network)
    print(f"   Estimated demand: {demand:.2f} veh/hr")
    
    # run Braess paradox test(s)
    print("\n8. Running Braess paradox experiment...")
    print(f"   Assigning {len(od_pairs)} OD pair(s) jointly")
    od_demands = [(o, d, demand) for (o, d) in od_pairs]
    results = simulation.test_braess_paradox(
        od_demands=od_demands,
        num_links_to_block=args.num_links_to_block,
        equilibrium_assignment=bool(args.equilibrium_assignment)
    )

    label = f"{len(od_pairs)} pairs"
    display_single_od_results(results, label, network)

    # save structured results
    results_dir = _ensure_results_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"braess_{len(od_pairs)}OD_maxLinks{args.num_links_to_block}_isMSA{bool(args.equilibrium_assignment)}_{timestamp}.json"

    output_path = os.path.join(results_dir, filename)
    all_results = {}
    all_results["background"] = results["background"]
    all_results["baseline"] = results["baseline"]
    all_results["blocked"] = [result for result in results["blocked_scenarios"] if "error" not in result and result["braess_paradox"]]
    
    experiment_data = {
        "num_od_pairs": len(od_pairs),
        "num_links_to_block": args.num_links_to_block,
        "od_pairs": [{"index": i, "origin": o, "destination": d} for i, (o, d) in enumerate(od_pairs)],
        "baseline_assignment": "user_equilibrium",
        "all_results": [all_results],
    }
    with open(output_path, "w") as f:
        json.dump(experiment_data, f, indent=2, default=_json_default)
    print(f"\nSaved detailed results to: {output_path}")
    
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

