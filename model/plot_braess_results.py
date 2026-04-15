"""
plot_braess_results.py

Read saved Braess paradox experiment results and create summary diagrams.

Each input JSON file is produced by `run_braess_experiment.py` and contains:
- The number of OD pairs tested
- The maximum number of links blocked simultaneously
- Detailed results for each OD pair and blocking scenario

The plots highlight:
- How many Braess cases occur when blocking 1 vs multiple links
- Which link combinations improve traffic (Braess paradox cases)
- How Braess cases are distributed across OD pairs
"""

import argparse
import json
import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.lines as mlines

from read_data import (
    load_rtm_network,
    load_traffic_counts,
    map_match_counts_to_network,
)

def load_results(path):
    with open(path, "r") as f:
        return json.load(f)

def extract_braess_records(data):
    """
    Flatten Braess paradox scenarios across all OD pairs into a list of records.
    """
    # get all data
    od_pairs = data.get("od_pairs", [])
    all_results = data.get("all_results", [])

    records = []
    
    # loop through results
    for od_idx, results in enumerate(all_results):
        if od_idx >= len(od_pairs):
            origin = destination = None
        else:
            origin = od_pairs[od_idx].get("origin")
            destination = od_pairs[od_idx].get("destination")

        # get the blocked cases
        scenarios = results.get("blocked", [])
        for scen in scenarios:
            if scen.get("braess_paradox", False) and "error" not in scen:
                blocked_links = scen.get("blocked_links")
                blocked_names = scen.get("blocked_names")

                num_links_blocked = scen.get(
                    "num_links_blocked",
                    len(blocked_links) if blocked_links else 1,
                )

                records.append(
                    {
                        "od_index": od_idx,
                        "origin": origin,
                        "destination": destination,
                        "blocked_links": blocked_links,
                        "blocked_names": blocked_names,
                        "num_links_blocked": num_links_blocked,
                        "vht_change_pct": scen.get("vht_change_pct", 0.0),
                        "speed_change_pct": scen.get("speed_change_pct", 0.0),
                    }
                )

    return records, od_pairs


def _rebuild_matched_gdf(counts_path, rtm_network_path, max_distance=1e-3, max_angle_diff=30):
    """
    Rebuild the matched GeoDataFrame so we can recover geometries for link IDs.

    Link IDs in the simulation are `link_{idx}` where `idx` is the row index of
    the matched GeoDataFrame used to build the network.
    """
    counts_gdf = load_traffic_counts(counts_path)
    rtm_network_gdf = load_rtm_network(rtm_network_path)
    matched_gdf = map_match_counts_to_network(
        counts_gdf,
        rtm_network_gdf,
        max_distance=max_distance,
        max_angle_diff=max_angle_diff,
    )
    if len(matched_gdf) == 0:
        return matched_gdf
    matched_gdf = matched_gdf.reset_index(drop=True)
    matched_gdf["link_id"] = [f"link_{i}" for i in range(len(matched_gdf))]
    return matched_gdf

def plot_network_with_blocked_links(matched_gdf, blocked_links, out_path, title=None):
    """
    Plot the matched network (RTM geometries), highlighting blocked links.
    """
    if matched_gdf is None or len(matched_gdf) == 0:
        print("No matched geometries available; skipping network plot.")
        return

    gdf = matched_gdf.copy()
    if "RTM_Geometry" in gdf.columns:
        gdf = gdf.set_geometry("RTM_Geometry")
    elif gdf.geometry.name != "RTM_Geometry":
        pass

    blocked_links = set(blocked_links or [])
    gdf["is_blocked"] = gdf["link_id"].isin(blocked_links)

    _, ax = plt.subplots(figsize=(14, 12))

    # base network
    gdf.loc[~gdf["is_blocked"]].plot(
        ax=ax,
        color="#4C72B0",
        linewidth=0.6,
        alpha=0.25,
        label="Active links",
    )

    # blocked links
    if blocked_links:
        gdf.loc[gdf["is_blocked"]].plot(
            ax=ax,
            color="#C44E52",
            linewidth=2.2,
            alpha=0.95,
            label="Blocked links",
        )

    # plot
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title or "Network with blocked links highlighted")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved plot: {out_path}")


def plot_zoomed_improvement_views(matched_gdf, top_records, out_dir, pad_deg=0.01, max_plots=6):
    """
    Create zoomed-in plots around the blocked links in the most improving scenarios.
    """
    if matched_gdf is None or len(matched_gdf) == 0:
        print("No matched geometries available; skipping zoom plots.")
        return

    gdf = matched_gdf.copy()
    if "RTM_Geometry" in gdf.columns:
        gdf = gdf.set_geometry("RTM_Geometry")

    os.makedirs(out_dir, exist_ok=True)

    for rank, rec in enumerate(top_records[:max_plots], start=1):
        blocked = set(rec.get("blocked_links") or [])
        blocked_names = rec.get("blocked_names" or [])

        blocked_gdf = gdf[gdf["link_id"].isin(blocked)]
        if len(blocked_gdf) == 0:
            continue

        # compute bounds around blocked links
        minx, miny, maxx, maxy = blocked_gdf.total_bounds
        minx -= pad_deg
        miny -= pad_deg
        maxx += pad_deg
        maxy += pad_deg

        view = gdf.cx[minx:maxx, miny:maxy]
        if len(view) == 0:
            view = gdf  # fallback

        _, ax = plt.subplots(figsize=(10, 9))
        view.plot(ax=ax, color="#4C72B0", linewidth=1.0, alpha=0.25)
        blocked_gdf.plot(ax=ax, color="#C44E52", linewidth=3.0, alpha=0.95)

        ax.set_aspect("equal")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        od_idx = rec.get("od_index")
        od_part = f"OD {od_idx + 1}" if isinstance(od_idx, int) else "OD"
        vht_change = rec.get("vht_change_pct", 0.0)
        ax.set_title(
            f"Zoom view {rank}: {od_part}, time change {vht_change:+.3f}%\n"
            f"Blocked: {', '.join(blocked_names)}"
        )

        out_path = os.path.join(out_dir, f"zoom_top_{rank:02d}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        print(f"Saved plot: {out_path}")

def plot_top_n_links_together(matched_gdf, top_records, n, out_dir, title=None):
    """
    Plot the matched network (RTM geometries), highlighting top n blocked links. Only for maxLinks = 1
    """
    if matched_gdf is None or len(matched_gdf) == 0:
        print("No matched geometries available; skipping network plot.")
        return

    if len(top_records[0]["blocked_links"]) != 1:
        print("maxLinks != 1")
        return
    
    os.makedirs(out_dir, exist_ok=True)

    gdf = matched_gdf.copy()
    if "RTM_Geometry" in gdf.columns:
        gdf = gdf.set_geometry("RTM_Geometry")
    elif gdf.geometry.name != "RTM_Geometry":
        # best-effort: keep existing geometry
        pass

    # blocked_links = set(blocked_links or [])
    blocked_link_info = top_records[:n]
    blocked_links_names = {x["blocked_links"][0]: x["blocked_names"][0] for x in blocked_link_info}
    blocked_links = blocked_links_names.keys()
    
    gdf["is_blocked"] = gdf["link_id"].isin(blocked_links)

    fig, ax = plt.subplots(figsize=(14, 12))

    # base network
    gdf.loc[~gdf["is_blocked"]].plot(
        ax=ax,
        color="#4C72B0",
        linewidth=0.6,
        alpha=0.25,
        label="Active links",
    )

    # Generate distinct colors
    cmap = cm.get_cmap("tab10", len(blocked_links))

    legend_handles = []

    # plot each blocked link separately
    for i, link_id in enumerate(blocked_links):
        subset = gdf[gdf["link_id"] == link_id]
        color = cmap(i)

        subset.plot(
            ax=ax,
            color=color,
            linewidth=2.5,
            alpha=0.95,
        )

        # create legend entry
        label = blocked_links_names.get(link_id, link_id)
        legend_handles.append(
            mlines.Line2D([], [], color=color, linewidth=2.5, label=label)
        )
    
    print("LEGEND HANDLES", legend_handles)

    # add base network legend manually
    legend_handles.insert(
        0,
        mlines.Line2D([], [], color="#4C72B0", linewidth=2, alpha=0.5, label="Active links")
    )
    print("legend handles after", legend_handles)

    ax.set_aspect("equal")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title or "Network with blocked links highlighted")
    ax.legend(handles=legend_handles, loc="upper right")
    
    out_path = os.path.join(out_dir, f"top_{n}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved plot: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot Braess paradox experiment results from JSON file",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to JSON results file produced by run_braess_experiment.py",
    )

    args = parser.parse_args()

    data = load_results(args.input)
    records, od_pairs = extract_braess_records(data)

    meta = {
        "num_od_pairs": data.get("num_od_pairs", len(od_pairs)),
        "num_links_to_block": data.get("num_links_to_block"),
    }

    # derive default output prefix if not provided
    base, _ = os.path.splitext(args.input)
    
    # put all outputs in a folder inside the results folder
    out_dir = base
    os.makedirs(out_dir, exist_ok=True)
    output_prefix = os.path.join(out_dir, os.path.basename(base))

    print(
        f"Loaded {len(records)} Braess paradox cases across "
        f"{meta['num_od_pairs']} OD pair(s)."
    )
    
    print(f"Number of links blocked simultaneously in this run: {meta['num_links_to_block']}")

    # visualize with a map
    counts_path = "data/traffic_counts.csv"
    rtm_network_path = "data/RTM_Road_Network_Scenarios_20251116.csv"
    try:
        matched_gdf = _rebuild_matched_gdf(counts_path, rtm_network_path)
    except Exception as e:
        print(f"Failed to rebuild matched geometries for map plots: {e}")
        matched_gdf = None

    if matched_gdf is not None and len(matched_gdf) > 0:
        # sort by travel-time improvement (most negative)
        top_recs = sorted(records, key=lambda r: r.get("vht_change_pct", 0.0))[:10]

        # full-network plots
        maps_dir = os.path.join(os.path.dirname(output_prefix), "maps")
        os.makedirs(maps_dir, exist_ok=True)
        for i, rec in enumerate(top_recs, start=1):
            blocked = rec.get("blocked_links") or []
            vht_change = rec.get("vht_change_pct", 0.0)
            out_path = os.path.join(maps_dir, f"network_blocked_top_{i:02d}.png")
                    
            link_names = ", ".join(rec.get("blocked_names"))
                
            plot_network_with_blocked_links(
                matched_gdf,
                blocked,
                out_path,
                title=f"Blocked links: {link_names}\n Highlighted (top {i}, time change {vht_change:+.3f}%)",
            )

        # zoomed views
        zoom_dir = os.path.join(os.path.dirname(output_prefix), "zoom")
        plot_zoomed_improvement_views(matched_gdf, top_recs, zoom_dir)
        
        # top n
        n = 10
        top_n_dir = os.path.join(os.path.dirname(output_prefix), "top_n")
        plot_top_n_links_together(matched_gdf, top_recs, n, top_n_dir)

    plt.show()


if __name__ == "__main__":
    main()

