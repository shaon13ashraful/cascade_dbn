"""
data_loader.py
==============
Loads the SNAP Higgs Twitter Dataset files and builds:
  - A directed NetworkX graph (social/follower network)
  - A weighted retweet graph
  - Per-user engagement time series (15-min bins)
  - Cascade labels (binary)

If the real dataset files are not present, a realistic synthetic dataset
is generated so the full pipeline can be exercised immediately.
"""

import os
import gzip
import numpy as np
import pandas as pd
import networkx as nx
from typing import Tuple, Dict, List

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
CASCADE_THRESHOLD_REAL   = 50       # for real dataset (456K users)
CASCADE_THRESHOLD_SYNTH  = 6       # for synthetic (2K users)
CASCADE_WINDOW_SEC       = 6 * 3600
BIN_SECONDS              = 15 * 60


# ─────────────────────────────────────────────
# Synthetic data generator
# ─────────────────────────────────────────────

def _generate_synthetic(n_users=2000, n_events=15000,
                         n_cascade_sources=50, cascade_size=8, seed=42):
    rng = np.random.default_rng(seed)

    social = nx.scale_free_graph(n_users, seed=seed).to_directed()
    social = nx.DiGraph(social)
    users = sorted(set(social.nodes()))

    rt_graph = nx.DiGraph()
    rt_graph.add_nodes_from(users)
    n_edges = 8000
    src_e = rng.choice(users, size=n_edges)
    dst_e = rng.choice(users, size=n_edges)
    for u, v in zip(src_e, dst_e):
        if u != v:
            w = rt_graph.get_edge_data(u, v, default={}).get("weight", 0)
            rt_graph.add_edge(u, v, weight=w + 1)

    t0 = 1341100800
    duration = 7 * 24 * 3600
    timestamps = rng.integers(t0, t0 + duration, size=n_events)
    u1 = rng.choice(users, size=n_events)
    u2 = rng.choice(users, size=n_events)
    etypes = rng.choice(["RT","RE","MT"], size=n_events, p=[0.7,0.2,0.1])
    rows = [{"user1":int(a),"user2":int(b),"timestamp":int(ts),"type":et}
            for a,b,ts,et in zip(u1,u2,timestamps,etypes) if a!=b]

    # Inject cascade sources
    cascade_sources = rng.choice(users, size=n_cascade_sources, replace=False)
    for src_user in cascade_sources:
        others = [u for u in users if u != src_user]
        retweeters = rng.choice(others, size=cascade_size, replace=False)
        t_start = int(rng.integers(t0, t0 + duration - 3600))
        for i, ret in enumerate(retweeters):
            rows.append({"user1":int(ret),"user2":int(src_user),
                         "timestamp":t_start + i*300,"type":"RT"})
            w = rt_graph.get_edge_data(ret, src_user, default={}).get("weight",0)
            rt_graph.add_edge(ret, src_user, weight=w+1)

    activity = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return social, rt_graph, activity


# ─────────────────────────────────────────────
# Real file loaders
# ─────────────────────────────────────────────

def _load_edgelist_gz(path, weighted=False):
    G = nx.DiGraph()
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            if weighted and len(parts) >= 3:
                G.add_edge(u, v, weight=float(parts[2]))
            else:
                G.add_edge(u, v)
    return G


def _load_activity_gz(path):
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                rows.append({"user1":int(parts[0]),"user2":int(parts[1]),
                             "timestamp":int(parts[2]),"type":parts[3]})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────

def build_engagement_series(activity, users, bin_sec=BIN_SECONDS):
    t_min = int(activity["timestamp"].min())
    t_max = int(activity["timestamp"].max())
    n_bins = int(np.ceil((t_max - t_min) / bin_sec)) + 1
    bins = np.arange(n_bins) * bin_sec + t_min

    user_idx = {u: i for i, u in enumerate(users)}
    E = np.zeros((len(users), n_bins), dtype=np.float32)

    for _, row in activity.iterrows():
        b = int((int(row["timestamp"]) - t_min) / bin_sec)
        if row["user1"] in user_idx:
            E[user_idx[row["user1"]], b] += 1.0
        if row["user2"] in user_idx:
            E[user_idx[row["user2"]], b] += 0.5

    return E, bins, users


def build_cascade_labels(activity, users, threshold, window_sec=CASCADE_WINDOW_SEC):
    rt = activity[activity["type"] == "RT"].copy()
    label = np.zeros(len(users), dtype=np.int32)
    user_idx = {u: i for i, u in enumerate(users)}

    for src, grp in rt.groupby("user2"):
        if src not in user_idx:
            continue
        grp_sorted = grp.sort_values("timestamp")
        t_arr = grp_sorted["timestamp"].values
        u_arr = grp_sorted["user1"].values
        for start_i in range(len(t_arr)):
            mask = (t_arr >= t_arr[start_i]) & (t_arr < t_arr[start_i] + window_sec)
            if len(set(u_arr[mask])) >= threshold:
                label[user_idx[src]] = 1
                break

    return label


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def load_dataset(data_dir="data"):
    social_path   = os.path.join(data_dir, "higgs-social_network.edgelist.gz")
    retweet_path  = os.path.join(data_dir, "higgs-retweet_network.edgelist.gz")
    activity_path = os.path.join(data_dir, "higgs-activity_time.txt.gz")

    files_exist = all(os.path.exists(p) for p in [social_path, retweet_path, activity_path])

    if files_exist:
        print("[DATA] Loading real SNAP Higgs Twitter dataset ...")
        social   = _load_edgelist_gz(social_path)
        retweet  = _load_edgelist_gz(retweet_path, weighted=True)
        activity = _load_activity_gz(activity_path)
        threshold = CASCADE_THRESHOLD_REAL
        print(f"[DATA] Nodes: {social.number_of_nodes():,}  Edges: {social.number_of_edges():,}")
    else:
        print("[DATA] Real dataset not found — generating synthetic data ...")
        print("[DATA] (Put SNAP Higgs .gz files in data/ to use real data)")
        social, retweet, activity = _generate_synthetic()
        threshold = CASCADE_THRESHOLD_SYNTH
        print(f"[DATA] Synthetic: {social.number_of_nodes()} nodes, {len(activity)} events")

    users = sorted(set(social.nodes()))
    print("[DATA] Building engagement time series ...")
    E, bins, users = build_engagement_series(activity, users)
    print(f"[DATA] E shape: {E.shape}  (users x time_bins)")

    print(f"[DATA] Building cascade labels (threshold={threshold}) ...")
    labels = build_cascade_labels(activity, users, threshold=threshold)
    pos = labels.sum()
    print(f"[DATA] Cascades: {pos}/{len(labels)} ({100*pos/len(labels):.2f}% positive)")

    return dict(social_graph=social, retweet_graph=retweet, activity=activity,
                E=E, bins=bins, users=users, labels=labels)
