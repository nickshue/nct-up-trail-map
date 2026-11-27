#!/usr/bin/env python3
"""Build a chapter-segment GeoJSON from the NCTA's official public centerline.

Source: North Country Trail Association, "North Country Trail (Public)" feature
service (owner nctgis), layer 2 "North Country Trail - Public":
  https://services2.arcgis.com/UfGVyqUm4GHa2zrj/arcgis/rest/services/nct_public/FeatureServer/2

The script pulls every NCT centerline piece inside a bounding box, snaps their
endpoints into a graph, and walks the shortest connected path from the
segment's start point to its end point. That keeps it rerunnable when NCTA
edits the line (reroutes) without hand-picking feature IDs.

Usage (segment 22, the defaults):
    python3 scripts/ncta_segment.py
Another segment:
    python3 scripts/ncta_segment.py --start 46.64,-87.66 --end 46.63,-87.79 \
        --bbox=-87.81,46.58,-87.65,46.68 --name "Segment N ..." \
        --doc docs/segment-n.pdf --out segments/segment-n.geojson
Offline / testing:
    --cache raw.json   (list of [objectid, trail_stat, coords] or a GeoJSON
                        FeatureCollection saved from the service)
"""
import argparse
import heapq
import json
import math
import sys
import urllib.parse
import urllib.request

SERVICE = ("https://services2.arcgis.com/UfGVyqUm4GHa2zrj/arcgis/rest/services/"
           "nct_public/FeatureServer/2/query")

SEG22 = dict(
    start="46.642719,-87.660988",   # CR 510 tree farm parking (chapter PDF)
    end="46.639558,-87.791880",     # Red Rd parking / Silver Lake Rd (chapter PDF)
    bbox="-87.80,46.58,-87.655,46.68",
    name="Segment 22 CR 510 Tree Farm Parking to Silver Lake Rd via the Red Rd",
    doc="docs/segment-22-red-rd-cr-510-to-silver-lake-rd-via-red-rd.pdf",
    out="segments/segment-22-cr-510-to-silver-lake-rd-via-red-rd.geojson",
    points=[
        ("Start: CR 510 Tree Farm Parking", 46.642719, -87.660988),
        ("End: Red Rd Parking (Silver Lake Rd)", 46.639558, -87.791880),
        ("Water access + porta potty (Clark Creek bridge)", 46.608874, -87.703229),
    ],
)

SNAP_M = 5.0  # endpoints closer than this are treated as the same node


def dist_m(a, b):
    """Haversine distance in metres between [lon, lat] pairs."""
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371008.8 * math.asin(math.sqrt(h))


def line_len(coords):
    return sum(dist_m(coords[i], coords[i + 1]) for i in range(len(coords) - 1))


def fetch(bbox):
    params = urllib.parse.urlencode({
        "geometry": bbox, "geometryType": "esriGeometryEnvelope", "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects", "outSR": 4326,
        "outFields": "OBJECTID,trail_stat", "returnGeometry": "true",
        "geometryPrecision": 6, "f": "geojson",
    })
    with urllib.request.urlopen(f"{SERVICE}?{params}", timeout=60) as r:
        return json.load(r)


def to_pieces(data):
    """Normalise service GeoJSON or the compact cache into (id, stat, coords)."""
    pieces = []
    if isinstance(data, list):
        return [(i, s, c) for i, s, c in data]
    for f in data["features"]:
        g, p = f["geometry"], f["properties"]
        lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for ln in lines:
            pieces.append((p.get("OBJECTID"), p.get("trail_stat"), ln))
    return pieces


def build_path(pieces, start, end):
    nodes = []  # representative [lon, lat]

    def node_for(pt):
        for i, n in enumerate(nodes):
            if dist_m(n, pt) <= SNAP_M:
                return i
        nodes.append(pt)
        return len(nodes) - 1

    adj = {}
    for idx, (_, _, c) in enumerate(pieces):
        a, b = node_for(c[0]), node_for(c[-1])
        w = line_len(c)
        adj.setdefault(a, []).append((b, idx, False, w))
        adj.setdefault(b, []).append((a, idx, True, w))

    s = min(range(len(nodes)), key=lambda i: dist_m(nodes[i], start))
    e = min(range(len(nodes)), key=lambda i: dist_m(nodes[i], end))
    print(f"start snaps {dist_m(nodes[s], start):.0f} m, "
          f"end snaps {dist_m(nodes[e], end):.0f} m", file=sys.stderr)

    best, prev, pq = {s: 0.0}, {}, [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == e:
            break
        if d > best.get(u, math.inf):
            continue
        for v, idx, rev, w in adj.get(u, []):
            if d + w < best.get(v, math.inf):
                best[v], prev[v] = d + w, (u, idx, rev)
                heapq.heappush(pq, (d + w, v))
    if e not in best:
        sys.exit("No connected path between start and end; widen --bbox or "
                 "check for a gap in the NCTA data.")

    steps, n = [], e
    while n != s:
        u, idx, rev = prev[n]
        steps.append((idx, rev))
        n = u
    steps.reverse()

    coords, used = [], []
    for idx, rev in steps:
        oid, stat, c = pieces[idx]
        c = c[::-1] if rev else c
        coords.extend(c if not coords else c[1:])
        used.append((oid, stat, line_len(c)))
    return coords, used


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("start", "end", "bbox", "name", "doc", "out"):
        ap.add_argument(f"--{k}", default=SEG22[k])
    ap.add_argument("--cache", help="read features from this file instead of the service")
    ap.add_argument("--no-points", action="store_true",
                    help="skip the segment-22 trailhead/water points")
    a = ap.parse_args()

    latlon = lambda s: [float(s.split(",")[1]), float(s.split(",")[0])]
    data = json.load(open(a.cache)) if a.cache else fetch(a.bbox)
    coords, used = build_path(to_pieces(data), latlon(a.start), latlon(a.end))

    m2mi = 1 / 1609.344
    trail = sum(l for _, s, l in used if s == "NCT") * m2mi
    road = sum(l for _, s, l in used if s != "NCT") * m2mi
    print(f"{len(used)} NCTA pieces, {len(coords)} points: "
          f"{trail:.2f} mi off-road + {road:.2f} mi on-road = {trail + road:.2f} mi",
          file=sys.stderr)
    print("OBJECTIDs in order: " + " ".join(str(o) for o, _, _ in used), file=sys.stderr)

    feats = [{
        "type": "Feature",
        "properties": {"kind": "line", "name": a.name, "doc": a.doc,
                       "source": "NCTA nct_public FeatureServer/2"},
        "geometry": {"type": "LineString", "coordinates": coords},
    }]
    if not a.no_points and a.out == SEG22["out"]:
        for name, lat, lon in SEG22["points"]:
            feats.append({"type": "Feature",
                          "properties": {"kind": "point", "name": name},
                          "geometry": {"type": "Point", "coordinates": [lon, lat]}})

    with open(a.out, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
