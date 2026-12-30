#!/usr/bin/env python3
"""
gtfs_to_network.py - convert the Bogota GTFS (TransMilenio + SITP) into one compact network.json
for the TM Commute app.

Usage
    pip install pandas numpy
    python gtfs_to_network.py GTFS_20260929.zip -o network.json
    python gtfs_to_network.py GTFS_20260929.zip -o network.json --gzip      # also writes network.json.gz

Input can be the .zip or an unzipped folder. The 575 MB stop_times.txt is streamed in chunks and never
unzipped to disk. Needs roughly 2-3 GB of RAM and 1-2 minutes.

What it produces (format 1)
{
  "format": 1,
  "meta": {feed_version, valid_from, valid_to, generated, source, counts..., "fare": {price, currency, transfer_min}},
  "overrides": {"2026-11-02": "U", ...},     # dates whose service differs from their weekday (holidays)
  "stations": [{"id","name","kind","lat","lon","code"?,"alt"?:[platform stop ids]}, ...],
             # trunk stations also "plats": {"platform label": [lat,lon]}, for the walk between platforms (app 4.0.43)
  "walks":    [[stationA, stationB, minutes], ...],            # undirected walking links (from coordinates)
  "patterns": [{"route","name","kind","route_id","stops":[station idx...],"off":[seconds from 1st stop...],
                "shape": index into "shapes" (absent when the feed has no shape for the pattern),
                "arc": [metres along that path to the first stop, then to each next stop...] (from shape_dist_traveled),
                "plat": {"<stop index>": "platform label"} (only stations whose platforms differ between lines),
                "svc":{"W":{"n":[27 trips per hour],"f":[27 ride-time factors]}, "S":{...}, "U":{...}}}, ...],
  "shapes":   ["<encoded polyline>", ...]       # the road path of each line (from shapes.txt), see encode_polyline
}
- "shapes": each string is a Google "encoded polyline" (precision 1e-5 degrees, about 1 m) of a shape that
  shapes.txt gives, simplified so it stays within --shape-tolerance metres of the original. The app draws a ride
  along it instead of straight lines between stops. A pattern uses the shape most of its trips use.
- Day types: W = weekday (Mon-Fri), S = Saturday, U = Sunday / holiday. Hours 0..26 (GTFS goes past 24:00).
- Station "kind": trunk (TransMilenio trunk stations, platforms merged into their parent station), feeder
  (TM feeder / dual street stops), zonal (SITP stops), cable (TransMiCable).
- Pattern "kind": trunk, dual, feeder, zonal, cable, other (from the GTFS agency name).
- A pattern is one directed stop sequence of a route. off[i] = typical seconds from the first stop to stop i.
  A station may appear more than once in a pattern (loops, out-and-back trips such as TransMiCable), so the
  app must identify a position on a pattern by (pattern, index in stops), not by station.
- svc.n[h] = trips starting in hour h (headway = 60 / n minutes). svc.f[h] = how much slower/faster than
  the typical trip a trip starting in that hour is (ride time = off * f), so peak-hour slowdowns are kept.
- svc.d (optional, app 4.0.42; older apps skip it) = exact departures from the first stop, in whole minutes of the service
  day, each stored as the minutes since the one before: the first departure of the day, then every one from 20:00 on
  (LATE_FROM; at least the last one of the day). Absent for patterns published by frequency (frequencies.txt).
  Frequency-based trips (frequencies.txt, e.g. TransMiCable) are converted to trips per hour.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import os
import sys
import time
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

FORMAT_VERSION = 1
HOURS = 27
LATE_FROM = 20 * 60      # minutes; same value as ServiceDay.LATE_FROM in the app
DAYS = ("W", "S", "U")
DAY_INDEX = {d: i for i, d in enumerate(DAYS)}
_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- reading

class Feed:
    """A GTFS feed given as a .zip or an unzipped directory."""

    def __init__(self, path: str):
        self.zf = None
        self.members: dict[str, str] = {}
        if os.path.isdir(path):
            for f in os.listdir(path):
                self.members[f] = os.path.join(path, f)
        else:
            self.zf = zipfile.ZipFile(path)
            for info in self.zf.infolist():
                base = os.path.basename(info.filename)
                if base and not info.is_dir():
                    self.members[base] = info.filename

    def has(self, name: str) -> bool:
        return name in self.members

    def open(self, name: str):
        if name not in self.members:
            raise FileNotFoundError(f"{name} not found in the GTFS")
        if self.zf is not None:
            return self.zf.open(self.members[name])
        return open(self.members[name], "rb")

    def table(self, name: str) -> pd.DataFrame:
        with self.open(name) as f:
            return pd.read_csv(f, dtype=str, encoding="utf-8-sig", keep_default_na=False, na_values=[""])


def time_to_sec(s: pd.Series) -> np.ndarray:
    """'HH:MM:SS' (hours may exceed 23) -> float seconds, NaN where missing."""
    p = s.str.strip().str.split(":", expand=True).reindex(columns=range(3))
    h, m, sc = (pd.to_numeric(p[i], errors="coerce") for i in range(3))
    return (h * 3600 + m * 60 + sc).to_numpy(dtype=np.float64)


def read_stop_times(feed: Feed, stop_to_node: dict[str, int]):
    """Stream stop_times.txt -> parallel arrays (trip code, node, stop_sequence, seconds, shape_dist_traveled, stop id code)."""
    trip_map: dict[str, int] = {}
    sid_map: dict[str, int] = {}
    T, N, Q, S, D, I = [], [], [], [], [], []
    total = missing = unknown = 0
    usecols = ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"]
    with feed.open("stop_times.txt") as f0:
        header = pd.read_csv(f0, dtype=str, encoding="utf-8-sig", nrows=0).columns
    has_dist = "shape_dist_traveled" in header
    if has_dist:
        usecols.append("shape_dist_traveled")
    with feed.open("stop_times.txt") as f:
        reader = pd.read_csv(f, dtype=str, encoding="utf-8-sig", usecols=usecols, chunksize=1_000_000,
                             keep_default_na=False, na_values=[""])
        for ch in reader:
            total += len(ch)
            sec = time_to_sec(ch["departure_time"].fillna(ch["arrival_time"]))
            node = ch["stop_id"].map(stop_to_node)
            seq = pd.to_numeric(ch["stop_sequence"], errors="coerce").to_numpy(dtype=np.float64)
            codes, uniq = pd.factorize(ch["trip_id"])
            g = np.fromiter((trip_map.setdefault(u, len(trip_map)) for u in uniq), dtype=np.int64, count=len(uniq))
            tcode = np.where(codes >= 0, g[np.maximum(codes, 0)], -1)
            ok_time = ~np.isnan(sec) & ~np.isnan(seq) & (tcode >= 0)
            ok = ok_time & node.notna().to_numpy()
            missing += int((~ok_time).sum())
            unknown += int((ok_time & ~ok).sum())
            T.append(tcode[ok].astype(np.int32))
            N.append(node.to_numpy()[ok].astype(np.int32))
            Q.append(seq[ok].astype(np.int32))
            S.append(np.rint(sec[ok]).astype(np.int32))
            dist = (pd.to_numeric(ch["shape_dist_traveled"], errors="coerce").to_numpy(dtype=np.float64)
                    if has_dist else np.full(len(ch), np.nan))
            D.append(dist[ok].astype(np.float32))
            scodes, suniq = pd.factorize(ch["stop_id"])
            sg = np.fromiter((sid_map.setdefault(u, len(sid_map)) for u in suniq), dtype=np.int64, count=len(suniq))
            I.append(np.where(scodes >= 0, sg[np.maximum(scodes, 0)], -1)[ok].astype(np.int32))
            log(f"  stop_times: {total:,} rows read")
    if missing or unknown:
        log(f"  WARNING: dropped {missing:,} rows with missing time/sequence and {unknown:,} with unknown stop_id")
    return (np.concatenate(T), np.concatenate(N), np.concatenate(Q), np.concatenate(S), list(trip_map.keys()),
            np.concatenate(D), np.concatenate(I), list(sid_map.keys()))


# --------------------------------------------------------------------------- calendar

def natural_day(d: dt.date) -> str:
    return "S" if d.weekday() == 5 else "U" if d.weekday() == 6 else "W"


def service_days(feed: Feed):
    """service_id -> set of day types it runs on, plus date overrides (holidays) and validity range."""
    svc: dict[str, set] = defaultdict(set)
    starts, ends = [], []
    if feed.has("calendar.txt"):
        cal = feed.table("calendar.txt")
        for _, r in cal.iterrows():
            if any(r[d] == "1" for d in ("monday", "tuesday", "wednesday", "thursday", "friday")):
                svc[r.service_id].add("W")
            if r["saturday"] == "1":
                svc[r.service_id].add("S")
            if r["sunday"] == "1":
                svc[r.service_id].add("U")
            svc[r.service_id]  # make sure the key exists even if it runs on no day
            starts.append(r.start_date)
            ends.append(r.end_date)
    overrides: dict[str, str] = {}
    if feed.has("calendar_dates.txt"):
        cd = feed.table("calendar_dates.txt")
        added = cd[cd.exception_type == "1"]
        # services that exist only through calendar_dates take the day type of the dates they are added on
        for sid, grp in added.groupby("service_id"):
            if sid not in svc or not svc[sid]:
                for ds in grp.date:
                    svc[sid].add(natural_day(dt.datetime.strptime(ds, "%Y%m%d").date()))
        for ds, grp in added.groupby("date"):
            d = dt.datetime.strptime(ds, "%Y%m%d").date()
            days = set().union(*(svc.get(s, set()) for s in grp.service_id))
            if len(days) == 1 and natural_day(d) not in days:
                overrides[d.isoformat()] = next(iter(days))
        starts += list(cd.date)
        ends += list(cd.date)
    valid_from = valid_to = None
    if feed.has("feed_info.txt"):
        fi = feed.table("feed_info.txt")
        if len(fi):
            valid_from = fi.get("feed_start_date", pd.Series([None])).iloc[0]
            valid_to = fi.get("feed_end_date", pd.Series([None])).iloc[0]
            feed_version = fi.get("feed_version", pd.Series([None])).iloc[0]
        else:
            feed_version = None
    else:
        feed_version = None
    valid_from = valid_from or (min(starts) if starts else None)
    valid_to = valid_to or (max(ends) if ends else None)

    def iso(s):
        return dt.datetime.strptime(s, "%Y%m%d").date().isoformat() if isinstance(s, str) and len(s) == 8 else None

    return svc, dict(sorted(overrides.items())), iso(valid_from), iso(valid_to), feed_version


# --------------------------------------------------------------------------- classification

def agency_kind(name: str) -> str:
    n = (name or "").lower()
    if "cable" in n:
        return "cable"
    if "troncal" in n:
        return "trunk"
    if "dual" in n:
        return "dual"
    if "aliment" in n:
        return "feeder"
    if "zonal" in n or "sitp" in n:
        return "zonal"
    return "other"


# --------------------------------------------------------------------------- walking links

def build_walks(lat, lon, kind, radius, zonal_radius, max_links, speed, detour):
    lat0 = math.radians(float(np.mean(lat)))
    x = np.asarray(lon) * 111_320.0 * math.cos(lat0)
    y = np.asarray(lat) * 110_574.0
    cell = max(radius, zonal_radius)
    grid = defaultdict(list)
    for i in range(len(x)):
        grid[(int(x[i] // cell), int(y[i] // cell))].append(i)
    is_z = np.array([k == "zonal" for k in kind])
    near: list[list[tuple[float, int]]] = [[] for _ in range(len(x))]
    for i in range(len(x)):
        cx, cy = int(x[i] // cell), int(y[i] // cell)
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand.extend(grid.get((cx + dx, cy + dy), ()))
        cand = np.array([j for j in cand if j != i], dtype=np.int64)
        if not len(cand):
            continue
        d = np.hypot(x[cand] - x[i], y[cand] - y[i])
        lim = np.where(is_z[cand] & is_z[i], zonal_radius, radius)
        ok = d <= lim
        near[i] = sorted(zip(d[ok].tolist(), cand[ok].tolist()))[:max_links]
    links = {}
    for i, lst in enumerate(near):
        for d, j in lst:
            a, b = (i, j) if i < j else (j, i)
            links[(a, b)] = d
    return [[a, b, max(1, math.ceil(d * detour / speed))] for (a, b), d in sorted(links.items())]


# --------------------------------------------------------------------------- main build

# ---------------------------------------------------------------- shapes

def encode_polyline(lats, lons) -> str:
    """Google encoded polyline, precision 1e-5 degrees (about 1.1 m)."""
    out = []
    pl = pn = 0
    for la, lo in zip(lats, lons):
        a = int(round(la * 1e5)); b = int(round(lo * 1e5))
        for d in (a - pl, b - pn):
            v = ~(d << 1) if d < 0 else (d << 1)
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        pl, pn = a, b
    return "".join(out)


def simplify(x: np.ndarray, y: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on local metres; returns the indices kept (always the first and the last point)."""
    n = len(x)
    if n < 3:
        return np.arange(n)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        dx, dy = x[b] - x[a], y[b] - y[a]
        L = math.hypot(dx, dy)
        px, py = x[a + 1:b] - x[a], y[a + 1:b] - y[a]
        if L < 1e-9:
            d = np.hypot(px, py)
        else:
            d = np.abs(px * dy - py * dx) / L
            # beyond the ends of the chord the distance is to the end point
            t = (px * dx + py * dy) / (L * L)
            d = np.where(t < 0, np.hypot(px, py), np.where(t > 1, np.hypot(px - dx, py - dy), d))
        k = int(np.argmax(d))
        if d[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack.append((a, m)); stack.append((m, b))
    return np.flatnonzero(keep)


def haversine_cum(la: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Metres along a polyline on the sphere (the metric shape_dist_traveled is given in)."""
    R = 6371008.8
    p1, p2 = np.radians(la[:-1]), np.radians(la[1:])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo[1:] - lo[:-1]) / 2) ** 2
    return np.r_[0.0, np.cumsum(2 * R * np.arcsin(np.sqrt(h)))]


def app_cum(la: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Metres along a polyline the way the app measures them (flat earth; see Shapes.kt, kx/ky)."""
    kx = 111320.0 * math.cos(math.radians(la[len(la) // 2]))
    return np.r_[0.0, np.cumsum(np.hypot(np.diff(lo) * kx, np.diff(la) * 110574.0))]


def build_shapes(feed: Feed, trips: pd.DataFrame, tdf: pd.DataFrame, tol: float):
    """Returns (encoded shapes, {pattern: index into them}, {pattern: shape_id}, {shape_id: (distance along the original
    path at each kept point, distance along the simplified path)}). Empty when the feed has no shapes."""
    if not feed.has("shapes.txt") or "shape_id" not in trips.columns:
        log("no shapes.txt in the feed: lines will be drawn between their stops")
        return [], {}, {}, {}
    log("reading shapes.txt")
    sh = feed.table("shapes.txt")
    sh["shape_pt_lat"] = pd.to_numeric(sh.shape_pt_lat, errors="coerce")
    sh["shape_pt_lon"] = pd.to_numeric(sh.shape_pt_lon, errors="coerce")
    sh["shape_pt_sequence"] = pd.to_numeric(sh.shape_pt_sequence, errors="coerce")
    sh = sh.dropna(subset=["shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"])
    # the shape most of a pattern's trips use
    tshape = tdf.trip_id.map(trips.shape_id)
    pat_shape = (pd.DataFrame({"pat": tdf.pat.to_numpy(), "shape": tshape.to_numpy()}).dropna()
                 .groupby("pat").shape.agg(lambda s: s.value_counts().index[0]))
    wanted = set(pat_shape.unique())
    sh = sh[sh.shape_id.isin(wanted)].sort_values(["shape_id", "shape_pt_sequence"], kind="stable")
    encoded: list[str] = []
    index: dict[str, int] = {}
    maps: dict[str, tuple] = {}
    npts = nkept = 0
    for sid, g in sh.groupby("shape_id", sort=False):
        la = g.shape_pt_lat.to_numpy(); lo = g.shape_pt_lon.to_numpy()
        x = (lo - lo[0]) * 111320.0 * math.cos(math.radians(float(la.mean())))
        y = (la - la[0]) * 110574.0
        k = simplify(x, y, tol)
        npts += len(la); nkept += len(k)
        index[sid] = len(encoded)
        encoded.append(encode_polyline(la[k], lo[k]))
        la_r = np.round(la[k] * 1e5) / 1e5; lo_r = np.round(lo[k] * 1e5) / 1e5       # what the app decodes
        maps[sid] = (haversine_cum(la, lo)[k], app_cum(la_r, lo_r), la_r, lo_r)
    log(f"{len(encoded):,} shapes, {npts:,} points -> {nkept:,} after simplifying to {tol:g} m "
        f"({sum(len(e) for e in encoded) / 1e3:.0f} KB of text)")
    ok = {int(p): s for p, s in pat_shape.items() if s in index}
    return encoded, {p: index[s] for p, s in ok.items()}, ok, maps


def platform_labels(stops: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """child stop id -> (parent station id, label): the part of the platform's name after the station's name
    ("Calle 106 B - 2 ó 5" at Calle 106 -> "B - 2 ó 5", "Portal Norte T1" at Portal Norte - Unicervantes -> "T1")."""
    st = stops.set_index("stop_id")
    out = {}
    for sid, par in zip(stops.stop_id, stops.parent_station):
        if not isinstance(par, str) or par not in st.index:
            continue
        base = " ".join(str(st.at[par, "stop_name"]).split()).split(" - ")[0].strip()
        name = " ".join(str(st.at[sid, "stop_name"]).split())
        label = name[len(base):].strip(" -") if base and name.startswith(base) else name
        label = label.rstrip(" .")          # "T4." and "T4" are the same platform to a rider
        if label:
            out[sid] = (par, label)
    return out


def build_arcs_and_platforms(trips, tdf, pat_row, m, idx, dist, sidc, sid_list, cnt, pat_shape_id, shape_maps,
                             stops, rep, rep_ids, stop_to_node, node):
    """Per pattern: {pattern: [arc of the first stop, then the metres to each next stop]} along its simplified path,
    {pattern: {stop index: platform label}} for stations whose platforms differ between lines, and where those platforms
    are: {station id: {platform label: [lat, lon]}}."""
    arc_of: dict[int, list] = {}
    plat_of: dict[int, dict] = {}
    plat_pos: dict[str, dict] = {}
    # ---- arcs from shape_dist_traveled, using only the trips that run on the pattern's own shape
    if pat_shape_id and np.isfinite(dist).any():
        trip_shape = np.full(len(cnt), -1, dtype=np.int64)
        codes, uniq = pd.factorize(tdf.trip_id.map(trips.shape_id))
        trip_shape[tdf.row.to_numpy()] = codes
        code_of = {u: i for i, u in enumerate(uniq)}
        pat_code = np.full(int(tdf.pat.max()) + 1, -2, dtype=np.int64)
        for p, s in pat_shape_id.items():
            pat_code[p] = code_of.get(s, -2)
        row_shape = np.repeat(trip_shape, cnt)[m]
        pr = pat_row[m]
        use = (row_shape == pat_code[pr]) & np.isfinite(dist[m])
        d = pd.DataFrame({"pat": pr[use], "i": idx[m][use], "d": dist[m][use].astype(np.float64)})
        med = d.groupby(["pat", "i"], sort=True).d.median().reset_index()
        for p, g in med.groupby("pat", sort=False):
            p = int(p)
            if p not in pat_shape_id or pat_shape_id[p] not in shape_maps:
                continue
            g = g.sort_values("i")
            if g.i.to_numpy().tolist() != list(range(len(g))):
                continue
            orig, simp = shape_maps[pat_shape_id[p]][:2]
            a = np.maximum.accumulate(np.interp(g.d.to_numpy(), orig, simp))
            r = np.rint(a).astype(np.int64)
            arc_of[p] = [int(r[0])] + np.diff(r).astype(int).tolist()
        log(f"{len(arc_of):,} patterns with stop positions from shape_dist_traveled")
    # ---- platforms
    labels = platform_labels(stops)
    if labels and sid_list:
        sid_arr = np.array(sid_list, dtype=object)
        is_child = np.array([s in labels for s in sid_list], dtype=bool)
        mm = m & is_child[np.maximum(sidc, 0)] & (sidc >= 0)
        if mm.any():
            pl = pd.DataFrame({"pat": pat_row[mm], "i": idx[mm], "sid": sidc[mm]})
            cntp = pl.groupby(["pat", "i", "sid"], sort=False).size().reset_index(name="n")
            best = cntp.sort_values("n", ascending=False).drop_duplicates(["pat", "i"])
            per_parent: dict[str, set] = defaultdict(set)
            for sid in best.sid.unique():
                par, lab = labels[sid_arr[int(sid)]]
                per_parent[par].add(lab)
            for pat_, i_, sid_ in zip(best.pat, best.i, best.sid):
                par, lab = labels[sid_arr[int(sid_)]]
                if len(per_parent[par]) >= 2:        # a station with a single platform needs no label
                    plat_of.setdefault(int(pat_), {})[str(int(i_))] = lab
            where = {s: (la, lo) for s, la, lo in zip(stops.stop_id, stops.stop_lat, stops.stop_lon)}
            # two stop ids may be one platform to a rider: the one most lines use says where it is
            for sid in best.sid.value_counts().index:
                par, lab = labels[sid_arr[int(sid)]]
                la, lo = where[sid_arr[int(sid)]]
                if len(per_parent[par]) >= 2 and np.isfinite(la) and np.isfinite(lo):
                    plat_pos.setdefault(par, {}).setdefault(lab, [round(float(la), 5), round(float(lo), 5)])
            plat_pos = {par: dict(sorted(v.items())) for par, v in plat_pos.items()}
        log(f"{len(plat_of):,} patterns with platform labels ({sum(len(v) for v in plat_of.values()):,} stops)")
    return arc_of, plat_of, plat_pos


def build(feed: Feed, args) -> dict:
    # ---- stops -> station nodes (platforms merged into parent stations)
    log("reading stops/routes/trips")
    stops = feed.table("stops.txt")
    for c in ("parent_station", "location_type", "stop_code"):
        if c not in stops:
            stops[c] = np.nan
    stops["stop_lat"] = pd.to_numeric(stops.stop_lat, errors="coerce")
    stops["stop_lon"] = pd.to_numeric(stops.stop_lon, errors="coerce")
    by_id = stops.set_index("stop_id")
    rep: dict[str, str] = {}
    for sid, par in zip(stops.stop_id, stops.parent_station):
        rep[sid] = par if isinstance(par, str) and par in by_id.index else sid
    alt_ids: dict[str, list] = defaultdict(list)
    for sid, r_ in rep.items():
        if sid != r_:
            alt_ids[r_].append(sid)
    rep_ids = sorted(set(rep.values()))
    rep_index = {r: i for i, r in enumerate(rep_ids)}
    stop_to_node = {sid: rep_index[r] for sid, r in rep.items()}
    parents = {p for p in stops.parent_station.dropna()} | set(stops.stop_id[stops.location_type == "1"])

    routes = feed.table("routes.txt").set_index("route_id")
    agency = feed.table("agency.txt")
    agency_name = dict(zip(agency.agency_id, agency.agency_name)) if "agency_id" in agency else {}
    default_agency = agency.agency_name.iloc[0] if len(agency) else ""
    route_kind = {}
    for rid, r in routes.iterrows():
        aid = r.get("agency_id")
        route_kind[rid] = agency_kind(agency_name.get(aid, default_agency) if isinstance(aid, str) else default_agency)

    trips = feed.table("trips.txt").set_index("trip_id")
    svc_days, overrides, valid_from, valid_to, feed_version = service_days(feed)

    # ---- stop_times
    log("streaming stop_times.txt")
    trip, node, seq, sec, trip_ids, dist, sidc, sid_list = read_stop_times(feed, stop_to_node)
    order = np.lexsort((seq, trip))
    trip, node, seq, sec, dist, sidc = trip[order], node[order], seq[order], sec[order], dist[order], sidc[order]
    del order, seq
    # drop consecutive repeats of the same station (e.g. two platforms of one station)
    dup = np.zeros(len(trip), dtype=bool)
    dup[1:] = (trip[1:] == trip[:-1]) & (node[1:] == node[:-1])
    trip, node, sec, dist, sidc = trip[~dup], node[~dup], sec[~dup], dist[~dup], sidc[~dup]
    start = np.flatnonzero(np.r_[True, trip[1:] != trip[:-1]])
    cnt = np.diff(np.r_[start, len(trip)])
    keep_trip = cnt >= 2
    row_keep = np.repeat(keep_trip, cnt)
    trip, node, sec, dist, sidc = trip[row_keep], node[row_keep], sec[row_keep], dist[row_keep], sidc[row_keep]
    start = np.flatnonzero(np.r_[True, trip[1:] != trip[:-1]])
    cnt = np.diff(np.r_[start, len(trip)])
    log(f"{len(start):,} trips, {len(trip):,} stop visits")

    idx = np.arange(len(trip)) - np.repeat(start, cnt)
    first_sec = sec[start]
    off = np.maximum(sec - np.repeat(first_sec, cnt), 0)
    dur = sec[start + cnt - 1] - first_sec

    # trip signature = hash of its station sequence (vectorised polynomial hash, 64-bit)
    with np.errstate(over="ignore"):
        pw = np.r_[np.uint64(1), np.cumprod(np.full(int(cnt.max()), 1_000_003, dtype=np.uint64))[:-1]]
        h = (node.astype(np.uint64) + np.uint64(1)) * pw[idx]
        trip_hash = np.add.reduceat(h, start)

    tdf = pd.DataFrame({"code": trip[start], "n": cnt, "hash": trip_hash, "first": first_sec, "dur": dur})
    tdf["trip_id"] = np.array(trip_ids, dtype=object)[tdf.code.to_numpy()]
    tdf["route_id"] = tdf.trip_id.map(trips.route_id)
    tdf["service_id"] = tdf.trip_id.map(trips.service_id)
    valid = tdf.route_id.notna() & tdf.service_id.notna()
    if (~valid).any():
        log(f"  WARNING: {int((~valid).sum()):,} trips have no row in trips.txt and are ignored")
    tdf["row"] = np.arange(len(tdf))          # position in start/cnt
    tdf = tdf[valid].copy()
    tdf["pat"] = tdf.groupby(["route_id", "hash", "n"], sort=False).ngroup()
    npat = int(tdf.pat.max()) + 1
    log(f"{npat:,} distinct route patterns")

    # ---- road paths (shapes.txt) and where each pattern's stops lie on them (shape_dist_traveled)
    shapes, shape_of, pat_shape_id, shape_maps = build_shapes(feed, trips, tdf, args.shape_tolerance)

    # ---- typical offsets per pattern (median over its trips)
    pat_of_trip = np.full(len(start), -1, dtype=np.int64)
    pat_of_trip[tdf.row.to_numpy()] = tdf.pat.to_numpy()
    pat_row = np.repeat(pat_of_trip, cnt)
    m = pat_row >= 0
    rows = pd.DataFrame({"pat": pat_row[m].astype(np.int32), "i": idx[m].astype(np.int32), "off": off[m]})
    med = rows.groupby(["pat", "i"], sort=True).off.median().reset_index()
    # stop positions along the path: median shape_dist_traveled of the trips that use the pattern's own shape
    arc_of, plat_of, plat_pos = build_arcs_and_platforms(
        trips, tdf, pat_row, m, idx, dist, sidc, sid_list, cnt, pat_shape_id, shape_maps, stops, rep, rep_ids, stop_to_node, node)
    del rows, pat_row
    mp = med.pat.to_numpy()
    mb = np.flatnonzero(np.r_[True, mp[1:] != mp[:-1], True]) if len(mp) else np.array([0])
    med_by_pat = {int(mp[mb[k]]): med.off.to_numpy()[mb[k]:mb[k + 1]] for k in range(len(mb) - 1)}
    rep_trip = tdf.drop_duplicates("pat").set_index("pat")

    # ---- hourly service profile per pattern x day type
    sd = pd.DataFrame([(s, DAY_INDEX[d]) for s, ds in svc_days.items() for d in ds], columns=["service_id", "day"])
    freq = feed.table("frequencies.txt") if feed.has("frequencies.txt") else None
    freq_trips = set(freq.trip_id) if freq is not None else set()
    tdf["hour"] = np.minimum(tdf["first"] // 3600, HOURS - 1).astype(int)
    pmed = tdf.groupby("pat").dur.median()
    exp = tdf[~tdf.trip_id.isin(freq_trips)].merge(sd, on="service_id")
    g = exp.groupby(["pat", "day", "hour"]).agg(n=("dur", "size"), md=("dur", "median")).reset_index()
    N = np.zeros((npat, 3, HOURS))
    F = np.ones((npat, 3, HOURS))
    base = pmed.reindex(g.pat).to_numpy()
    # an hour with a single trip counts too (it used to be 1.0): the last bus of the night is often alone in its hour and much
    # quicker than the typical trip, so it was announced up to an hour later than it passes
    fac = np.where((base > 0) & (g.n.to_numpy() >= 1), g.md.to_numpy() / np.where(base > 0, base, 1), 1.0)
    N[g.pat.to_numpy(), g.day.to_numpy(), g.hour.to_numpy()] = g.n.to_numpy()
    F[g.pat.to_numpy(), g.day.to_numpy(), g.hour.to_numpy()] = np.clip(fac, 0.4, 2.5)
    # exact departures: the first of the day and every late one (rounded down: better early at the stop than late)
    by_freq = set(tdf.pat[tdf.trip_id.isin(freq_trips)])
    deps: dict[tuple, list] = {}
    for (p, d), first in exp.groupby(["pat", "day"])["first"]:
        if p in by_freq:
            continue
        mins = np.sort((first.to_numpy() // 60).astype(np.int64))
        late = mins[mins >= LATE_FROM]
        full = [int(mins[0])] + (late if len(late) else mins[-1:]).tolist()
        deps[(int(p), int(d))] = [full[0]] + np.diff(full).astype(int).tolist()
    log(f"{sum(len(v) for v in deps.values()):,} exact departures (first and late) for {len(deps):,} pattern-days")
    if freq is not None and len(freq):
        info = tdf.set_index("trip_id")
        added = 0
        for _, r in freq.iterrows():
            if r.trip_id not in info.index:
                continue
            a, b, hw = time_to_sec(pd.Series([r.start_time]))[0], time_to_sec(pd.Series([r.end_time]))[0], float(r.headway_secs)
            if not hw > 0 or np.isnan(a) or np.isnan(b):
                continue
            p = int(info.at[r.trip_id, "pat"])
            for d in svc_days.get(info.at[r.trip_id, "service_id"], ()):
                for hh in range(HOURS):
                    ov = max(0.0, min(b, (hh + 1) * 3600) - max(a, hh * 3600))
                    if ov > 0:
                        N[p, DAY_INDEX[d], hh] += ov / hw
                        added += 1
        log(f"  converted {len(freq)} frequencies.txt rows ({added} pattern-day-hour cells)")

    # ---- stations actually used
    used = np.unique(node)
    remap = {int(u): k for k, u in enumerate(used)}
    pattern_nodes = {}
    for p, r in rep_trip.iterrows():
        s0, c0 = start[int(r.row)], cnt[int(r.row)]
        pattern_nodes[int(p)] = [remap[int(v)] for v in node[s0:s0 + c0]]

    kinds_at: dict[int, set] = defaultdict(set)
    pat_kind = {int(p): route_kind.get(r.route_id, "other") for p, r in rep_trip.iterrows()}
    for p, ns in pattern_nodes.items():
        for v in ns:
            kinds_at[v].add(pat_kind[p])
    st_rows = []
    for u in used:
        rid = rep_ids[int(u)]
        r = by_id.loc[rid]
        k = len(st_rows)
        ks = kinds_at[k]
        kind = ("cable" if "cable" in ks else "trunk" if rid in parents else "zonal" if "zonal" in ks
                else "feeder" if ("feeder" in ks or "dual" in ks) else "trunk" if "trunk" in ks else "other")
        row = {"id": rid, "name": " ".join(str(r.stop_name).split()), "kind": kind, "lat": round(float(r.stop_lat), 5),
               "lon": round(float(r.stop_lon), 5)}
        if isinstance(r.stop_code, str) and r.stop_code:
            row["code"] = r.stop_code
        if rid in alt_ids:
            row["alt"] = alt_ids[rid]      # platform stop ids merged into this station (live feeds use them)
        if rid in plat_pos:
            row["plats"] = plat_pos[rid]
        st_rows.append(row)
    log(f"{len(st_rows):,} stations/stops used ({sum(1 for s in st_rows if s['kind']=='trunk')} trunk)")

    walks = build_walks([s["lat"] for s in st_rows], [s["lon"] for s in st_rows], [s["kind"] for s in st_rows],
                        args.walk_radius, args.zonal_radius, args.max_links, args.walk_speed, args.detour)
    log(f"{len(walks):,} walking links")

    # ---- patterns
    def num(v):
        v = round(float(v), 1)
        return int(v) if v == int(v) else v

    def arc_fits(p: int) -> bool:
        """shape_dist_traveled is only trusted where each stop lies near the path at the distance it states (in this feed
        many SITP stops share one distance); otherwise the app places the stops on the path itself."""
        arcs = arc_of.get(p)
        if arcs is None or len(arcs) != len(pattern_nodes[p]) or p not in pat_shape_id:
            return False
        _, simc, la, lo = shape_maps[pat_shape_id[p]]
        kx = 111320.0 * math.cos(math.radians(la[len(la) // 2]))
        cum = np.cumsum(arcs).astype(np.float64)
        if np.any(np.diff(cum) < 0):
            return False
        a = np.clip(cum, 0, simc[-1])
        i = np.clip(np.searchsorted(simc, a, side="right") - 1, 0, len(simc) - 2)
        t = (a - simc[i]) / np.maximum(simc[i + 1] - simc[i], 1e-9)
        pla = la[i] + (la[i + 1] - la[i]) * t
        plo = lo[i] + (lo[i + 1] - lo[i]) * t
        sla = np.array([st_rows[v]["lat"] for v in pattern_nodes[p]]); slo = np.array([st_rows[v]["lon"] for v in pattern_nodes[p]])
        off = np.hypot((plo - slo) * kx, (pla - sla) * 110574.0)
        return bool(off.max() <= 120.0)

    good_arc = {p for p in arc_of if arc_fits(p)}
    log(f"{len(good_arc):,} of {len(arc_of):,} patterns have shape_dist_traveled values that match their stops")
    patterns = []
    for p in range(npat):
        r = rep_trip.loc[p]
        o = np.maximum.accumulate(np.rint(med_by_pat[p]).astype(np.int64))
        route = routes.loc[r.route_id]
        short = route.get("route_short_name")
        longn = route.get("route_long_name")
        svc = {}
        for d in DAYS:
            nn = N[p, DAY_INDEX[d]]
            if nn.sum() > 0:
                ent = {"n": [num(v) for v in nn]}
                ff = F[p, DAY_INDEX[d]]
                if np.any(np.abs(ff - 1.0) > 1e-9):
                    ent["f"] = [round(float(v), 2) for v in ff]
                if (p, DAY_INDEX[d]) in deps:
                    ent["d"] = deps[(p, DAY_INDEX[d])]
                svc[d] = ent
        patterns.append({
            "route": short if isinstance(short, str) and short else r.route_id,
            "name": longn if isinstance(longn, str) else "",
            "kind": pat_kind[p],
            "route_id": r.route_id,
            "stops": pattern_nodes[p],
            "off": o.tolist(),
            **({"shape": shape_of[p]} if p in shape_of else {}),
            **({"arc": arc_of[p]} if p in good_arc else {}),
            **({"plat": plat_of[p]} if p in plat_of else {}),
            "svc": svc,
        })

    fare = None
    if feed.has("fare_attributes.txt"):
        fa = feed.table("fare_attributes.txt")
        if len(fa):
            f0 = fa.iloc[0]
            price = pd.to_numeric(f0.get("price"), errors="coerce")
            dur = pd.to_numeric(f0.get("transfer_duration"), errors="coerce")
            if not np.isnan(price):
                fare = {"price": int(round(float(price))), "currency": str(f0.get("currency_type") or "COP")}
                if not np.isnan(dur):
                    fare["transfer_min"] = int(round(float(dur) / 60))
    meta = {
        **({"fare": fare} if fare else {}),
        "feed_version": feed_version, "valid_from": valid_from, "valid_to": valid_to,
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "source": os.path.basename(args.gtfs),
        "counts": {"stations": len(st_rows), "patterns": len(patterns), "walks": len(walks),
                   "trips": int(len(tdf))},
        "day_types": {"W": "weekday", "S": "saturday", "U": "sunday/holiday"},
        "hours": HOURS,
    }
    out = {"format": FORMAT_VERSION, "meta": meta, "overrides": overrides,
           "stations": st_rows, "walks": walks, "patterns": patterns}
    if shapes:
        out["shapes"] = shapes
    return out


def validate(out: dict) -> None:
    ns = len(out["stations"])
    for i, p in enumerate(out["patterns"]):
        assert len(p["stops"]) == len(p["off"]) >= 2, f"pattern {i}: stops/off mismatch"
        assert all(0 <= s < ns for s in p["stops"]), f"pattern {i}: bad station index"
        assert all(b >= a for a, b in zip(p["off"], p["off"][1:])), f"pattern {i}: offsets decrease"
        for d, e in p["svc"].items():
            assert d in DAYS and len(e["n"]) == HOURS and len(e.get("f", e["n"])) == HOURS
            assert "d" not in e or (len(e["d"]) >= 2 and all(v >= 0 for v in e["d"])), f"pattern {i}: bad departures"
    nsh = len(out.get("shapes", []))
    for i, p in enumerate(out["patterns"]):
        assert "arc" not in p or len(p["arc"]) == len(p["stops"]), f"pattern {i}: arc/stops mismatch"
        assert all(0 <= int(k) < len(p["stops"]) for k in p.get("plat", {})), f"pattern {i}: bad platform index"
    for i, p in enumerate(out["patterns"]):
        assert "shape" not in p or 0 <= p["shape"] < nsh, f"pattern {i}: bad shape index"
    for a, b, m in out["walks"]:
        assert 0 <= a < b < ns and m >= 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert a GTFS feed (zip or folder) to the TM Commute network.json")
    ap.add_argument("gtfs", help="GTFS .zip file or unzipped folder")
    ap.add_argument("-o", "--out", default="network.json")
    ap.add_argument("--gzip", action="store_true", help="also write <out>.gz")
    ap.add_argument("--walk-radius", type=float, default=250, help="max walking-link distance in metres (default 250)")
    ap.add_argument("--zonal-radius", type=float, default=100,
                    help="max distance between two SITP stops to link them (default 100)")
    ap.add_argument("--max-links", type=int, default=6, help="max nearest links kept per stop (default 6)")
    ap.add_argument("--walk-speed", type=float, default=75, help="walking speed in m/min (default 75 = 4.5 km/h)")
    ap.add_argument("--detour", type=float, default=1.3, help="street detour factor over straight line (default 1.3)")
    ap.add_argument("--shape-tolerance", type=float, default=4.0,
                    help="metres a simplified line shape may differ from shapes.txt (default 4)")
    args = ap.parse_args()

    out = build(Feed(args.gtfs), args)
    validate(out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    size = os.path.getsize(args.out)
    msg = f"wrote {args.out} ({size / 1e6:.1f} MB)"
    if args.gzip:
        with gzip.open(args.out + ".gz", "wb", compresslevel=9) as g, open(args.out, "rb") as f:
            g.write(f.read())
        msg += f" and {args.out}.gz ({os.path.getsize(args.out + '.gz') / 1e6:.1f} MB)"
    log(msg)

    m = out["meta"]
    print(f"\nFeed version {m['feed_version']}, valid {m['valid_from']} -> {m['valid_to']}")
    print(f"{m['counts']['stations']:,} stations/stops, {m['counts']['patterns']:,} patterns, "
          f"{m['counts']['walks']:,} walking links, {len(out['overrides'])} holiday overrides")
    if m["valid_to"]:
        left = (dt.date.fromisoformat(m["valid_to"]) - dt.date.today()).days
        if left < 0:
            print(f"WARNING: this feed EXPIRED {-left} days ago.")
        elif left < 60:
            print(f"WARNING: this feed expires in {left} days ({m['valid_to']}). Look for a newer one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
