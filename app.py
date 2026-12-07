import heapq
import os
import re
from bs4 import BeautifulSoup
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

st.set_page_config(
    page_title="Bangkok A-to-B Traffic & ML ETA",
    page_icon="🚦",
    layout="wide",
)

# -------------------------------------------------------------------
# 1. NETWORK GRAPH & COORDINATES (SYNCED WITH SECTION 4)
# -------------------------------------------------------------------
PLACE_COORDS = {
    "Chatuchak": {"lat": 13.8025, "lon": 100.5538},
    "Vibhavadi": {"lat": 13.8160, "lon": 100.5612},
    "Lat Phrao": {"lat": 13.8065, "lon": 100.5736},
    "Mahadthai": {"lat": 13.7772, "lon": 100.6235},
    "Ramkhamhaeng": {"lat": 13.7589, "lon": 100.6190},
    "Ratchada": {"lat": 13.7765, "lon": 100.5738},
    "Rama 9": {"lat": 13.7568, "lon": 100.5745},
    "Victory Monument": {"lat": 13.7649, "lon": 100.5383},
    "Phaya Thai": {"lat": 13.7567, "lon": 100.5336},
    "Phetchaburi": {"lat": 13.7485, "lon": 100.5635},
    "Asok-Din Daeng": {"lat": 13.7488, "lon": 100.5630},
    "Sukhumvit Soi 21": {"lat": 13.7378, "lon": 100.5604},
    "Phrom Phong": {"lat": 13.7305, "lon": 100.5698},
    "Silom": {"lat": 13.7292, "lon": 100.5364},
    "Sathorn": {"lat": 13.7225, "lon": 100.5315},
}

BASE_EDGES = [
    {"from": "Chatuchak", "to": "Vibhavadi", "road_keyword": "วิภาวดี", "road_en": "Vibhavadi Rangsit Rd", "distance_km": 2.3, "baseline_min": 6.5},
    {"from": "Vibhavadi", "to": "Lat Phrao", "road_keyword": "ลาดพร้าว", "road_en": "Lat Phrao Rd", "distance_km": 2.2, "baseline_min": 6.5},
    {"from": "Chatuchak", "to": "Victory Monument", "road_keyword": "พญาไท", "road_en": "Phahonyothin Rd", "distance_km": 4.5, "baseline_min": 12.0},
    {"from": "Lat Phrao", "to": "Ratchada", "road_keyword": "ลาดพร้าว", "road_en": "Lat Phrao Rd", "distance_km": 3.0, "baseline_min": 8.5},
    {"from": "Lat Phrao", "to": "Mahadthai", "road_keyword": "ลาดพร้าว", "road_en": "Lat Phrao / Mahadthai", "distance_km": 5.4, "baseline_min": 14.0},
    {"from": "Mahadthai", "to": "Ramkhamhaeng", "road_keyword": "มหาดไทย", "road_en": "Soi Mahadthai", "distance_km": 2.5, "baseline_min": 7.5},
    {"from": "Ramkhamhaeng", "to": "Rama 9", "road_keyword": "รามคำแหง", "road_en": "Ramkhamhaeng / Rama IX", "distance_km": 4.8, "baseline_min": 12.5},
    {"from": "Ratchada", "to": "Rama 9", "road_keyword": "รัชดาภิเษก", "road_en": "Ratchadaphisek Rd", "distance_km": 2.4, "baseline_min": 7.0},
    {"from": "Rama 9", "to": "Asok-Din Daeng", "road_keyword": "พระราม 9", "road_en": "Rama IX Rd", "distance_km": 2.4, "baseline_min": 7.0},
    {"from": "Rama 9", "to": "Phetchaburi", "road_keyword": "เพชรบุรี", "road_en": "New Phetchaburi Rd", "distance_km": 2.6, "baseline_min": 7.5},
    {"from": "Victory Monument", "to": "Asok-Din Daeng", "road_keyword": "ดินแดง", "road_en": "Din Daeng Rd", "distance_km": 3.4, "baseline_min": 9.5},
    {"from": "Victory Monument", "to": "Phaya Thai", "road_keyword": "พญาไท", "road_en": "Phaya Thai Rd", "distance_km": 1.3, "baseline_min": 4.5},
    {"from": "Phaya Thai", "to": "Phetchaburi", "road_keyword": "เพชรบุรี", "road_en": "Phetchaburi Rd", "distance_km": 3.3, "baseline_min": 9.5},
    {"from": "Phetchaburi", "to": "Asok-Din Daeng", "road_keyword": "เพชรบุรี", "road_en": "Asok-Phetchaburi", "distance_km": 0.9, "baseline_min": 3.5},
    {"from": "Phetchaburi", "to": "Phrom Phong", "road_keyword": "เพชรบุรี", "road_en": "Phetchaburi / Soi 39", "distance_km": 2.7, "baseline_min": 8.0},
    {"from": "Asok-Din Daeng", "to": "Sukhumvit Soi 21", "road_keyword": "สุขุมวิท", "road_en": "Asok Montri Rd", "distance_km": 2.8, "baseline_min": 9.0},
    {"from": "Sukhumvit Soi 21", "to": "Phrom Phong", "road_keyword": "สุขุมวิท", "road_en": "Sukhumvit Rd", "distance_km": 2.1, "baseline_min": 6.5},
    {"from": "Phaya Thai", "to": "Silom", "road_keyword": "สีลม", "road_en": "Phaya Thai / Rama IV", "distance_km": 3.8, "baseline_min": 11.0},
    {"from": "Sukhumvit Soi 21", "to": "Silom", "road_keyword": "สีลม", "road_en": "Rama IV / Silom", "distance_km": 3.6, "baseline_min": 10.5},
    {"from": "Silom", "to": "Sathorn", "road_keyword": "สาทร", "road_en": "Silom / Sathon", "distance_km": 1.2, "baseline_min": 4.5},
]

for e in BASE_EDGES:
    p1, p2 = PLACE_COORDS[e["from"]], PLACE_COORDS[e["to"]]
    e["lat"] = round((p1["lat"] + p2["lat"]) / 2, 5)
    e["lon"] = round((p1["lon"] + p2["lon"]) / 2, 5)

ROUTE_GRAPH = []
for e in BASE_EDGES:
    ROUTE_GRAPH.append({**e, "section": f"{e['from']} -> {e['to']}"})
    ROUTE_GRAPH.append({**e, "from": e["to"], "to": e["from"], "section": f"{e['to']} -> {e['from']}"})

PLACES = sorted({p for e in ROUTE_GRAPH for p in (e["from"], e["to"])})
CORRIDOR_OPTIONS = ["All corridors (network-wide)"] + sorted(
    {f"{e['road_keyword']} ({e['road_en']})" for e in BASE_EDGES}
)

FALLBACK_HOLIDAYS_2026 = {
    "2026-01-01", "2026-01-02", "2026-03-03", "2026-04-06",
    "2026-04-13", "2026-04-14", "2026-04-15", "2026-05-01",
    "2026-05-04", "2026-06-01", "2026-06-03", "2026-07-28",
    "2026-07-29", "2026-08-12", "2026-10-13", "2026-10-23",
    "2026-12-05", "2026-12-07", "2026-12-10", "2026-12-31",
}

RAIN_LEVEL_TO_MM = {
    "No rain": 0.0,
    "Little rain": 2.0,
    "Heavy rain": 15.0,
}

# -------------------------------------------------------------------
# 2. CACHED DATA LOADERS & LIVE FEEDS (WITH ACTIVE-WINDOW FILTERING)
# -------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    if os.path.exists("traffic_models.joblib"):
        return joblib.load("traffic_models.joblib")
    return None


@st.cache_data(ttl=86400)
def get_thai_holidays_for_year(year: int) -> set:
    holidays = set(FALLBACK_HOLIDAYS_2026) if year == 2026 else set()
    try:
        resp = requests.get(
            f"https://www.timeanddate.com/holidays/thailand/{year}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
        )
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            for row in soup.select("table#holidays-table tbody tr"):
                row_cls = " ".join(row.get("class", [])).lower()
                if "holiday" not in row_cls and "national" not in row_cls:
                    continue
                th = row.find("th")
                if not th:
                    continue
                dt = pd.to_datetime(f"{th.get_text(strip=True)} {year}", errors="coerce")
                if pd.notna(dt):
                    holidays.add(dt.strftime("%Y-%m-%d"))
    except Exception:
        pass
    return holidays


def _parse_bkk_ts(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return pd.NaT
    ts = pd.to_datetime(val, errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    if ts.tzinfo is None:
        return ts.tz_localize("Asia/Bangkok")
    return ts.tz_convert("Asia/Bangkok")


@st.cache_data(ttl=120)
def fetch_live_context():
    rain_mm = 0.0
    live_events = []
    now_bkk = pd.Timestamp.now(tz="Asia/Bangkok")

    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": 13.7563,
                "longitude": 100.5018,
                "current": "rain",
                "timezone": "Asia/Bangkok",
            },
            timeout=6,
        )
        if r.status_code == 200:
            rain_mm = float(r.json().get("current", {}).get("rain", 0.0) or 0.0)
    except Exception:
        pass

    try:
        r2 = requests.get("https://event.longdo.com/feed/json", timeout=6)
        if r2.status_code == 200:
            payload = r2.json()
            raw_events = payload if isinstance(payload, list) else payload.get("events", payload.get("data", []))
            seen = set()
            for ev in raw_events:
                try:
                    lat = float(ev.get("latitude", ev.get("lat")))
                    lon = float(ev.get("longitude", ev.get("lon")))
                except (TypeError, ValueError):
                    continue
                if not (13.4 <= lat <= 14.2 and 100.2 <= lon <= 101.0):
                    continue

                # Filter to currently active events (exclude future scheduled or expired items)
                start_ts = _parse_bkk_ts(ev.get("start"))
                stop_ts = _parse_bkk_ts(ev.get("stop"))
                if pd.notna(start_ts) and start_ts > now_bkk + pd.Timedelta(minutes=15):
                    continue
                if pd.notna(stop_ts) and stop_ts < now_bkk:
                    continue
                if pd.isna(stop_ts) and pd.notna(start_ts) and (now_bkk - start_ts) > pd.Timedelta(hours=24):
                    continue

                key = (ev.get("start"), round(lat, 3), round(lon, 3), ev.get("title"))
                if key not in seen:
                    seen.add(key)
                    live_events.append(ev)
    except Exception:
        pass

    return rain_mm, live_events


@st.cache_data(ttl=86400)
def get_road_polyline(start_lat: float, start_lon: float, end_lat: float, end_lon: float) -> list:
    url = (
        f"https://router.project-osrm.org/route/v1/driving/"
        f"{start_lon},{start_lat};{end_lon},{end_lat}"
        f"?overview=full&geometries=geojson"
    )
    try:
        resp = requests.get(url, timeout=4)
        if resp.status_code == 200:
            routes = resp.json().get("routes", [])
            if routes:
                return routes[0]["geometry"]["coordinates"]
    except Exception:
        pass
    return [[start_lon, start_lat], [end_lon, end_lat]]


def get_traffic_color(delay_min: float) -> list:
    if delay_min > 2.5:
        return [239, 68, 68, 245]
    if delay_min > 0.5:
        return [245, 158, 11, 245]
    return [34, 197, 94, 245]


# -------------------------------------------------------------------
# 3. SEGMENT PREDICTION & DIJKSTRA CONGESTION REROUTING
# -------------------------------------------------------------------
def get_rain_multiplier(rain_mm: float) -> float:
    if rain_mm > 10.0:
        return 1.35
    if rain_mm > 2.5:
        return 1.20
    if rain_mm > 0.0:
        return 1.10
    return 1.00


def evaluate_edge(
    edge: dict,
    artifacts,
    mode: str,
    dep_hour: int,
    day_of_week: int,
    is_weekend: bool,
    is_holiday: bool,
    rain_mm: float,
    live_events: list,
    manual_inc: int,
    manual_mob: int,
    manual_flood: int,
    target_road_kw: str | None,
) -> dict:
    road_kw = edge["road_keyword"]
    if mode == "Live Bangkok Feeds":
        matched = [
            ev for ev in live_events
            if road_kw in str(ev.get("title", "")) or road_kw in str(ev.get("description", ""))
        ]
        flood_cnt = sum(
            1 for ev in matched
            if any(k in (str(ev.get("title", "")) + " " + str(ev.get("description", ""))).lower()
                   for k in ["น้ำท่วม", "ท่วม", "flood"])
        )
        mob_cnt = sum(
            1 for ev in matched
            if any(k in (str(ev.get("title", "")) + " " + str(ev.get("description", ""))).lower()
                   for k in ["ชุมนุม", "ม็อบ", "ปิดถนน", "เบี่ยงจราจร", "protest", "rally"])
        )
        inc_cnt = max(0, len(matched) - flood_cnt - mob_cnt)
    else:
        applies = (target_road_kw is None) or (road_kw == target_road_kw)
        inc_cnt = manual_inc if applies else 0
        mob_cnt = manual_mob if applies else 0
        flood_cnt = manual_flood if applies else 0

    if artifacts is not None:
        r_id = artifacts["road_to_id"].get(road_kw, -1)
        X_row = pd.DataFrame([{
            "hour": dep_hour,
            "day_of_week": day_of_week,
            "rain_mm": rain_mm,
            "is_raining_num": int(rain_mm > 0),
            "is_holiday_num": int(is_holiday),
            "is_weekend_num": int(is_weekend),
            "incident_count_1h": inc_cnt + flood_cnt,
            "mob_event_count_1h": mob_cnt,
            "road_id": r_id,
        }])[artifacts["feature_cols"]]
        pred_pcu = float(artifacts["reg_model"].predict(X_row)[0])
        pcu_scale = max(float(artifacts.get("pcu_p95", 20.0)), 1.0)
        ml_mult = float(np.clip(0.95 + (pred_pcu / pcu_scale) * 0.50, 0.95, 1.45))
    else:
        pred_pcu = None
        is_rush = (7 <= dep_hour <= 9) or (16 <= dep_hour <= 19)
        ml_mult = 1.25 if (is_rush and not is_weekend and not is_holiday) else 1.05

    rain_mult = get_rain_multiplier(rain_mm)
    hol_mult = 0.90 if (is_holiday or is_weekend) else 1.00
    event_mult = 1.0 + 0.25 * inc_cnt + 0.35 * mob_cnt + 0.40 * flood_cnt
    est_min = round(float(edge["baseline_min"]) * ml_mult * rain_mult * hol_mult * event_mult, 1)

    drivers = []
    if flood_cnt > 0:
        drivers.append("Flood")
    if mob_cnt > 0:
        drivers.append("Mob/Event")
    if inc_cnt > 0:
        drivers.append("Incident")
    if rain_mm > 10.0:
        drivers.append("Heavy rain")
    elif rain_mm > 2.5:
        drivers.append("Moderate rain")
    elif rain_mm > 0.0:
        drivers.append("Little rain")
    if not drivers:
        drivers.append("Normal")

    return {
        **edge,
        "est_min": est_min,
        "delay_min": round(est_min - float(edge["baseline_min"]), 1),
        "pred_pcu": round(pred_pcu, 1) if pred_pcu is not None else None,
        "active_factors": ", ".join(drivers),
    }


def find_fastest_path(origin: str, destination: str, edge_cost_fn=None) -> list:
    if origin == destination:
        return []
    cost_fn = edge_cost_fn or (lambda edge: float(edge["baseline_min"]))
    pq = [(0.0, 0, origin, [])]
    best_cost = {origin: 0.0}
    tie = 0
    while pq:
        curr_cost, _, curr_node, path = heapq.heappop(pq)
        if curr_node == destination:
            return path
        if curr_cost > best_cost.get(curr_node, float("inf")):
            continue
        for edge in ROUTE_GRAPH:
            if edge["from"] == curr_node:
                nxt = edge["to"]
                new_cost = curr_cost + cost_fn(edge)
                if new_cost < best_cost.get(nxt, float("inf")):
                    best_cost[nxt] = new_cost
                    tie += 1
                    heapq.heappush(pq, (new_cost, tie, nxt, path + [edge]))
    return []


# -------------------------------------------------------------------
# 4. HERO STYLING & HEADER
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        border: 1px solid #334155;
        margin-bottom: 1rem;
    }
    .hero-title { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; }
    .hero-eta { font-size: 2.35rem; font-weight: 800; line-height: 1.15; margin: 0.2rem 0; }
    .hero-sub { font-size: 0.95rem; color: #cbd5e1; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🚦 Bangkok A-to-B Traffic & ML ETA Dashboard")
artifacts = load_artifacts()

# -------------------------------------------------------------------
# 5. SIDEBAR CONTROLS
# -------------------------------------------------------------------
with st.sidebar:
    st.header("Mode & Scenario Controls")
    mode = st.radio("Context Mode", ["Live Bangkok Feeds", "Manual What-If Scenario"])

    if mode == "Live Bangkok Feeds":
        st.caption("🔄 Auto-updates every 5 minutes")
        if st.button("Refresh Live Feeds Now", use_container_width=True):
            fetch_live_context.clear()
            st.rerun()
        dep_hour = 18
        day_of_week = 1
        is_weekend = False
        is_holiday = False
        rain_mm = 0.0
        manual_inc = manual_mob = manual_flood = 0
        target_road_kw = None
    else:
        dep_hour = st.slider("Departure Hour (Bangkok)", 0, 23, 18)
        day_of_week = st.selectbox(
            "Day of Week",
            list(range(7)),
            format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
            index=1,
        )
        is_weekend = day_of_week >= 5
        is_holiday = st.checkbox("Thai Public Holiday", value=False)
        rain_label = st.radio("Rainfall Level", list(RAIN_LEVEL_TO_MM.keys()), index=0)
        rain_mm = RAIN_LEVEL_TO_MM[rain_label]

        st.markdown("**Disruption Simulation (Tests Dijkstra Rerouting)**")
        corridor_choice = st.selectbox("Affected Corridor", CORRIDOR_OPTIONS, index=0)
        target_road_kw = None if corridor_choice.startswith("All") else corridor_choice.split(" (")[0]
        manual_inc = int(st.toggle("Traffic Incident on Corridor", value=False))
        manual_mob = int(st.toggle("Mob / Protest / Closure on Corridor", value=False))
        manual_flood = int(st.toggle("Flooding on Corridor", value=False))

    st.divider()
    st.caption(f"ML Model: {'Loaded (traffic_models.joblib)' if artifacts else 'Rule-based fallback'}")

# -------------------------------------------------------------------
# 6. ORIGIN / DESTINATION SELECTOR WITH SWAP BUTTON
# -------------------------------------------------------------------
if "origin_idx" not in st.session_state:
    st.session_state.origin_idx = PLACES.index("Rama 9")
if "dest_idx" not in st.session_state:
    st.session_state.dest_idx = PLACES.index("Sathorn")

c_orig, c_swap, c_dest = st.columns([5, 1, 5], vertical_alignment="bottom")
with c_orig:
    origin = st.selectbox("Origin (A)", PLACES, index=st.session_state.origin_idx, key="origin_select")
    st.session_state.origin_idx = PLACES.index(origin)
with c_swap:
    if st.button("⇄ Swap", use_container_width=True):
        st.session_state.origin_idx, st.session_state.dest_idx = (
            st.session_state.dest_idx,
            st.session_state.origin_idx,
        )
        st.rerun()
with c_dest:
    destination = st.selectbox("Destination (B)", PLACES, index=st.session_state.dest_idx, key="dest_select")
    st.session_state.dest_idx = PLACES.index(destination)

# -------------------------------------------------------------------
# 7. LIVE AUTO-REFRESH DASHBOARD FRAGMENT (LOCKED TO 5 MIN IN LIVE MODE)
# -------------------------------------------------------------------
run_every = "5m" if mode == "Live Bangkok Feeds" else None


@st.fragment(run_every=run_every)
def render_dashboard():
    if origin == destination:
        st.warning("Origin and Destination are the same. Choose two different junctions.")
        return

    if mode == "Live Bangkok Feeds":
        now_bkk = pd.Timestamp.now(tz="Asia/Bangkok")
        curr_hour = now_bkk.hour
        curr_dow = now_bkk.dayofweek
        curr_wknd = curr_dow >= 5
        curr_hol = now_bkk.strftime("%Y-%m-%d") in get_thai_holidays_for_year(now_bkk.year)
        curr_rain, live_events = fetch_live_context()

        st.caption(
            f"🟢 Live Bangkok Feeds (5-min auto-refresh) | "
            f"Updated: {now_bkk.strftime('%a %d %b %Y %H:%M:%S')} ICT | "
            f"Holiday: {'Yes' if curr_hol else 'No'} | "
            f"Rain: {curr_rain:.1f} mm/hr | Active BKK Events: {len(live_events)}"
        )
    else:
        curr_hour = dep_hour
        curr_dow = day_of_week
        curr_wknd = is_weekend
        curr_hol = is_holiday
        curr_rain = rain_mm
        live_events = []

    # Pre-evaluate every directed edge under current conditions so Dijkstra routes around congestion
    evaluated_by_section = {}
    for edge in ROUTE_GRAPH:
        evaluated_by_section[edge["section"]] = evaluate_edge(
            edge=edge,
            artifacts=artifacts,
            mode=mode,
            dep_hour=curr_hour,
            day_of_week=curr_dow,
            is_weekend=curr_wknd,
            is_holiday=curr_hol,
            rain_mm=curr_rain,
            live_events=live_events,
            manual_inc=manual_inc,
            manual_mob=manual_mob,
            manual_flood=manual_flood,
            target_road_kw=target_road_kw,
        )

    fastest_edges = find_fastest_path(
        origin,
        destination,
        edge_cost_fn=lambda e: evaluated_by_section[e["section"]]["est_min"],
    )
    baseline_edges = find_fastest_path(
        origin,
        destination,
        edge_cost_fn=lambda e: float(e["baseline_min"]),
    )

    if not fastest_edges:
        st.error("No connected route found between these points.")
        return

    segs = [evaluated_by_section[e["section"]] for e in fastest_edges]
    total_dist = sum(s["distance_km"] for s in segs)
    total_base = sum(s["baseline_min"] for s in segs)
    total_est = sum(s["est_min"] for s in segs)
    total_delay = round(total_est - total_base, 1)
    via_nodes = " → ".join([segs[0]["from"]] + [s["to"] for s in segs])

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">Fastest Predicted Route • {origin} to {destination}</div>
            <div class="hero-eta">{total_est:.1f} min <span style="font-size:1.1rem; font-weight:500; color:#94a3b8;">({total_delay:+.1f} min vs baseline)</span></div>
            <div class="hero-sub">Distance: <b>{total_dist:.1f} km</b> &nbsp;|&nbsp; Baseline: <b>{total_base:.1f} min</b> &nbsp;|&nbsp; Path: {via_nodes}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Notify user if live congestion or simulated disruption triggered a Dijkstra detour
    fastest_sections = [e["section"] for e in fastest_edges]
    baseline_sections = [e["section"] for e in baseline_edges]
    if fastest_sections != baseline_sections:
        alt_segs = [evaluated_by_section[e["section"]] for e in baseline_edges]
        alt_est = sum(s["est_min"] for s in alt_segs)
        saved_min = round(alt_est - total_est, 1)
        st.info(
            f"🔀 **Congestion Reroute Active:** Detoured around slower corridor "
            f"(saving **{saved_min:.1f} min** vs standard path `{ ' → '.join([alt_segs[0]['from']] + [s['to'] for s in alt_segs]) }` at {alt_est:.1f} min)."
        )

    rows = []
    for i, s in enumerate(segs, start=1):
        rows.append({
            "Step": i,
            "Section": s["section"],
            "Corridor": f"{s['road_keyword']} ({s['road_en']})",
            "Distance (km)": s["distance_km"],
            "Baseline (min)": s["baseline_min"],
            "Estimated (min)": s["est_min"],
            "Delay (min)": s["delay_min"],
            "ML PCU": s["pred_pcu"] if s["pred_pcu"] is not None else "N/A",
            "Active Factors": s["active_factors"],
        })
    df_out = pd.DataFrame(rows)

    # Interactive PyDeck Map with OSRM road-snapped polylines
    st.subheader("Route Traffic Map")
    st.caption("🟢 Normal flow (≤ +0.5 min)  |  🟠 Moderate delay (+0.5 to +2.5 min)  |  🔴 Heavy delay / incident (> +2.5 min)")

    path_records = []
    all_lons, all_lats = [], []
    for seg in segs:
        p_start = PLACE_COORDS[seg["from"]]
        p_end = PLACE_COORDS[seg["to"]]
        coords = get_road_polyline(p_start["lat"], p_start["lon"], p_end["lat"], p_end["lon"])
        for lon_pt, lat_pt in coords:
            all_lons.append(lon_pt)
            all_lats.append(lat_pt)

        path_records.append({
            "path": coords,
            "color": get_traffic_color(seg["delay_min"]),
            "name": f"{seg['section']} ({seg['road_en']})",
            "info": (
                f"{seg['distance_km']} km | ETA: {seg['est_min']} min ({seg['delay_min']:+.1f} min) | "
                f"Factors: {seg['active_factors']}"
            ),
        })

    node_names = [segs[0]["from"]] + [s["to"] for s in segs]
    marker_records = []
    for idx, place_name in enumerate(node_names):
        pt = PLACE_COORDS[place_name]
        if idx == 0:
            role, fill_color = "Start (Origin)", [22, 163, 74, 255]
        elif idx == len(node_names) - 1:
            role, fill_color = "Destination", [220, 38, 38, 255]
        else:
            role, fill_color = "Waypoint", [255, 255, 255, 255]
        marker_records.append({
            "lon": pt["lon"],
            "lat": pt["lat"],
            "name": f"{role}: {place_name}",
            "info": "Route endpoint" if idx in (0, len(node_names) - 1) else "Intermediate junction",
            "fill_color": fill_color,
            "radius": 110 if idx in (0, len(node_names) - 1) else 70,
        })

    span = max(max(all_lats) - min(all_lats), max(all_lons) - min(all_lons), 0.01)
    zoom_level = float(np.clip(14.3 - np.log2(span / 0.015), 11.0, 14.5))

    deck = pdk.Deck(
        layers=[
            pdk.Layer(
                "PathLayer",
                data=path_records,
                get_path="path",
                get_color=[30, 41, 59, 210],
                width_scale=1,
                width_min_pixels=9,
                cap_rounded=True,
                joint_rounded=True,
            ),
            pdk.Layer(
                "PathLayer",
                data=path_records,
                get_path="path",
                get_color="color",
                width_scale=1,
                width_min_pixels=5,
                cap_rounded=True,
                joint_rounded=True,
                pickable=True,
            ),
            pdk.Layer(
                "ScatterplotLayer",
                data=marker_records,
                get_position=["lon", "lat"],
                get_fill_color="fill_color",
                get_line_color=[15, 23, 42, 255],
                line_width_min_pixels=2,
                stroked=True,
                get_radius="radius",
                radius_min_pixels=6,
                radius_max_pixels=12,
                pickable=True,
            ),
        ],
        initial_view_state=pdk.ViewState(
            latitude=float(np.mean(all_lats)),
            longitude=float(np.mean(all_lons)),
            zoom=zoom_level,
            pitch=0,
        ),
        tooltip={
            "html": "<b>{name}</b><br/>{info}",
            "style": {"backgroundColor": "#0f172a", "color": "#f8fafc", "fontSize": "13px"},
        },
    )
    st.pydeck_chart(deck, use_container_width=True)

    st.subheader("Section-by-Section Travel Time Breakdown")
    st.dataframe(df_out, width="stretch", hide_index=True)
    st.bar_chart(df_out.set_index("Section")[["Baseline (min)", "Estimated (min)"]])


render_dashboard()
