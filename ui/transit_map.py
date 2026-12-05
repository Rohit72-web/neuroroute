from __future__ import annotations

import html

from app.schemas import RouteResponse

COLORS = {
    "paper": "#E6ECEE",
    "ink": "#17252E",
    "dim": "#C8D3D7",
    "dim_text": "#6B7C85",
    "local": "#1B9E5A",      # S (Green)
    "regional": "#2563C9",   # M / RAG (Blue)
    "express": "#D6342B",    # L (Red)
    "inspector": "#F2A900",  # V / VLM (Amber)
    "workshop": "#7A3FB0",   # Sandbox / Calculator (Purple)
}

# Clean 720x360 octilinear metro layout (45° and 90° angles only)
STATIONS: dict[str, tuple[int, int, str, str, bool]] = {
    # id: (x, y, label, line_key, is_interchange)
    "ENTRY":    (70,  180, "Ticket",       "ink",       True),
    "CACHE":    (130, 58,  "Shuttle",      "local",     False),
    "L":        (260, 70,  "Express (L)",  "express",   True),
    "RETRIEVE": (200, 180, "Archive (RAG)","regional",  False),
    "M":        (360, 180, "Regional (M)", "regional",  True),
    "S":        (220, 290, "Local (S)",    "local",     True),
    "WORKSHOP": (380, 290, "Workshop",     "workshop",  False),
    "V":        (520, 180, "Inspector (V)","inspector", True),
    "EXIT":     (645, 180, "Barrier",      "ink",       True),
}

# Static octilinear routes (45° / 90° segments only)
BASE_TRACKS: list[tuple[str, str, str]] = [
    ("express",  "M 70 180 L 180 70 L 410 70 L 520 180", COLORS["express"]),
    ("regional", "M 70 180 L 520 180", COLORS["regional"]),
    ("local",    "M 70 180 L 180 290 L 220 290", COLORS["local"]),
    ("workshop", "M 220 290 L 380 290 L 490 180", COLORS["workshop"]),
    ("inspector","M 520 180 L 645 180", COLORS["inspector"]),
]


def _station_for_node(kind: str, model_name: str | None, node_id: str) -> str:
    if kind == "cache":
        return "CACHE"
    if kind == "retrieve":
        return "RETRIEVE"
    if kind in ("sandbox", "calc"):
        return "WORKSHOP"
    if kind in ("verify", "vlm"):
        return "V"
    nid = node_id.lower()
    if nid.startswith("s") or (model_name and "1.5b" in model_name.lower()):
        return "S"
    if nid.startswith("l") or nid.startswith("r3") or nid == "l_reason":
        return "L"
    return "M"


def _line_color_for_station(sid: str) -> str:
    if sid in STATIONS:
        key = STATIONS[sid][3]
        return COLORS.get(key, COLORS["ink"])
    return COLORS["ink"]


def render_transit_map_svg(
    resp: RouteResponse | None = None,
    *,
    width: int = 720,
    height: int = 360,
    title: str = "Network Map",
) -> str:
    """Render a clean, self-explanatory octilinear Transit Map SVG from RouteResponse."""
    visited_stations: list[str] = ["ENTRY"]
    station_status: dict[str, str] = {"ENTRY": "ok"}
    hedged_tracks: list[tuple[str, str, bool]] = []
    transfer_links: list[tuple[str, str]] = []
    is_cache = False
    is_abstain = False
    passed_gate = True
    conf = 0.0
    tau = 0.7

    if resp is not None:
        is_cache = resp.cache_hit
        is_abstain = resp.status.value == "abstained"
        conf = resp.final_confidence
        tau = resp.tau

        if is_cache:
            visited_stations.append("CACHE")
            station_status["CACHE"] = "ok"
        else:
            prev_station = "ENTRY"
            for rung_idx, rung in enumerate(resp.rungs):
                if rung.cancelled:
                    last_st = prev_station
                    for node in rung.nodes:
                        st = _station_for_node(node.kind, node.model_name, node.node_id)
                        x1, y1 = STATIONS[last_st][0], STATIONS[last_st][1]
                        x2, y2 = STATIONS[st][0], STATIONS[st][1]
                        hedged_tracks.append(
                            (f"M {x1} {y1 - 8} L {x2} {y2 - 8}", _line_color_for_station(st), True)
                        )
                        station_status[st] = "cancelled"
                        last_st = st
                    continue

                if rung_idx > 0 and prev_station != "ENTRY":
                    first_node = rung.nodes[0] if rung.nodes else None
                    if first_node:
                        next_st = _station_for_node(first_node.kind, first_node.model_name, first_node.node_id)
                        if next_st != prev_station:
                            transfer_links.append((prev_station, next_st))

                for node in rung.nodes:
                    st = _station_for_node(node.kind, node.model_name, node.node_id)
                    if st not in visited_stations:
                        visited_stations.append(st)
                    station_status[st] = "ok" if node.ok else "failed"
                    prev_station = st
                passed_gate = rung.passed_gate

        visited_stations.append("EXIT")
        station_status["EXIT"] = "failed" if is_abstain else ("ok" if passed_gate else "failed")

    # Build colored segments for the traveled route
    active_pts = [(STATIONS[s][0], STATIONS[s][1], s) for s in visited_stations if s in STATIONS]
    active_path_d = ""
    if len(active_pts) >= 2:
        active_path_d = "M " + " L ".join(f"{x} {y}" for x, y, _ in active_pts)

    gap_px = max(6, min(28, int(14 + (conf - tau) * 30))) if resp else 18
    bar_color = COLORS["express"] if (resp and (not passed_gate or is_abstain)) else COLORS["local"]

    svg: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg" style="background:{COLORS["paper"]};border:1px solid #C8D3D7;font-family:Overpass,sans-serif;">',
        """
        <style>
          .track-dim { fill: none; stroke: #C8D3D7; stroke-width: 5; stroke-linecap: round; stroke-linejoin: round; }
          .hedge { fill: none; stroke-width: 3; stroke-dasharray: 6 5; }
          .transfer { fill: none; stroke: #17252E; stroke-width: 2.5; stroke-dasharray: 4 3; }
          .station-ok { fill: #FFFFFF; stroke: #17252E; stroke-width: 3.5; }
          .station-failed { fill: #FDE8E8; stroke: #D6342B; stroke-width: 3.5; }
          .station-cancelled { fill: #E6ECEE; stroke: #7C8B91; stroke-width: 2.5; }
          .station-dim { fill: #F4F7F8; stroke: #A3B2B8; stroke-width: 2; }
          .lbl { fill: #17252E; font-size: 12px; font-weight: 700; }
          .lbl-dim { fill: #7E8E96; font-size: 11px; font-weight: 600; }
          .lbl-sub { fill: #17252E; font-size: 10px; font-weight: 700; }
        </style>
        """,
        f'<text x="16" y="24" font-size="13" font-weight="700" fill="{COLORS["ink"]}">{html.escape(title)}</text>',
    ]

    # Base tracks: full color when idle (overview), dimmed grey when showing a specific request
    for _, path_d, color in BASE_TRACKS:
        if resp is None:
            svg.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round" opacity="0.88"/>')
        else:
            svg.append(f'<path d="{path_d}" class="track-dim"/>')

    # Cache shuttle loop
    if is_cache:
        svg.append(
            f'<path d="M 70 180 L 70 58 L 130 58 L 190 58 L 190 120 L 645 180" fill="none" stroke="{COLORS["local"]}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        svg.append(f'<text x="130" y="36" class="lbl" text-anchor="middle" fill="{COLORS["local"]}">Shuttle (~10 ms cache hit)</text>')

    # Hedged / cancelled tracks
    for hd, hcol, is_canc in hedged_tracks:
        svg.append(f'<path d="{hd}" class="hedge" stroke="{hcol}"/>')
        if is_canc:
            coords = hd.split()
            if len(coords) >= 6:
                ex, ey = coords[-2], coords[-1]
                svg.append(f'<text x="{ex}" y="{ey}" fill="#D6342B" font-size="16" font-weight="bold">×</text>')

    # Transfer walking links
    for st_a, st_b in transfer_links:
        ax, ay = STATIONS[st_a][0], STATIONS[st_a][1]
        bx, by = STATIONS[st_b][0], STATIONS[st_b][1]
        svg.append(f'<path d="M {ax} {ay} L {bx} {by}" class="transfer"/>')
        mx, my = (ax + bx) // 2, (ay + by) // 2 - 8
        svg.append(f'<rect x="{mx - 26}" y="{my - 10}" width="52" height="14" rx="2" fill="#FFFFFF" stroke="#17252E" stroke-width="1"/>')
        svg.append(f'<text x="{mx}" y="{my}" class="lbl-sub" text-anchor="middle">Transfer</text>')

    # Traveled path colored per destination station's line + single animated passenger dot
    if resp is not None and len(active_pts) >= 2 and not is_cache:
        for i in range(len(active_pts) - 1):
            x1, y1, _ = active_pts[i]
            x2, y2, dst = active_pts[i + 1]
            seg_col = _line_color_for_station(dst)
            if seg_col == COLORS["ink"]:
                seg_col = _line_color_for_station(active_pts[i][2])
            if seg_col == COLORS["ink"]:
                seg_col = COLORS["regional"]
            svg.append(f'<path d="M {x1} {y1} L {x2} {y2}" fill="none" stroke="{seg_col}" stroke-width="12" opacity="0.22" stroke-linecap="round"/>')
            svg.append(f'<path d="M {x1} {y1} L {x2} {y2}" fill="none" stroke="{seg_col}" stroke-width="6" stroke-linecap="round"/>')

    if active_path_d:
        svg.append(f'<path id="activeRoute" d="{active_path_d}" fill="none" stroke="none"/>')
        svg.append(
            '<circle r="7" fill="#F2A900" stroke="#17252E" stroke-width="2.5">'
            '<animateMotion dur="1.1s" repeatCount="1" fill="freeze"><mpath href="#activeRoute"/></animateMotion>'
            "</circle>"
        )

    # Stations
    for sid, (sx, sy, label, _, is_interchange) in STATIONS.items():
        if sid == "CACHE" and not is_cache:
            continue
        r = 10 if is_interchange else 7
        is_visited = (resp is None) or (sid in visited_stations) or (sid in station_status)
        st_cls = "station-ok" if resp is None else (f"station-{station_status[sid]}" if sid in station_status else "station-dim")
        lbl_cls = "lbl" if is_visited else "lbl-dim"

        svg.append(f'<circle cx="{sx}" cy="{sy}" r="{r}" class="{st_cls}"/>')
        if resp is not None and sid in visited_stations and sid not in ("ENTRY", "EXIT"):
            step_num = visited_stations.index(sid)
            svg.append(f'<text x="{sx}" y="{sy + 3.5}" font-size="10" font-weight="700" fill="#17252E" text-anchor="middle">{step_num}</text>')

        ly = sy - 16 if sy <= 180 else sy + 24
        if sid == "ENTRY":
            ly = sy + 24
        svg.append(f'<text x="{sx}" y="{ly}" class="{lbl_cls}" text-anchor="middle">{html.escape(label)}</text>')

    # Exit ticket barrier (gap width encodes confidence vs tau)
    ex, ey = STATIONS["EXIT"][0], STATIONS["EXIT"][1]
    svg.append(f'<line x1="{ex + 22}" y1="{ey - 26}" x2="{ex + 22}" y2="{ey - gap_px // 2}" stroke="{bar_color}" stroke-width="5"/>')
    svg.append(f'<line x1="{ex + 22}" y1="{ey + gap_px // 2}" x2="{ex + 22}" y2="{ey + 26}" stroke="{bar_color}" stroke-width="5"/>')
    if is_abstain:
        svg.append(f'<line x1="{ex + 22}" y1="{ey - 26}" x2="{ex + 22}" y2="{ey + 26}" stroke="{COLORS["express"]}" stroke-width="6"/>')
        svg.append(f'<text x="{ex}" y="{ey + 36}" fill="{COLORS["express"]}" font-size="11" font-weight="700" text-anchor="middle">Needs a person</text>')
    elif resp is not None and not passed_gate:
        svg.append(f'<text x="{ex}" y="{ey + 36}" fill="{COLORS["express"]}" font-size="11" font-weight="700" text-anchor="middle">Held at barrier</text>')
    elif resp is not None:
        svg.append(f'<text x="{ex}" y="{ey + 36}" fill="{COLORS["local"]}" font-size="11" font-weight="700" text-anchor="middle">Cleared ({conf:.2f} ≥ {tau:.2f})</text>')

    # Bottom legend inside SVG
    legend = [
        ("Local (S)", COLORS["local"], 24),
        ("Regional (M / RAG)", COLORS["regional"], 120),
        ("Express (L)", COLORS["express"], 270),
        ("Inspector (V)", COLORS["inspector"], 380),
        ("Workshop (Tools)", COLORS["workshop"], 500),
    ]
    for lname, lcol, lx in legend:
        svg.append(f'<rect x="{lx}" y="{height - 24}" width="14" height="6" rx="2" fill="{lcol}"/>')
        svg.append(f'<text x="{lx + 20}" y="{height - 17}" font-size="11" font-weight="600" fill="{COLORS["ink"]}">{lname}</text>')

    svg.append("</svg>")
    return "\n".join(svg)
