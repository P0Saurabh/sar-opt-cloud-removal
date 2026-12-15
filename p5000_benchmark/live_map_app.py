"""
Interactive Open-Source Map Web App for Live Satellite Cloud Removal.

Serves a local EO-browser style web UI (Leaflet + Leaflet.Draw + OSM Geocoder)
where the user can:
  1. Search any place or zoom up to max satellite zoom (z=19) and draw a box.
  2. Pick Start Date, End Date, Max Time Gap (days), and Model (dsen2_cr / sar_opt_cgan).
  3. Fetch time-matched Sentinel-1 (SAR) + Sentinel-2 (cloudy optical) frames
     via Microsoft Planetary Computer and inspect the cloud-free reconstruction
     with an interactive before/after swipe slider and GeoTIFF download.

Run:
    python live_map_app.py --port 8765
Then open http://127.0.0.1:8765 in your browser.
"""

import argparse
import base64
import io
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image as PILImage

from live_satellite_inference import (
    fetch_aligned_pair,
    load_trained_model,
    run_tiled_inference,
    save_outputs,
    search_time_matched_pair,
)

BENCH_DIR = Path(__file__).resolve().parent
OUT_DIR = BENCH_DIR / "outputs_live"

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SAR-Optical Cloud Removal — Live EO Console</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.css" />
  <style>
    :root {
      --bg: #090a0d;
      --surface: #111318;
      --surface-2: #181b22;
      --border: rgba(255, 255, 255, 0.08);
      --border-strong: rgba(255, 255, 255, 0.16);
      --text: #f3f4f6;
      --muted: #8b92a5;
      --accent: #10b981;
      --accent-hover: #059669;
      --accent-soft: rgba(16, 185, 129, 0.12);
      --danger: #ef4444;
      --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
      --sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); -webkit-font-smoothing: antialiased; }
    .app { display: flex; height: 100vh; width: 100vw; overflow: hidden; }

    /* Map stage */
    .stage { position: relative; flex: 1; height: 100%; background: #050608; }
    #map { width: 100%; height: 100%; }

    /* Floating search bar over map */
    .search-bar {
      position: absolute; top: 14px; left: 56px; z-index: 1000;
      display: flex; align-items: center; gap: 6px;
      background: rgba(17, 19, 24, 0.92); backdrop-filter: blur(10px);
      border: 1px solid var(--border-strong); border-radius: 8px;
      padding: 4px 6px 4px 12px; width: 320px; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    }
    .search-bar input {
      flex: 1; background: transparent; border: none; outline: none;
      color: var(--text); font-size: 13px; font-family: var(--sans);
    }
    .search-bar input::placeholder { color: var(--muted); }
    .search-bar button {
      background: var(--surface-2); border: 1px solid var(--border); color: var(--text);
      font-size: 12px; font-weight: 500; padding: 5px 10px; border-radius: 6px; cursor: pointer;
    }
    .search-bar button:hover { border-color: var(--border-strong); background: #222630; }

    /* Bottom-left telemetry pill */
    .coord-pill {
      position: absolute; bottom: 16px; left: 16px; z-index: 1000;
      background: rgba(17, 19, 24, 0.88); backdrop-filter: blur(8px);
      border: 1px solid var(--border); border-radius: 6px;
      padding: 6px 10px; font-family: var(--mono); font-size: 11px; color: var(--muted);
      display: flex; gap: 12px; pointer-events: none;
    }
    .coord-pill span b { color: var(--text); font-weight: 500; }

    /* Dark Leaflet overrides */
    .leaflet-bar a, .leaflet-control-layers {
      background: rgba(17, 19, 24, 0.92) !important; color: var(--text) !important;
      border-color: var(--border-strong) !important;
    }
    .leaflet-bar a:hover { background: var(--surface-2) !important; }
    .leaflet-control-layers-expanded { padding: 8px 12px !important; font-size: 12px; }

    /* Right Inspector Sidebar */
    .sidebar {
      width: 440px; height: 100%; background: var(--surface);
      border-left: 1px solid var(--border); display: flex; flex-direction: column;
    }
    .sidebar-header {
      padding: 18px 20px 14px; border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .brand-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }
    .brand h1 { margin: 0; font-size: 14px; font-weight: 600; letter-spacing: -0.01em; }
    .badge {
      font-family: var(--mono); font-size: 10px; color: var(--accent);
      background: var(--accent-soft); padding: 3px 8px; border-radius: 999px;
      border: 1px solid rgba(16, 185, 129, 0.25);
    }

    .sidebar-body { flex: 1; overflow-y: auto; padding: 18px 20px; display: flex; flex-direction: column; gap: 18px; }
    .section-title {
      font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
    }
    .footprint { font-family: var(--mono); font-size: 11px; color: var(--accent); text-transform: none; letter-spacing: 0; }

    .field-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .field label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 5px; }
    .field input, .field select {
      width: 100%; padding: 8px 10px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--bg); color: var(--text);
      font-size: 12.5px; font-family: var(--sans); outline: none; transition: border-color 0.15s;
    }
    .field input.mono { font-family: var(--mono); font-size: 11.5px; }
    .field input:focus, .field select:focus { border-color: var(--accent); }

    /* Model selector cards */
    .model-cards { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .model-card {
      padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--bg); cursor: pointer; transition: all 0.15s; text-align: left;
    }
    .model-card:hover { border-color: var(--border-strong); }
    .model-card.active { border-color: var(--accent); background: var(--accent-soft); }
    .model-card .m-name { font-size: 12.5px; font-weight: 600; color: var(--text); }
    .model-card .m-stat { font-family: var(--mono); font-size: 10.5px; color: var(--muted); margin-top: 3px; }

    .btn-primary {
      width: 100%; padding: 11px 14px; border-radius: 8px; border: none;
      background: var(--accent); color: #042f2e; font-size: 13px; font-weight: 600;
      cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 8px;
      transition: background 0.15s;
    }
    .btn-primary:hover { background: var(--accent-hover); color: #fff; }
    .btn-primary:disabled { background: var(--surface-2); color: var(--muted); cursor: not-allowed; }

    .status-line {
      font-size: 12px; color: var(--muted); padding: 9px 12px; border-radius: 6px;
      background: var(--surface-2); border: 1px solid var(--border); line-height: 1.45;
    }
    .status-line.error { color: #fca5a5; border-color: rgba(239,68,68,0.35); background: rgba(239,68,68,0.08); }

    /* Results & Before/After Swipe Slider */
    .telemetry-grid {
      display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
      padding: 10px; border-radius: 8px; background: var(--bg); border: 1px solid var(--border);
    }
    .t-item { font-size: 11px; color: var(--muted); }
    .t-item b { display: block; font-family: var(--mono); font-size: 11.5px; color: var(--text); margin-top: 2px; font-weight: 500; }

    .compare-wrap {
      position: relative; width: 100%; aspect-ratio: 1 / 1; border-radius: 8px;
      overflow: hidden; border: 1px solid var(--border-strong); user-select: none; background: #000;
    }
    .compare-wrap img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; pointer-events: none; }
    .compare-after { clip-path: inset(0 0 0 50%); }
    .compare-divider {
      position: absolute; top: 0; bottom: 0; left: 50%; width: 2px; background: #fff;
      box-shadow: 0 0 8px rgba(0,0,0,0.8); pointer-events: none;
    }
    .compare-handle {
      position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
      width: 28px; height: 28px; border-radius: 50%; background: #fff; color: #090a0d;
      display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 700;
      box-shadow: 0 2px 10px rgba(0,0,0,0.6); pointer-events: none;
    }
    .compare-tag {
      position: absolute; top: 10px; font-family: var(--mono); font-size: 10px;
      padding: 3px 7px; border-radius: 4px; background: rgba(9, 10, 13, 0.78); color: #fff;
      border: 1px solid rgba(255,255,255,0.14); pointer-events: none;
    }
    .tag-left { left: 10px; }
    .tag-right { right: 10px; color: var(--accent); }

    .result-actions { display: flex; gap: 8px; margin-top: 8px; }
    .btn-sec {
      flex: 1; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border-strong);
      background: var(--surface-2); color: var(--text); font-size: 12px; font-weight: 500;
      text-decoration: none; text-align: center; cursor: pointer;
    }
    .btn-sec:hover { background: #222630; }
    .strip-img { width: 100%; border-radius: 8px; border: 1px solid var(--border); margin-top: 10px; }
  </style>
</head>
<body>
  <div class="app">
    <div class="stage">
      <div class="search-bar">
        <input id="placeQuery" type="text" placeholder="Search city, coordinates, or region..." onkeydown="if(event.key==='Enter') searchPlace()" />
        <button onclick="searchPlace()">Go</button>
      </div>
      <div id="map"></div>
      <div class="coord-pill">
        <span>LAT <b id="curLat">18.5000</b></span>
        <span>LON <b id="curLon">73.8000</b></span>
        <span>ZOOM <b id="curZoom">12</b>/19</span>
      </div>
    </div>

    <aside class="sidebar">
      <div class="sidebar-header">
        <div class="brand">
          <div class="brand-dot"></div>
          <h1>Live EO Cloud Removal</h1>
        </div>
        <span class="badge">S1 + S2 STAC</span>
      </div>

      <div class="sidebar-body">
        <div>
          <div class="section-title">
            <span>Area of Interest</span>
            <span class="footprint" id="footprintLabel">~10.6 x 11.1 km</span>
          </div>
          <div class="field">
            <input id="bboxInput" class="mono" type="text" value="73.7500, 18.4500, 73.8500, 18.5500" onchange="syncRectFromInput()" />
          </div>
        </div>

        <div>
          <div class="section-title"><span>Acquisition Window</span></div>
          <div class="field-grid">
            <div class="field">
              <label>Start Date</label>
              <input id="startDate" type="date" value="2024-07-01" />
            </div>
            <div class="field">
              <label>End Date</label>
              <input id="endDate" type="date" value="2024-08-15" />
            </div>
            <div class="field">
              <label>Max Time Gap (Days)</label>
              <input id="maxGap" type="number" min="1" max="30" value="12" />
            </div>
            <div class="field">
              <label>Min Cloud Cover (%)</label>
              <input id="minCloud" type="number" min="0" max="100" value="20" />
            </div>
          </div>
        </div>

        <div>
          <div class="section-title"><span>Reconstruction Model</span></div>
          <div class="model-cards">
            <button type="button" class="model-card active" data-model="dsen2_cr" onclick="selectModel('dsen2_cr', this)">
              <div class="m-name">DSen2-CR</div>
              <div class="m-stat">Rank #1 · PSNR 26.30</div>
            </button>
            <button type="button" class="model-card" data-model="sar_opt_cgan" onclick="selectModel('sar_opt_cgan', this)">
              <div class="m-name">SAR-Opt-cGAN</div>
              <div class="m-stat">Rank #2 · PSNR 24.73</div>
            </button>
          </div>
        </div>

        <div class="field">
          <label>Output Grid Resolution</label>
          <select id="gridSize">
            <option value="256">256 × 256 px (Single Tile, Fast)</option>
            <option value="512" selected>512 × 512 px (Tiled Overlap Blend)</option>
          </select>
        </div>

        <div style="display:flex; gap:8px;">
          <button id="previewBtn" type="button" class="btn-sec" onclick="previewPair()">
            Preview Cloudy S2 + S1 SAR
          </button>
          <button id="runBtn" class="btn-primary" style="flex:1.4;" onclick="runPipeline()">
            <span>Generate Cloud-Free</span>
          </button>
        </div>

        <div id="status" class="status-line">
          Draw a rectangle on the map, click <b>Preview Cloudy S2 + S1 SAR</b> to inspect the raw satellite frames, then click <b>Generate Cloud-Free</b>.
        </div>

        <div id="previewBox" style="display:none;">
          <div class="section-title"><span>Live Input Frames (S2 Cloudy + S1 SAR)</span></div>
          <div class="telemetry-grid" id="previewTelemetry"></div>
          <div class="field-grid" style="margin-top:8px;">
            <div>
              <div style="font-size:11px; color:var(--muted); margin-bottom:4px;">Cloudy Sentinel-2</div>
              <img id="prevCloudy" style="width:100%; border-radius:6px; border:1px solid var(--border);" alt="Cloudy S2" />
            </div>
            <div>
              <div style="font-size:11px; color:var(--muted); margin-bottom:4px;">Sentinel-1 SAR (VV)</div>
              <img id="prevSar" style="width:100%; border-radius:6px; border:1px solid var(--border);" alt="S1 SAR" />
            </div>
          </div>
        </div>

        <div id="results" style="display:none;">
          <div class="section-title"><span>Cloud-Free Reconstruction</span></div>
          <div class="telemetry-grid" id="telemetry"></div>
          <div style="margin-top:10px;" class="compare-wrap" id="compareWrap">
            <img id="imgBefore" alt="Cloudy Sentinel-2" />
            <img id="imgAfter" class="compare-after" alt="Cloud-Free Reconstruction" />
            <div class="compare-divider" id="compareDiv"></div>
            <div class="compare-handle" id="compareHandle">&#8596;</div>
            <span class="compare-tag tag-left">CLOUDY S2</span>
            <span class="compare-tag tag-right" id="previewLabel">RECONSTRUCTION</span>
          </div>
          <label><input id="enhancePreview" type="checkbox"> Enhance RGB contrast and detail</label>
          <div class="result-actions">
            <a id="downloadTif" class="btn-sec" href="#" download>Download 13-Band GeoTIFF</a>
          </div>
          <img id="stripImg" class="strip-img" alt="Full Comparison Strip" />
        </div>
      </div>
    </aside>
  </div>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://unpkg.com/leaflet-draw@1.0.4/dist/leaflet.draw.js"></script>
  <script>
    let selectedModel = 'dsen2_cr';

    const satellite = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      { maxZoom: 19, attribution: 'Tiles &copy; Esri' }
    );
    const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19, attribution: '&copy; OpenStreetMap'
    });

    const map = L.map('map', { center: [18.50, 73.80], zoom: 12, maxZoom: 19, layers: [satellite] });
    L.control.layers({ 'Satellite (Max Zoom 19)': satellite, 'OpenStreetMap': osm }).addTo(map);

    const drawnItems = new L.FeatureGroup();
    map.addLayer(drawnItems);
    const drawControl = new L.Control.Draw({
      draw: {
        polyline: false, polygon: false, circle: false, marker: false, circlemarker: false,
        rectangle: { shapeOptions: { color: '#10b981', weight: 2, fillOpacity: 0.12 } }
      },
      edit: { featureGroup: drawnItems }
    });
    map.addControl(drawControl);

    function updateFootprint(b) {
      const latMid = (b.getSouth() + b.getNorth()) / 2;
      const hKm = Math.abs(b.getNorth() - b.getSouth()) * 111.32;
      const wKm = Math.abs(b.getEast() - b.getWest()) * 111.32 * Math.cos(latMid * Math.PI / 180);
      document.getElementById('footprintLabel').textContent = `~${wKm.toFixed(1)} × ${hKm.toFixed(1)} km`;
    }

    function setBboxFromBounds(b) {
      const vals = [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()].map(v => v.toFixed(4));
      document.getElementById('bboxInput').value = vals.join(', ');
      updateFootprint(b);
    }

    function syncRectFromInput() {
      const p = document.getElementById('bboxInput').value.split(',').map(s => parseFloat(s.trim()));
      if (p.length !== 4 || p.some(isNaN)) return;
      const bounds = L.latLngBounds([p[1], p[0]], [p[3], p[2]]);
      drawnItems.clearLayers();
      drawnItems.addLayer(L.rectangle(bounds, { color: '#10b981', weight: 2, fillOpacity: 0.12 }));
      map.fitBounds(bounds, { padding: [40, 40] });
      updateFootprint(bounds);
    }

    const initRect = L.rectangle([[18.45, 73.75], [18.55, 73.85]], { color: '#10b981', weight: 2, fillOpacity: 0.12 });
    drawnItems.addLayer(initRect);

    map.on(L.Draw.Event.CREATED, e => {
      drawnItems.clearLayers();
      drawnItems.addLayer(e.layer);
      setBboxFromBounds(e.layer.getBounds());
    });
    map.on(L.Draw.Event.EDITED, () => drawnItems.eachLayer(l => setBboxFromBounds(l.getBounds())));
    map.on('mousemove', e => {
      document.getElementById('curLat').textContent = e.latlng.lat.toFixed(4);
      document.getElementById('curLon').textContent = e.latlng.lng.toFixed(4);
    });
    map.on('zoomend', () => {
      document.getElementById('curZoom').textContent = map.getZoom();
    });

    async function searchPlace() {
      const q = document.getElementById('placeQuery').value.trim();
      if (!q) return;
      const r = await fetch(`https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(q)}`);
      const items = await r.json();
      if (items.length > 0) {
        const lat = parseFloat(items[0].lat), lon = parseFloat(items[0].lon);
        map.setView([lat, lon], 13);
      }
    }

    function selectModel(m, el) {
      selectedModel = m;
      document.querySelectorAll('.model-card').forEach(c => c.classList.remove('active'));
      el.classList.add('active');
    }

    // Interactive Before/After Swipe Slider
    (function initSlider() {
      const wrap = document.getElementById('compareWrap');
      const after = document.getElementById('imgAfter');
      const div = document.getElementById('compareDiv');
      const handle = document.getElementById('compareHandle');
      let dragging = false;
      function move(clientX) {
        const rect = wrap.getBoundingClientRect();
        const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
        after.style.clipPath = `inset(0 0 0 ${pct}%)`;
        div.style.left = pct + '%';
        handle.style.left = pct + '%';
      }
      wrap.addEventListener('mousedown', e => { dragging = true; move(e.clientX); });
      window.addEventListener('mouseup', () => dragging = false);
      window.addEventListener('mousemove', e => { if (dragging) move(e.clientX); });
      wrap.addEventListener('touchmove', e => { if (e.touches[0]) move(e.touches[0].clientX); }, { passive: true });
    })();

    function getRequestPayload() {
      const bbox = document.getElementById('bboxInput').value.split(',').map(s => parseFloat(s.trim()));
      if (bbox.length !== 4 || bbox.some(isNaN)) {
        return null;
      }
      return {
        bbox: bbox,
        date_range: document.getElementById('startDate').value + '/' + document.getElementById('endDate').value,
        max_gap_days: parseInt(document.getElementById('maxGap').value, 10),
        min_cloud_pct: parseFloat(document.getElementById('minCloud').value),
        model: selectedModel,
        grid_size: parseInt(document.getElementById('gridSize').value, 10),
      };
    }

    async function previewPair() {
      const prevBtn = document.getElementById('previewBtn');
      const runBtn = document.getElementById('runBtn');
      const status = document.getElementById('status');
      const previewBox = document.getElementById('previewBox');
      const payload = getRequestPayload();
      if (!payload) {
        status.className = 'status-line error';
        status.textContent = 'Invalid bounding box. Expected: min_lon, min_lat, max_lon, max_lat';
        return;
      }
      prevBtn.disabled = true;
      runBtn.disabled = true;
      status.className = 'status-line';
      status.textContent = 'Fetching live Cloudy Sentinel-2 + Sentinel-1 SAR preview...';

      try {
        const resp = await fetch('/api/preview', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (!resp.ok || data.error) {
          status.className = 'status-line error';
          status.textContent = data.error || resp.statusText;
        } else {
          status.textContent = `Preview ready — S1 & S2 matched within ${data.time_gap_hours.toFixed(1)} hrs. Click Generate Cloud-Free to reconstruct.`;
          document.getElementById('previewTelemetry').innerHTML =
            `<div class="t-item">S2 Cloudy<b>${data.s2_datetime.slice(0, 16).replace('T', ' ')}</b></div>` +
            `<div class="t-item">S1 SAR<b>${data.s1_datetime.slice(0, 16).replace('T', ' ')}</b></div>` +
            `<div class="t-item">S2 Cloud Cover<b>${Number(data.cloud_pct).toFixed(1)}%</b></div>` +
            `<div class="t-item">Time Gap (Δt)<b>${data.time_gap_hours.toFixed(1)} hrs</b></div>`;
          document.getElementById('prevCloudy').src = 'data:image/png;base64,' + data.cloudy_b64;
          document.getElementById('prevSar').src = 'data:image/png;base64,' + data.sar_b64;
          previewBox.style.display = 'block';
        }
      } catch (err) {
        status.className = 'status-line error';
        status.textContent = 'Preview failed: ' + err;
      } finally {
        prevBtn.disabled = false;
        runBtn.disabled = false;
      }
    }

    async function runPipeline() {
      const prevBtn = document.getElementById('previewBtn');
      const btn = document.getElementById('runBtn');
      const status = document.getElementById('status');
      const results = document.getElementById('results');
      const payload = getRequestPayload();
      if (!payload) {
        status.className = 'status-line error';
        status.textContent = 'Invalid bounding box. Expected: min_lon, min_lat, max_lon, max_lat';
        return;
      }
      prevBtn.disabled = true;
      btn.disabled = true;
      results.style.display = 'none';
      status.className = 'status-line';
      status.textContent = 'Querying Planetary Computer STAC for Sentinel-2 + Sentinel-1 pair and running inference...';

      try {
        const resp = await fetch('/api/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (!resp.ok || data.error) {
          status.className = 'status-line error';
          status.textContent = data.error || resp.statusText;
        } else {
          status.textContent = `Complete — matched S1 & S2 within ${data.time_gap_hours.toFixed(1)} hrs.`;
          document.getElementById('telemetry').innerHTML =
            `<div class="t-item">S2 Cloudy<b>${data.s2_datetime.slice(0, 16).replace('T', ' ')}</b></div>` +
            `<div class="t-item">S1 SAR<b>${data.s1_datetime.slice(0, 16).replace('T', ' ')}</b></div>` +
            `<div class="t-item">S2 Cloud Cover<b>${Number(data.cloud_pct).toFixed(1)}%</b></div>` +
            `<div class="t-item">Time Gap (Δt)<b>${data.time_gap_hours.toFixed(1)} hrs</b></div>`;
          document.getElementById('imgBefore').src = 'data:image/png;base64,' + data.cloudy_b64;
          const enhance = document.getElementById('enhancePreview');
          const original = data.pred_b64;
          const enhanced = data.enhanced_b64;
          enhance.onchange = () => {
            document.getElementById('imgAfter').src = 'data:image/png;base64,' + (enhance.checked ? enhanced : original);
            document.getElementById('previewLabel').textContent = enhance.checked ? 'ENHANCED RGB' : 'RECONSTRUCTION';
          };
          enhance.onchange();
          document.getElementById('stripImg').src = 'data:image/png;base64,' + data.image_b64;
          document.getElementById('downloadTif').href = '/api/download?file=' + encodeURIComponent(data.tif_name);
          results.style.display = 'block';
        }
      } catch (err) {
        status.className = 'status-line error';
        status.textContent = 'Request failed: ' + err;
      } finally {
        prevBtn.disabled = false;
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


def _arr_to_png_b64(arr: np.ndarray) -> str:
    rgb = np.clip(arr[[3, 2, 1]].transpose(1, 2, 0) * 3.0 * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _sar_to_png_b64(s1: np.ndarray) -> str:
    vv = np.clip(s1[0] * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(vv, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


_FETCH_CACHE: Dict[str, Dict] = {}


def _get_or_fetch_pair(body: Dict):
    bbox = [float(x) for x in body["bbox"]]
    date_range = str(body["date_range"])
    max_gap_days = int(body.get("max_gap_days", 12))
    min_cloud_pct = float(body.get("min_cloud_pct", 20.0))
    grid_size = int(body.get("grid_size", 512))

    cache_key = json.dumps(
        {
            "bbox": [round(x, 4) for x in bbox],
            "date_range": date_range,
            "max_gap_days": max_gap_days,
            "min_cloud_pct": min_cloud_pct,
            "grid_size": grid_size,
        },
        sort_keys=True,
    )
    if cache_key in _FETCH_CACHE:
        cached = _FETCH_CACHE[cache_key]
        return cached["pair"], cached["aligned"]

    pair = search_time_matched_pair(
        bbox=bbox,
        date_range=date_range,
        min_cloud_pct=min_cloud_pct,
        max_time_gap_days=max_gap_days,
    )
    aligned = fetch_aligned_pair(pair, bbox=bbox, grid_size=(grid_size, grid_size))
    _FETCH_CACHE.clear()
    _FETCH_CACHE[cache_key] = {"pair": pair, "aligned": aligned}
    return pair, aligned


def _find_checkpoint(model_name: str) -> str:
    candidates = [
        BENCH_DIR / "outputs_top2" / "saved_models" / f"{model_name}_bundle.pt",
        BENCH_DIR / "outputs_top2" / f"{model_name}_best.pt",
        BENCH_DIR / "outputs" / f"{model_name}_best.pt",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(f"No checkpoint found for '{model_name}' in outputs_top2/ or outputs/")


class MapAppHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: Dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/download":
            qs = parse_qs(parsed.query)
            fname = os.path.basename(qs.get("file", [""])[0])
            fpath = OUT_DIR / fname
            if not fname or not fpath.is_file():
                self._send_json(404, {"error": "File not found"})
                return
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/tiff")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        raw = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        if self.path not in ("/api/preview", "/api/run"):
            self._send_json(404, {"error": "Unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            pair, aligned = _get_or_fetch_pair(body)

            if self.path == "/api/preview":
                self._send_json(
                    200,
                    {
                        "s2_datetime": pair["s2_cloudy"].properties["datetime"],
                        "s1_datetime": pair["s1"].properties["datetime"],
                        "cloud_pct": pair["s2_cloudy"].properties.get("eo:cloud_cover", 0),
                        "time_gap_hours": pair["time_gap_hours"],
                        "cloudy_b64": _arr_to_png_b64(aligned["s2_cloudy"]),
                        "sar_b64": _sar_to_png_b64(aligned["s1"]),
                    },
                )
                return

            model_name = str(body.get("model", "dsen2_cr"))
            ckpt = _find_checkpoint(model_name)
            model, resolved_name, device = load_trained_model(ckpt, model_name=model_name)
            pred = run_tiled_inference(model, aligned["s2_cloudy"], aligned["s1"], device=device)
            tif_path, png_path = save_outputs(str(OUT_DIR), resolved_name, aligned, pred)

            with open(png_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("ascii")
            enhanced_path = OUT_DIR / f"live_{resolved_name}_enhanced.png"
            enhanced_b64 = base64.b64encode(enhanced_path.read_bytes()).decode("ascii")

            self._send_json(
                200,
                {
                    "s2_datetime": pair["s2_cloudy"].properties["datetime"],
                    "s1_datetime": pair["s1"].properties["datetime"],
                    "cloud_pct": pair["s2_cloudy"].properties.get("eo:cloud_cover", 0),
                    "time_gap_hours": pair["time_gap_hours"],
                    "tif_name": os.path.basename(tif_path),
                    "cloudy_b64": _arr_to_png_b64(aligned["s2_cloudy"]),
                    "pred_b64": _arr_to_png_b64(pred),
                    "enhanced_b64": enhanced_b64,
                    "image_b64": img_b64,
                },
            )
        except Exception as exc:
            traceback.print_exc()
            self._send_json(500, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="Interactive Satellite Map Cloud-Removal Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), MapAppHandler)
    print(f"Live Satellite Map App running at: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
