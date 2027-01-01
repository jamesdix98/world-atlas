import { AtlasTerrainDetail } from "./atlas-terrain-detail.js";
import { AtlasClock } from "./atlas-clock.js";

const MODULE_ID = "world-atlas";
const ASSET_ROOT = `modules/${MODULE_ID}/src`;
const TILE_SIZE = 256;
const MAX_RASTER_ZOOM = 6;

// Automatic planetary time cycle
const AUTO_TIME_SECONDS = 45;

const SHADOW_FRAME_MINUTES = 15;
const SHADOW_FRAME_COUNT = 96;
const SHADOW_TILE_LAYER = "shadows_15m";
const SHADOW_LOOKAHEAD = 3;
const SHADOW_STRENGTH = 0.92;
const SHADOW_GPU_BLEND = true;

const VECTOR_SMOOTH_PASSES = 2;

const WORLD_ATLAS_WRAP_X = true;
const WORLD_ATLAS_SCENE = "World";

const SAILING_SPEED_KNOTS = 5;

function shadowFrameLabel(index) {
  const minute =
    ((index % SHADOW_FRAME_COUNT + SHADOW_FRAME_COUNT)
    % SHADOW_FRAME_COUNT) * SHADOW_FRAME_MINUTES;

  return String(Math.floor(minute / 60)).padStart(2, "0") +
    String(minute % 60).padStart(2, "0");
}

// =====================================================
// WORLD ATLAS — GEOGRAPHIC RULER
// =====================================================

const atlasGeoRuler = (() => {

  const SAILING_SPEED_KNOTS = 5;
  const GOLD = "#efc27b";

  let view = null;
  let overlay = null;
  let panel = null;
  let totalLabel = null;
  let routeButton = null;

  let points = [];
  let previewPoint = null;
  let finished = false;
  let routeMode = false;

  let press = null;
  let frame = null;

  function getWorldPoint(event) {
    const rect = view.getBoundingClientRect();
    const screen = canvas.app.renderer.screen;

    return canvas.stage.toLocal(new PIXI.Point(
      (event.clientX - rect.left) * screen.width / rect.width,
      (event.clientY - rect.top) * screen.height / rect.height
    ));
  }

  function getScreenPoint(point) {
    const rect = view.getBoundingClientRect();
    const screen = canvas.app.renderer.screen;

    const p = canvas.stage.toGlobal(
      new PIXI.Point(point.x, point.y)
    );

    return {
      x: rect.left + p.x * rect.width / screen.width,
      y: rect.top + p.y * rect.height / screen.height
    };
  }

  // Follow the shortest horizontal route across the seam.
  function unwrapPoint(point, previous) {
    if (!previous) {
      return { x: point.x, y: point.y };
    }

    const width = canvas.scene.dimensions.width;

    const dx =
      (((point.x - previous.x + width / 2) % width
      + width) % width) - width / 2;

    return {
      x: previous.x + dx,
      y: point.y
    };
  }

  function makeSVG(tag, attrs, content = "") {
    const element = document.createElementNS(
      "http://www.w3.org/2000/svg", tag
    );

    for (const [key, value] of Object.entries(attrs)) {
      element.setAttribute(key, value);
    }

    if (content) element.textContent = content;

    return element;
  }

  function draw() {
    if (!overlay || !canvas.ready) return;

    overlay.replaceChildren();

    if (!points.length) {
      overlay.style.display = "none";
      totalLabel.textContent = "Tap a starting location";
      return;
    }

    overlay.style.display = "block";

    const route = [...points];

    if (previewPoint) {
      route.push(
        unwrapPoint(previewPoint, points.at(-1))
      );
    }

    const worldWidth = canvas.scene.dimensions.width;
    const screen = canvas.app.renderer.screen;

    const centre = canvas.stage.toLocal(new PIXI.Point(
      screen.width / 2,
      screen.height / 2
    ));

    const feetPerPixel =
      canvas.scene.grid.distance / canvas.grid.size;

    const fragment = document.createDocumentFragment();

    let totalFeet = 0;

    function drawWrappedCopies(x, callback) {
      const nearest = Math.round(
        (centre.x - x) / worldWidth
      );

      for (let offset = -1; offset <= 1; offset++) {
        callback((nearest + offset) * worldWidth);
      }
    }

    // Draw each route segment.
    for (let i = 1; i < route.length; i++) {
      const a = route[i - 1];
      const b = route[i];

      const legFeet =
        Math.hypot(b.x - a.x, b.y - a.y)
        * feetPerPixel;

      const legNM = legFeet * 0.3048 / 1852;

      totalFeet += legFeet;

      const isPreview =
        previewPoint && i === route.length - 1;

      drawWrappedCopies((a.x + b.x) / 2, shift => {

        const p1 = getScreenPoint({
          x: a.x + shift,
          y: a.y
        });

        const p2 = getScreenPoint({
          x: b.x + shift,
          y: b.y
        });

        // Skip off-screen segments.
        if (
          Math.max(p1.x, p2.x) < 0 ||
          Math.min(p1.x, p2.x) > window.innerWidth ||
          Math.max(p1.y, p2.y) < 0 ||
          Math.min(p1.y, p2.y) > window.innerHeight
        ) return;

        fragment.appendChild(makeSVG("line", {
          x1: p1.x,
          y1: p1.y,
          x2: p2.x,
          y2: p2.y,
          stroke: GOLD,
          "stroke-width": 2.5,
          "stroke-dasharray": "7 5",
          opacity: isPreview ? 0.5 : 1
        }));

        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2 - 14;

        const screenLength = Math.hypot(
          p2.x - p1.x,
          p2.y - p1.y
        );

        // Avoid overlapping labels on short legs.
        if (
          screenLength > 90 &&
          mx > 25 &&
          mx < window.innerWidth - 25 &&
          my > 20 &&
          my < window.innerHeight - 20
        ) {
          fragment.appendChild(makeSVG("text", {
            x: mx,
            y: my,
            fill: GOLD,
            stroke: "#171717",
            "stroke-width": 4,
            "paint-order": "stroke",
            "text-anchor": "middle",
            "font-size": 15,
            "font-weight": "bold"
          }, `${legNM.toFixed(2)} nm`));
        }
      });
    }

    // Draw confirmed waypoints.
    points.forEach((point, index) => {

      drawWrappedCopies(point.x, shift => {

        const p = getScreenPoint({
          x: point.x + shift,
          y: point.y
        });

        if (
          p.x < -20 ||
          p.x > window.innerWidth + 20 ||
          p.y < -20 ||
          p.y > window.innerHeight + 20
        ) return;

        fragment.appendChild(makeSVG("circle", {
          cx: p.x,
          cy: p.y,
          r: index === 0 ? 6 : 5,
          fill: GOLD,
          stroke: "#38291a",
          "stroke-width": 1.5
        }));
      });
    });

    overlay.appendChild(fragment);

    const miles = totalFeet / 5280;
    const km = totalFeet * 0.3048 / 1000;
    const nauticalMiles = km / 1.852;

    const travelHours =
      nauticalMiles / SAILING_SPEED_KNOTS;

    const minutes = Math.round(travelHours * 60);
    const days = Math.floor(minutes / 1440);
    const hours = Math.floor((minutes % 1440) / 60);
    const mins = minutes % 60;

    totalLabel.textContent =
      `${previewPoint ? "Preview" : "Route"}: ` +
      `${nauticalMiles.toFixed(2)} nm | ` +
      `${miles.toFixed(2)} mi | ` +
      `${km.toFixed(2)} km · ` +
      `${days}d ${hours}h ${mins}m ` +
      `@ ${SAILING_SPEED_KNOTS} kn`;
  }

  function scheduleDraw() {
    if (!overlay || frame !== null) return;

    frame = requestAnimationFrame(() => {
      frame = null;
      draw();
    });
  }

  function clear() {
    points = [];
    previewPoint = null;
    finished = false;
    press = null;

    scheduleDraw();
  }

  function pointerDown(event) {

    if (!event.isPrimary) {
      press = null;
      return;
    }

    if (event.button !== 0) return;

    press = {
      id: event.pointerId,
      x: event.clientX,
      y: event.clientY,
      zoom: canvas.stage.scale.x,
      extend: event.ctrlKey || event.metaKey
    };
  }

  function pointerUp(event) {
    if (!press || press.id !== event.pointerId) return;

    const moved = Math.hypot(
      event.clientX - press.x,
      event.clientY - press.y
    );

    const zoomChanged =
      press.zoom !== canvas.stage.scale.x;

    const extend =
      routeMode ||
      press.extend ||
      event.ctrlKey ||
      event.metaKey;

    press = null;

    // Do not mistake panning or zooming for a waypoint.
    if (moved > 12 || zoomChanged) return;

    const point = getWorldPoint(event);

    if (!points.length || (finished && !extend)) {
      points = [];
    }

    points.push(
      unwrapPoint(point, points.at(-1))
    );

    previewPoint = null;

    finished = points.length > 1 && !extend;

    scheduleDraw();
  }

  function pointerMove(event) {

    if (press && press.id === event.pointerId) {
      if (Math.hypot(
        event.clientX - press.x,
        event.clientY - press.y
      ) > 12) {
        press = null;
      }
    }

    if (event.pointerType !== "mouse") return;
    if (event.buttons !== 0) return;
    if (!points.length) return;

    if (
      finished &&
      !routeMode &&
      !event.ctrlKey &&
      !event.metaKey
    ) {
      previewPoint = null;
    } else {
      previewPoint = getWorldPoint(event);
    }

    scheduleDraw();
  }

  function pointerCancel() {
    press = null;
  }

  function keyDown(event) {

    if (event.key !== "Escape") return;
    if (!points.length) return;

    // Do not interfere with chat or text editing.
    if (
      event.target?.isContentEditable ||
      /^(INPUT|TEXTAREA|SELECT)$/.test(
        event.target?.tagName || ""
      )
    ) return;

    event.preventDefault();
    event.stopImmediatePropagation();

    clear();
  }

  function enable() {

    if (view) return;
    if (canvas.scene?.name !== WORLD_ATLAS_SCENE) return;

    const units = String(
      canvas.scene.grid.units
    ).toLowerCase().trim();

    if (!["ft", "feet", "foot"].includes(units)) {
      ui.notifications.warn(
        "World Atlas ruler requires a feet-based grid."
      );
      return;
    }

    view = canvas.app.view;

    overlay = document.createElementNS(
      "http://www.w3.org/2000/svg", "svg"
    );

    Object.assign(overlay.style, {
      position: "fixed",
      inset: "0",
      width: "100%",
      height: "100%",
      pointerEvents: "none",
      zIndex: "1000",
      display: "none"
    });

    document.body.appendChild(overlay);

    // Navigation panel, including touch controls.
    panel = document.createElement("div");

    Object.assign(panel.style, {
      position: "fixed",
      top: "85px",
      left: "50%",
      transform: "translateX(-50%)",
      zIndex: "1001",
      padding: "10px 16px",
      background: "rgba(22, 20, 24, 0.92)",
      color: GOLD,
      border: "1px solid #8e7044",
      borderRadius: "7px",
      textAlign: "center",
      fontSize: "14px",
      boxShadow: "0 3px 16px #0006"
    });

    panel.innerHTML = `
      <div data-atlas-total>
        Tap a starting location
      </div>

      <div style="
        display:flex;
        justify-content:center;
        gap:8px;
        margin-top:7px;
      ">
        <button type="button" data-atlas-route>
          Waypoints: Off
        </button>

        <button type="button" data-atlas-clear>
          Clear
        </button>
      </div>
    `;

    document.body.appendChild(panel);

    totalLabel = panel.querySelector("[data-atlas-total]");
    routeButton = panel.querySelector("[data-atlas-route]");

    routeButton.addEventListener("click", () => {
      routeMode = !routeMode;

      finished = !routeMode && points.length > 1;
      previewPoint = null;

      routeButton.textContent =
        `Waypoints: ${routeMode ? "On" : "Off"}`;

      routeButton.style.background =
        routeMode ? "#8e7044" : "";

      scheduleDraw();
    });

    panel.querySelector("[data-atlas-clear]")
      .addEventListener("click", clear);

    view.addEventListener("pointerdown", pointerDown, true);
    view.addEventListener("pointerup", pointerUp, true);
    view.addEventListener("pointermove", pointerMove, true);
    view.addEventListener("pointercancel", pointerCancel, true);

    window.addEventListener("keydown", keyDown, true);
  }

  function disable() {

    if (view) {
      view.removeEventListener("pointerdown", pointerDown, true);
      view.removeEventListener("pointerup", pointerUp, true);
      view.removeEventListener("pointermove", pointerMove, true);
      view.removeEventListener("pointercancel", pointerCancel, true);
    }

    window.removeEventListener("keydown", keyDown, true);

    if (frame !== null) {
      cancelAnimationFrame(frame);
    }

    overlay?.remove();
    panel?.remove();

    view = null;
    overlay = null;
    panel = null;
    totalLabel = null;
    routeButton = null;

    points = [];
    previewPoint = null;
    finished = false;
    routeMode = false;
    press = null;
    frame = null;
  }

  return {
    enable,
    disable,
    scheduleDraw,
    clear
  };

})();

// Update the measurement when panning or zooming

Hooks.on("canvasPan", () => {
  atlasGeoRuler.scheduleDraw();
});

Hooks.on("canvasTearDown", () => {
  atlasGeoRuler.disable();
});


// =====================================================
// ADD RULER TO THE NATIVE FOUNDRY TOOLBAR
// =====================================================

Hooks.on("getSceneControlButtons", controls => {

  const tools = controls.tokens?.tools;

  if (!tools) return;

  const originalRuler =
      tools.ruler ||
      tools.measure ||
      Object.values(tools).find(tool =>
          /ruler|measure/i.test(
              `${tool.name} ${tool.icon}`
          )
      );

  const order = Number.isFinite(originalRuler?.order)
      ? originalRuler.order + 1
      : Math.max(
          0,
          ...Object.values(tools).map(
              tool => Number(tool.order) || 0
          )
      ) + 1;

  // Make room immediately after the original ruler.
  for (const tool of Object.values(tools)) {
      if (tool.order >= order) {
          tool.order += 1;
      }
  }

  tools.worldAtlasRuler = {

      name: "worldAtlasRuler",

      title: "World Atlas — Geographic Ruler",

      icon: "fa-solid fa-globe",

      order,

      visible: !canvas.scene ||
          canvas.scene.name === WORLD_ATLAS_SCENE,

      control: false,
      interaction: false,
      creation: false,

      onChange: (event, active) => {

          if (active) {
              atlasGeoRuler.enable();
          } else {
              atlasGeoRuler.disable();
          }
      }
  };
});

function installAtlasRulerUnits() {

  const BaseRuler = CONFIG.Canvas.rulerClass;

  if (!BaseRuler?.prototype?._getWaypointLabelContext) {
      console.warn("World Atlas: Ruler API unavailable");
      return;
  }

  CONFIG.Canvas.rulerClass = class extends BaseRuler {

      _getWaypointLabelContext(waypoint, state) {

          const context =
              super._getWaypointLabelContext(
                  waypoint,
                  state
              );

          // Only modify the World scene
          if (canvas.scene?.name !== WORLD_ATLAS_SCENE) {
              return context;
          }

          if (context?.distance?.total == null) {
              return context;
          }

          const units = String(
              canvas.scene.grid.units
          ).toLowerCase().trim();

          if (!["ft", "feet", "foot"].includes(units)) {
              return context;
          }

          const feet = Number(
              waypoint.measurement?.distance
          );

          // Retain normal Foundry labels below one mile
          if (!Number.isFinite(feet) || feet < 5280) {
              return context;
          }

          const miles = (feet / 5280).toLocaleString(
              "en-GB",
              {
                  minimumFractionDigits: 2,
                  maximumFractionDigits: 2
              }
          );

          // Modify the label only, not the measurement
          return {
              ...context,
              distance: {
                  ...context.distance,
                  total: `${miles} mi · ${context.distance.total}`
              }
          };
      }
  };
}

//Hooks.once("setup", installAtlasRulerUnits);

class WorldAtlasEngine {
  constructor() {
    this.vectors = null;
    this.elevGrid = null;
    this.elevMeta = null;
    this.windField = null;
    this.tileCache = new Map();
    this.shadowTextureCache = new Map();

    this.rootContainer = null;
    this.tileContainer = null;
    this.vectorContainer = null;
    this.waterContainer = null;
    this.biolumContainer = null;
    this.hillshadeOverlay = null;
    this.normalHillshade = null;
    this.shadowContainer = null;
    this.mistContainer = null;
    this.mistContainerB = null;
    this.sceneFlareOverlay = null;
    this.smokeContainer = null;
    this.smokeParticles = [];
    this.skyContainer = null;
    this.highClouds = [];
    this.birdFlocks = [];
    this.solarFilter = null;
    this.clock = new AtlasClock(AUTO_TIME_SECONDS);

    this.state = {
      showMist: true,
      showSmoke: true,
      showShadows: true,
      simulatedHour: 6.0,
      autoTime: true,
      driftTime: 0,
      showSlope: false,
    };
  }

  async loadData() {
    const [vecRes, metaRes, binRes, windRes] = await Promise.all([
      fetch(`${ASSET_ROOT}/world_vectors.json`),
      fetch(`${ASSET_ROOT}/elevation_meta.json`),
      fetch(`${ASSET_ROOT}/elevation_grid.bin`),
      fetch(`${ASSET_ROOT}/wind_field.json`)
    ]);

    this.vectors = await vecRes.json();
    this.elevMeta = await metaRes.json();
    const buf = await binRes.arrayBuffer();
    this.elevGrid = new Int16Array(buf);
    this.windField = await windRes.json();
  }

  getElevationAt(sceneX, sceneY, raw = false) {
    if (!this.elevGrid || !this.elevMeta || !canvas.scene) {
      return raw ? NaN : 0;
    }

    const { width, height } = canvas.scene.dimensions;

    const nx = atlasWrapX()
      ? atlasMod(sceneX / width, 1)
      : sceneX / width;

    const ny = sceneY / height;

    const {
      cols, rows,
      x_off, y_off,
      norm_w, norm_h
    } = this.elevMeta;

    const gx = ((nx - x_off) / norm_w) * (cols - 1);
    const gy = ((ny - y_off) / norm_h) * (rows - 1);

    if (
      gx < 0 || gx > cols - 1 ||
      gy < 0 || gy > rows - 1
    ) {
      return raw ? NaN : -10000;
    }

    const x0 = Math.min(cols - 2, Math.floor(gx));
    const y0 = Math.min(rows - 2, Math.floor(gy));

    const fx = gx - x0;
    const fy = gy - y0;

    const i = y0 * cols + x0;

    const h =
      this.elevGrid[i] * (1-fx) * (1-fy) +
      this.elevGrid[i+1] * fx * (1-fy) +
      this.elevGrid[i+cols] * (1-fx) * fy +
      this.elevGrid[i+cols+1] * fx * fy;

    return raw ? h : Math.round(h / 5) * 5;
  }

  getTerrainSlopeAt(sceneX, sceneY) {
    if (!this.elevMeta || !this.elevGrid || !canvas.scene) {
      return null;
    }

    const { width, height } = canvas.scene.dimensions;

    const {
      cols, rows,
      x_off, y_off,
      norm_w, norm_h
    } = this.elevMeta;

    const feetPerPx =
      canvas.scene.grid.distance / canvas.grid.size;

    const x = atlasWrapX()
      ? atlasMod(sceneX, width)
      : sceneX;

    const y = sceneY;

    const h = this.getElevationAt(x, y, true);

    if (!Number.isFinite(h) || h < 0) return null;

    // Sample relative to the actual elevation resolution.
    const dx = width * norm_w / (cols - 1) * 0.5;
    const dy = height * norm_h / (rows - 1) * 0.5;

    const sample = (a, b) => {
      if (
        a < x_off * width ||
        a >= (x_off + norm_w) * width ||
        b < y_off * height ||
        b > (y_off + norm_h) * height
      ) {
        return NaN;
      }

      const v = this.getElevationAt(a, b, true);

      // Avoid treating ocean depth as a hillside.
      return v >= 0 ? v : NaN;
    };

    const derivative = (a, b, d) => {
      if (Number.isFinite(a) && Number.isFinite(b)) {
        return (b - a) / (2 * d * feetPerPx);
      }

      if (Number.isFinite(b)) {
        return (b - h) / (d * feetPerPx);
      }

      if (Number.isFinite(a)) {
        return (h - a) / (d * feetPerPx);
      }

      return NaN;
    };

    const west = sample(x - dx, y);
    const east = sample(x + dx, y);
    const north = sample(x, y - dy);
    const south = sample(x, y + dy);

    const sx = derivative(west, east, dx);
    const sy = derivative(north, south, dy);

    // Positive values represent convex ridges.
    // Negative values represent concave valleys.
    let ridge = 0;

    if ([west, east, north, south].every(Number.isFinite)) {
      const surrounding =
        (west + east + north + south) / 4;

      ridge = Math.tanh(
        (h - surrounding) / 45
      );
    }

    if (!Number.isFinite(sx) || !Number.isFinite(sy)) {
      return null;
    }

    const grade = 100 * Math.hypot(sx, sy);

    return {
      elevation: h,
      sx,
      sy,
      ridge,
      grade,
      degrees: Math.atan(grade / 100) * 180 / Math.PI
    };
  }

  hash2D(x, y) {
    const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
    return s - Math.floor(s);
  }

  createToxicCloudTexture() {
    const size = 512;
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d");

    const puffs = [
      { x: 256, y: 256, r: 180, a: 0.55 },
      { x: 198, y: 236, r: 145, a: 0.42 },
      { x: 312, y: 268, r: 150, a: 0.42 },
      { x: 236, y: 208, r: 130, a: 0.32 },
      { x: 280, y: 302, r: 135, a: 0.32 }
    ];

    ctx.filter = "blur(10px)";
    for (const p of puffs) {
      const g = ctx.createRadialGradient(p.x, p.y, 14, p.x, p.y, p.r);
      g.addColorStop(0.0, `rgba(4, 5, 7, ${p.a})`);
      g.addColorStop(0.55, `rgba(12, 13, 15, ${p.a * 0.80})`);
      g.addColorStop(1.0, "rgba(8, 9, 11, 0.0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.filter = "none";
    return PIXI.Texture.from(c);
  }
  
  createTerminatorShadowTexture() {
    const c = document.createElement("canvas");
    c.width = 512;
    c.height = 512;

    const ctx = c.getContext("2d");

    const g = ctx.createRadialGradient(
        256, 256, 0,
        256, 256, 256
    );

    g.addColorStop(
        0.0, "rgba(90, 99, 137, 1.0)"
    );

    g.addColorStop(
        0.22, "rgba(100, 109, 148, 1.0)"
    );

    g.addColorStop(
        0.45, "rgba(143, 153, 185, 1.0)"
    );

    g.addColorStop(
        0.67, "rgba(202, 210, 232, 1.0)"
    );

    g.addColorStop(
        0.85, "rgba(239, 243, 251, 1.0)"
    );

    g.addColorStop(
        1.0, "rgba(255, 255, 255, 1.0)"
    );

    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 512, 512);

    return PIXI.Texture.from(c);
  }

  createHighCloudTexture() {
    const size = 512;
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d");

    const puffs = [
      { x: 256, y: 256, r: 170, a: 0.06 },
      { x: 195, y: 250, r: 130, a: 0.045 },
      { x: 315, y: 262, r: 135, a: 0.045 }
    ];

    ctx.filter = "blur(18px)";
    for (const p of puffs) {
      const g = ctx.createRadialGradient(p.x, p.y, 12, p.x, p.y, p.r);
      g.addColorStop(0.0, `rgba(255, 246, 228, ${p.a})`);
      g.addColorStop(0.6, `rgba(245, 234, 214, ${p.a * 0.45})`);
      g.addColorStop(1.0, "rgba(245, 234, 214, 0.0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.filter = "none";
    return PIXI.Texture.from(c);
  }

  createSunSweepTexture() {
    const c = document.createElement("canvas");
    c.width = 512;
    c.height = 512;
    const ctx = c.getContext("2d");

    const g = ctx.createRadialGradient(256, 256, 4, 256, 256, 250);
    g.addColorStop(0.0, "rgba(255, 246, 205, 0.95)");
    g.addColorStop(0.22, "rgba(255, 206, 120, 0.62)");
    g.addColorStop(0.55, "rgba(248, 158, 72, 0.24)");
    g.addColorStop(1.0, "rgba(245, 140, 65, 0.0)");

    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 512, 512);
    return PIXI.Texture.from(c);
  }

  createBirdTexture() {
    const size = 64;
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d");

    ctx.strokeStyle = "rgba(250, 242, 225, 0.85)";
    ctx.lineWidth = 2.4;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(10, 36);
    ctx.quadraticCurveTo(22, 22, 32, 32);
    ctx.quadraticCurveTo(42, 22, 54, 36);
    ctx.stroke();
    return PIXI.Texture.from(c);
  }

  sampleWindAt(normX, normY) {
    if (!this.windField?.vx || !this.windField?.vy) return { vx: 0.6, vy: -0.35 };
    const rows = this.windField.vx.length;
    const cols = this.windField.vx[0].length;
    const gx = Math.max(0, Math.min(cols - 1, Math.floor((((normX % 1) + 1) % 1) * (cols - 1))));
    const gy = Math.max(0, Math.min(rows - 1, Math.floor(Math.max(0, Math.min(0.999, normY)) * (rows - 1))));
    return { vx: this.windField.vx[gy][gx], vy: this.windField.vy[gy][gx] };
  }

  updateGridVisibility() {
      const mesh = canvas.interface?.grid?.mesh;

      if (!mesh || !canvas.scene) return;

      const zoom = canvas.stage.scale.x;
      const gridSize = canvas.grid.size;
      const screenSize = gridSize * zoom;

      const fadeStart = 15;
      const fadeEnd = 40;

      let fade = Math.max(
          0,
          Math.min(
              1,
              (screenSize - fadeStart) /
              (fadeEnd - fadeStart)
          )
      );

      // Smoothstep interpolation
      fade = fade * fade * (3 - 2 * fade);

      const baseAlpha = canvas.scene.grid.alpha ?? 0.3;

      mesh.alpha = baseAlpha * fade;
  }

  mountToCanvas() {

    this.terrainDetail?.destroy();

    if (this.rootContainer) {
      for (const tile of this._shadowTiles || []) {
        const shader = tile.mesh?.shader;
    
        if (tile.mesh) {
          tile.mesh.destroy();
          shader?.destroy?.();
        }
      }
    
      this._shadowTiles = [];
    
      this.rootContainer.destroy({ children: true });
    }

    this._rasterTileKey = null;

    this.rootContainer = new PIXI.Container();
    this.rootContainer.name = "WorldAtlasRoot";

    this.tileContainer = new PIXI.Container();
    this.vectorContainer = new PIXI.Container();

    this.terrainDetail = new AtlasTerrainDetail(this);

    this.waterContainer = new PIXI.Container();
    this.waterContainer.blendMode = PIXI.BLEND_MODES.SCREEN;

    this.biolumContainer = new PIXI.Container();
    this.biolumContainer.blendMode = PIXI.BLEND_MODES.ADD;

    this.waterContainer.renderable = false;
    this.biolumContainer.renderable = false;

    this.hillshadeOverlay = new PIXI.Container();
    this.hillshadeOverlay.blendMode = PIXI.BLEND_MODES.HARD_LIGHT;

    const normTex = PIXI.Texture.from(`${ASSET_ROOT}/world_hillshade_gray.png`);
    normTex.baseTexture.scaleMode = PIXI.SCALE_MODES.LINEAR;
    this.normalHillshade = new PIXI.Sprite(normTex);
    this.normalHillshade.blendMode = PIXI.BLEND_MODES.MULTIPLY;

    this.shadowContainer = new PIXI.Container();
    this.mistContainer = new PIXI.Container();
    this.mistContainerB = new PIXI.Container();

    this.smokeContainer = new PIXI.Container();
    this.smokeParticles = [];
    
    const cloudTex = PIXI.Texture.from(
      `${ASSET_ROOT}/mist_daub.png`
    );

    const sceneW = canvas.scene.dimensions.width;
    const sceneH = canvas.scene.dimensions.height;

    const smokeVents = [
      { cx: 0.268, cy: 0.640, count: 16, baseSize: 1.55, boost: 1.05, windMult: 0.22 },
      { cx: 0.125, cy: 0.252, count: 14, baseSize: 1.75, boost: 0.95, windMult: 0.85 },
      { cx: 0.715, cy: 0.317, count: 14, baseSize: 1.45, boost: 1.05, windMult: 0.65 },
      { cx: 0.755, cy: 0.349, count: 14, baseSize: 1.35, boost: 1.05, windMult: 0.65 },
      { cx: 0.848, cy: 0.708, count: 16, baseSize: 1.85, boost: 0.95, windMult: 0.85 },
      { cx: 0.500, cy: 0.568, count: 22, baseSize: 2.35, boost: 1.10, windMult: 1.00 }
    ];

    let seedIdx = 1;
    for (const v of smokeVents) {
      for (let i = 0; i < v.count; i++) {
        seedIdx++;
        const isAnchor = i < 4;
        const age = isAnchor ? (i * 0.25) : ((i - 4) / (v.count - 4));
        const jitterX = Math.sin(seedIdx * 91.3) * 0.012;
        const jitterY = Math.cos(seedIdx * 47.7) * 0.012;

        const spr = new PIXI.Sprite(cloudTex);
        spr.anchor.set(0.5);

        spr.rotation = (seedIdx * 0.9) % (Math.PI * 2);
        spr.tint = seedIdx % 3 === 0
          ? 0x555d48
          : 0x3d4247;

        spr.blendMode = PIXI.BLEND_MODES.MULTIPLY;
        this.smokeContainer.addChild(spr);

        this.smokeParticles.push({
          spr,
          isAnchor,
          ventX: v.cx + jitterX,
          ventY: v.cy + jitterY,
          nx: v.cx + jitterX,
          ny: v.cy + jitterY,
          age,
          baseSize: (sceneW / 2048) * v.baseSize,
          boost: v.boost,
          windMult: v.windMult,
          phase: seedIdx * 0.7,
          speed: ((0.0038 + (seedIdx % 4) * 0.0007) * v.windMult) / 2,
          rotSpeed: (seedIdx % 2 === 0 ? 1 : -1) * 0.035
        });
      }
    }

    const termTex = this.createTerminatorShadowTexture();

    this.nightShadowA = new PIXI.Sprite(termTex);
    this.nightShadowB = new PIXI.Sprite(termTex);
    this.nightShadowC = new PIXI.Sprite(termTex);

    for (const night of [
      this.nightShadowA,
      this.nightShadowB,
      this.nightShadowC
    ]) {
      night.anchor.set(0.5);
      night.blendMode = PIXI.BLEND_MODES.MULTIPLY;
    }

    const flareTex = this.createSunSweepTexture();

    this.sceneFlareOverlay = new PIXI.Sprite(flareTex);
    this.sceneFlareWrap = new PIXI.Sprite(flareTex);
    this.sceneFlareWrapB = new PIXI.Sprite(flareTex);

    for (const flare of [
      this.sceneFlareOverlay,
      this.sceneFlareWrap,
      this.sceneFlareWrapB
    ]) {
      flare.anchor.set(0.5);
      flare.blendMode = PIXI.BLEND_MODES.ADD;
    }

    this.skyContainer = new PIXI.Container();
    this.highClouds = [];
    this.birdFlocks = [];
    const highCloudTex = this.createHighCloudTexture();
    const birdTex = this.createBirdTexture();

    for (let i = 0; i < 5; i++) {
      const nx = ((i * 0.173) % 0.85) + 0.08;
      const ny = ((i * 0.291) % 0.65) + 0.18;
      const cScale = (sceneW / 2048) * (1.2 + (i % 4) * 0.45);

      const shadowSpr = new PIXI.Sprite(highCloudTex);
      shadowSpr.anchor.set(0.5);
      shadowSpr.tint = 0x181a22;
      shadowSpr.alpha = 0.09;
      shadowSpr.scale.set(cScale, cScale);

      const cloudSpr = new PIXI.Sprite(highCloudTex);
      cloudSpr.anchor.set(0.5);
      cloudSpr.alpha = 0.24;
      cloudSpr.scale.set(cScale, cScale);

      this.skyContainer.addChild(shadowSpr, cloudSpr);
      this.highClouds.push({
        cloudSpr,
        shadowSpr,
        nx,
        ny,
        speed: 0.0022 + (i % 3) * 0.0006
      });
    }

    const flockCenters = [
      { cx: 0.24, cy: 0.42 }, { cx: 0.38, cy: 0.32 }, { cx: 0.62, cy: 0.30 }, { cx: 0.78, cy: 0.48 },
      { cx: 0.22, cy: 0.60 }, { cx: 0.44, cy: 0.64 }, { cx: 0.68, cy: 0.62 }, { cx: 0.34, cy: 0.72 }
    ];

    /*flockCenters.forEach((fc, fIdx) => {
      const birds = [];
      for (let b = 0; b < 5; b++) {
        const bSpr = new PIXI.Sprite(birdTex);
        bSpr.anchor.set(0.5);
        const bScale = (sceneW / 16384) * (0.65 + (b % 3) * 0.15);
        bSpr.scale.set(bScale, bScale);
        this.skyContainer.addChild(bSpr);
        birds.push({
          spr: bSpr,
          offsetAng: b * 0.85,
          offsetRad: 0.004 + b * 0.0022,
          flapPhase: b * 1.3 + fIdx
        });
      }
      this.birdFlocks.push({
        cx: fc.cx,
        cy: fc.cy,
        orbitAng: fIdx * 0.9,
        orbitRad: 0.018 + (fIdx % 3) * 0.006,
        orbitSpeed: (fIdx % 2 === 0 ? 1 : -1) * 0.14,
        birds
      });
    });*/

    this.solarFilter = new PIXI.ColorMatrixFilter();
    this.tileContainer.filters = [this.solarFilter];
    this.vectorContainer.filters = [this.solarFilter];
    this.hillshadeOverlay.filters = [this.solarFilter];

    this.rootContainer.addChild(
      this.tileContainer,
      this.vectorContainer,
      this.terrainDetail.container,
      this.hillshadeOverlay,
      this.normalHillshade,
      this.waterContainer,
      this.biolumContainer,
      this.shadowContainer,
      this.mistContainer,
      this.mistContainerB,
      this.nightShadowA,
      this.nightShadowB,
      this.nightShadowC,
      this.sceneFlareOverlay,
      this.sceneFlareWrap,
      this.sceneFlareWrapB,
      this.smokeContainer,
      this.skyContainer
    );

    this.rootContainer.eventMode = "none";
    this.rootContainer.interactiveChildren = false;

    this.rootContainer.elevation = 0;
    this.rootContainer.sortLayer = 100;
    this.rootContainer.sort = 0;
    this.rootContainer.zIndex = 0;

    canvas.primary.addChild(this.rootContainer);

    Hooks.callAll("worldAtlasMounted", this);

    this.state.simulatedHour = this.clock.sync(
      this.state.simulatedHour,
      true
    );

    this.buildHUD();
    canvas.app.ticker.remove(this.onTick, this);
    canvas.app.ticker.add(this.onTick, this);
    
    if (this._atlasPanHook != null) {
      Hooks.off("canvasPan", this._atlasPanHook);
    }
    
    this._atlasPanHook = Hooks.on("canvasPan", () => {
      this.updateViewport();
    });

    this.updateViewport();

    if (canvas.scene?.name === WORLD_ATLAS_SCENE) {
      installAtlasCameraBounds();
      canvas.pan({});
    }
  }  
  
  onTick(ticker) {

    // Support both PIXI ticker API versions
    const delta = typeof ticker === "number"
      ? ticker
      : (ticker?.deltaTime ?? 1);

    const dt = Number.isFinite(delta)
      ? delta / 60
      : 1 / 60;

    // Recover from invalid clock values
    if (!Number.isFinite(this.state.simulatedHour)) {
      this.state.simulatedHour = 6.0;
    }

    if (!Number.isFinite(this.state.driftTime)) {
      this.state.driftTime = 0;
    }

    // Calendaria-controlled planetary clock.
    if (
      canvas?.scene &&
      this.rootContainer &&
      !this.rootContainer.destroyed
    ) {
      const previousHour =
          this.state.simulatedHour;

      this.state.simulatedHour = this.clock.tick(
          previousHour,
          dt,
          this.state.autoTime
      );

      if (this.state.simulatedHour !== previousHour) {
          const { width, height } =
              canvas.scene.dimensions;

          this.updateSolarLighting(width, height);
      }

      // Display the authoritative calendar time.
      const displayHour =
          this.clock.linked &&
          Number.isFinite(this.clock.targetHour)
              ? this.clock.targetHour
              : this.state.simulatedHour;

      const totalMinutes =
          Math.floor(displayHour * 60 + 0.000001) % 1440;

      const hh = Math.floor(totalMinutes / 60);
      const mm = totalMinutes % 60;

      const label =
          String(hh).padStart(2, "0") + ":" +
          String(mm).padStart(2, "0");

      const readout =
          document.getElementById("wa-hour-readout");

      if (readout && readout.textContent !== label) {
          readout.textContent = label;
      }
    }

    // Continue loading shadows even when time is paused.
    this.updateShadowBlend();

    this.state.driftTime += dt;

    const t = this.state.driftTime;
    const h = this.state.simulatedHour;

    if (this.waterContainer) {
      const tidePulse = Math.sin(t * 0.85);
    
      const rasterFade =
        this._rasterWaterFade ?? 1.0;
    
      this.waterContainer.visible =
        rasterFade > 0.01;
    
      this.waterContainer.alpha =
        (0.10 + tidePulse * 0.035) * rasterFade;
    
      // Keep the coastline and water mask aligned.
      this.waterContainer.x = 0;
      this.waterContainer.y = 0;
    }

    if (this.biolumContainer) {
      const nightFactor =
        h < 6.5
          ? (6.5 - h) / 1.5
          : h > 18.2
            ? (h - 18.2) / 1.8
            : 0;
    
      const clampedNight = Math.max(
        0,
        Math.min(1, nightFactor)
      );
    
      const rasterFade =
        this._rasterWaterFade ?? 1.0;
    
      this.biolumContainer.visible =
        clampedNight * rasterFade > 0.02;
    
      this.biolumContainer.alpha =
        clampedNight *
        (0.12 + Math.sin(t * 1.2) * 0.035) *
        rasterFade;
    }

    if (this.mistContainer && this.mistContainerB && this.state.showMist) {
      const noonBurnOff = 1.0 - Math.max(0, 1.0 - Math.abs(h - 12.5) / 4.5) * 0.72;
      const waveA = 0.25 + 0.75 * (Math.sin(t * 0.09) * 0.5 + 0.5);
      const waveB = 0.20 + 0.80 * (Math.cos(t * 0.07 + 1.8) * 0.5 + 0.5);
      const thermalShiftX = Math.sin((h - 12.0) * Math.PI / 12.0) * 60.0;

      this.mistContainer.x = thermalShiftX + Math.sin(t * 0.14) * 34;
      this.mistContainer.y = Math.cos(t * 0.11) * 18;
      this.mistContainerB.x = thermalShiftX * 0.7 + Math.cos(t * 0.10) * -28;
      this.mistContainerB.y = Math.sin(t * 0.13) * 22;

      this.mistContainer.alpha = (this._baseMistAlpha || 0.45) * noonBurnOff * waveA;
      this.mistContainerB.alpha = (this._baseMistAlphaB || 0.38) * noonBurnOff * waveB;
    }

    if (this.smokeContainer && this.state.showSmoke && this.smokeParticles && canvas?.scene) {
      const sceneW = canvas.scene.dimensions.width;
      const sceneH = canvas.scene.dimensions.height;
      const diurnalSurge = 0.65 + 0.35 * Math.max(0, Math.sin(((h - 5.0) / 15.0) * Math.PI));
      const solarWindBiasX = Math.cos(((h - 6.0) / 12.0) * Math.PI) * 0.22;

      for (const p of this.smokeParticles) {
        p.spr.visible = true;
        p.phase += dt * 0.30;
        p.spr.rotation += p.rotSpeed * dt;

        const gustWave = Math.sin((p.nx * 8.0) - (p.ny * 5.5) - (t * 0.38));
        const gapOpening = gustWave > 0.25 ? (1.0 - (gustWave - 0.25) * 1.15) : 1.0;

        if (p.isAnchor) {
          const pulse = 0.85 + Math.sin(p.phase + p.age * 3.0) * 0.14;
          p.spr.scale.set(p.baseSize * pulse);
          p.spr.alpha = 0.8 * diurnalSurge * (p.boost || 1.0) * (this._baseSmokeAlpha || 0.75) * Math.max(0.80, gapOpening);
          p.spr.position.set(p.ventX * sceneW, p.ventY * sceneH);
          continue;
        }

        p.age += dt * 0.020;
        if (p.age >= 1.0) {
          p.age -= 1.0;
          p.nx = p.ventX;
          p.ny = p.ventY;
        }

        const w = this.sampleWindAt(p.nx, p.ny);
        p.nx += (w.vx + solarWindBiasX * p.windMult) * p.speed * dt;
        p.ny += w.vy * p.speed * dt;

        const expand = 0.75 + p.age * 1.45;
        p.spr.scale.set(p.baseSize * expand);

        const birthFade = Math.min(1.0, p.age / 0.18) * 0.5;
        const disperseFade = Math.pow(1.0 - p.age, 1.4);
        p.spr.alpha = birthFade * disperseFade * diurnalSurge * (p.boost || 1.0) * (this._baseSmokeAlpha || 0.75) * Math.max(0.15, gapOpening) * 0.8;
        p.spr.position.set(p.nx * sceneW, p.ny * sceneH);
      }
    }

    if (this.skyContainer && canvas?.scene) {
      const sceneW = canvas.scene.dimensions.width;
      const sceneH = canvas.scene.dimensions.height;
      const zoomScale = canvas.stage?.scale?.x || 1;
      const skyFade = Math.max(0, Math.min(1, 1.0 - (zoomScale - 2.0) / 3.0));
      this.skyContainer.visible = skyFade > 0.02;
      this.skyContainer.alpha = skyFade;

      if (skyFade > 0.02) {
        for (const c of this.highClouds) {
          const w = this.sampleWindAt(c.nx, c.ny);
          c.nx = (c.nx + (w.vx + 0.35) * c.speed * dt) % 1.0;
          c.ny = 0.16 + (((c.ny - 0.16 + w.vy * c.speed * dt) + 0.68) % 0.68);
          c.cloudSpr.position.set(c.nx * sceneW, c.ny * sceneH);
          c.shadowSpr.position.set(c.nx * sceneW + (sceneW * 0.008), c.ny * sceneH + (sceneH * 0.014));
        }

        const isNight = h < 6.0 || h > 19.2;
        for (const f of this.birdFlocks) {
          f.orbitAng += f.orbitSpeed * dt;
          const fx = f.cx + Math.cos(f.orbitAng) * f.orbitRad;
          const fy = f.cy + Math.sin(f.orbitAng) * (f.orbitRad * 0.65);

          for (const b of f.birds) {
            b.spr.visible = !isNight;
            if (isNight) continue;
            const bx = fx + Math.cos(f.orbitAng + b.offsetAng) * b.offsetRad;
            const by = fy + Math.sin(f.orbitAng + b.offsetAng) * b.offsetRad;
            b.spr.position.set(bx * sceneW, by * sceneH);
            b.spr.rotation = f.orbitAng + Math.PI * 0.5;
            const flap = 0.72 + Math.abs(Math.sin(t * 4.5 + b.flapPhase)) * 0.38;
            b.spr.scale.y = Math.abs(b.spr.scale.x) * flap;
          }
        }
      }
    }
  }

  getTileTexture(layerPath, z, x, y) {

    if (atlasWrapX()) {
      x = atlasMod(x, 2 ** z);
    }

    const key = `${layerPath}/${z}/${x}/${y}`;
    if (this.tileCache.has(key)) return this.tileCache.get(key);
    const url = `${ASSET_ROOT}/tiles/${layerPath}/${z}/${x}/${y}.png`;
    const tex = PIXI.Texture.from(url);
    tex.baseTexture.scaleMode = PIXI.SCALE_MODES.LINEAR;
    this.tileCache.set(key, tex);
    return tex;
  }
  
  updateSolarLighting(sceneW, sceneH) {
    if (!this.solarFilter) return;
  
    const h = atlasMod(this.state.simulatedHour, 24);
  
    // Existing painterly golden-hour colour grade.
    this.solarFilter.matrix = [
      1.28, 0.04, 0.00, 0, -0.035,
      0.02, 1.06, 0.00, 0, -0.025,
      0.00, 0.00, 0.86, 0, -0.010,
      0.00, 0.00, 0.00, 1,  0.000
    ];
  
    const sunNormX = atlasMod(1 - h / 24, 1);

    this.terrainDetail?.setSun?.(
      sunNormX,
      this._terrainSunViewX ?? 0.5
    );

    const nightNormX = atlasMod(sunNormX + 0.5, 1);
  
    const map = getAtlasMapRect();
  
    const sunX = sunNormX * sceneW;
    const sunY = map.y + map.height * 0.48;
  
    const nightX = nightNormX * sceneW;
    const nightY = map.y + map.height * 0.50;
  
    const nightWidth = sceneW * 0.94;
    const nightHeight = sceneH * 1.75;
  
    const flareDurationMinutes = 5;
    const halfDuration = flareDurationMinutes / 120;

    const noonDist = Math.abs(h - 12.0);

    const noonBoost = noonDist < halfDuration
      ? 0.5 + 0.5 * Math.cos(
          Math.PI * noonDist / halfDuration
        )
      : 0;
  
    const flareWidth = sceneW * 0.92;
    const flareHeight = sceneH * 1.05;
    const rawZoom = Math.log2(
        Math.max(
            256,
            sceneW * canvas.stage.scale.x
        ) / TILE_SIZE
    );

    const flareT = Math.max(
        0,
        Math.min(1, (rawZoom - 5.4) / 0.8)
    );

    const flareBlend =
      flareT * flareT * (3 - 2 * flareT);

      const baseFlareAlpha = 0.58 - flareBlend * 0.36;

      const middayFlareAlpha =
          noonBoost * (0.35 - flareBlend * 0.20);
      
      const flareAlpha = Math.min(
          1.0,
          baseFlareAlpha + middayFlareAlpha
      );
  
    const nightCopies = [
      this.nightShadowB,
      this.nightShadowA,
      this.nightShadowC
    ];
  
    const flareCopies = [
      this.sceneFlareWrap,
      this.sceneFlareOverlay,
      this.sceneFlareWrapB
    ];
  
    for (let i = 0; i < 3; i++) {
      const offset = (i - 1) * sceneW;
  
      const night = nightCopies[i];
  
      if (night) {
        night.position.set(nightX + offset, nightY);
        night.width = nightWidth;
        night.height = nightHeight;
        night.visible = true;
      }
  
      const flare = flareCopies[i];
  
      if (flare) {
        flare.position.set(sunX + offset, sunY);
        flare.width = flareWidth;
        flare.height = flareHeight;
        flare.tint = 0xffd18c;
        flare.alpha = flareAlpha;
        flare.visible = true;
      }
    }
  }

  getExactScreenBounds(sceneW, sceneH) {
    const screen = canvas.app.renderer.screen;
  
    const topLeft = this.rootContainer.toLocal(
      new PIXI.Point(screen.x, screen.y)
    );
  
    const bottomRight = this.rootContainer.toLocal(
      new PIXI.Point(
        screen.x + screen.width,
        screen.y + screen.height
      )
    );
  
    return {
      left: topLeft.x,
      top: topLeft.y,
      right: bottomRight.x,
      bottom: bottomRight.y,
      cx: (topLeft.x + bottomRight.x) / 2,
      cy: (topLeft.y + bottomRight.y) / 2,
      scale: canvas.stage.scale.x || 1
    };
  }

  syncAtlasRenderLayer() {
      if (!this.rootContainer || !canvas.scene) return;

      const primary = canvas.primary;
      const interfaceGroup = canvas.interface;
      const parent = interfaceGroup?.parent;

      if (!primary || !parent) return;

      const gridScreenPx =
          canvas.grid.size * canvas.stage.scale.x;

      const tacticalMode = gridScreenPx >= 15;

      // Check whether the viewport crosses the world seam.
      const screen = canvas.app.renderer.screen;

      const left = interfaceGroup.toLocal(
          new PIXI.Point(screen.x, screen.y)
      ).x;

      const right = interfaceGroup.toLocal(
          new PIXI.Point(
              screen.x + screen.width,
              screen.y + screen.height
          )
      ).x;

      const map = getAtlasMapRect();

      const crossesSeam = atlasWrapX() && (
          left < map.x ||
          right > map.x + map.width
      );

      // Native tactical rendering.
      if (tacticalMode && !crossesSeam) {
          if (this.rootContainer.parent === primary) return;

          this.rootContainer.elevation = 0;
          this.rootContainer.sortLayer = 100;
          this.rootContainer.sort = 0;
          this.rootContainer.zIndex = 0;

          primary.addChild(this.rootContainer);
          primary.renderDirty = true;

      // Unrestricted world rendering.
      } else {
          if (this.rootContainer.parent === parent) return;

          this.rootContainer.zIndex = interfaceGroup.zIndex;

          parent.addChildAt(
              this.rootContainer,
              parent.getChildIndex(interfaceGroup)
          );
      }
  }

  updatePlaceableCulling(bounds) {
      if (!game.user?.isGM ||
          canvas.scene?.name !== WORLD_ATLAS_SCENE) return;

      if (!bounds ||
          !Number.isFinite(bounds.scale) ||
          bounds.scale <= 0) return;

      const saved = this._atlasCulled ??= new Map();
      const current = new Set();

      // Keep objects just outside the viewport ready.
      const margin = 128 / bounds.scale;

      // Match our existing tactical rendering threshold.
      const tactical =
          canvas.grid.size * bounds.scale >= 15;

      const inView = (object) => {
          const b = object.bounds;

          if (!b || ![
              b.x, b.y, b.width, b.height
          ].every(Number.isFinite)) return true;

          return (
              b.x + b.width >= bounds.left - margin &&
              b.x <= bounds.right + margin &&
              b.y + b.height >= bounds.top - margin &&
              b.y <= bounds.bottom + margin
          );
      };

      const cull = (object) => {
          if (!object || object.destroyed) return;

          if (!saved.has(object)) {
              if (object.renderable === false) return;

              saved.set(object, object.renderable);
          }

          current.add(object);
          object.renderable = false;
      };

      // Cull token artwork and interface graphics.
      for (const token of canvas.tokens?.placeables ?? []) {
          if (!token.controlled &&
              (!tactical || !inView(token))) {

              cull(token);
              cull(token.mesh);
          }
      }

      // Cull wall graphics, not wall mechanics.
      for (const wall of canvas.walls?.placeables ?? []) {
          if (!wall.controlled &&
              (!tactical || !inView(wall))) {

              cull(wall);
          }
      }

      // Restore objects which are no longer culled.
      for (const [object, original] of saved) {
          if (!object.destroyed &&
              current.has(object)) continue;

          if (!object.destroyed) {
              object.renderable = original;
          }

          saved.delete(object);
      }
  }

  schedulePlaceableCulling() {
      if (!game.user?.isGM ||
          canvas.scene?.name !== WORLD_ATLAS_SCENE) return;

      if (this._atlasCullFrame != null) return;

      this._atlasCullFrame = requestAnimationFrame(() => {
          this._atlasCullFrame = null;

          if (!canvas.ready ||
              !this.rootContainer ||
              this.rootContainer.destroyed) return;

          this.updatePlaceableCulling(
              this.getExactScreenBounds()
          );
      });
  }

  restorePlaceableCulling() {
      if (this._atlasCullFrame != null) {
          cancelAnimationFrame(this._atlasCullFrame);
      }

      this._atlasCullFrame = null;

      for (const [object, original] of
          this._atlasCulled ?? []) {

          if (!object.destroyed) {
              object.renderable = original;
          }
      }

      this._atlasCulled?.clear();
  }

  updateViewport() {
    if (!canvas?.scene || !this.rootContainer) return;
  
    this.syncAtlasRenderLayer();
    this.updateGridVisibility();
  
    const sceneW = canvas.scene.dimensions.width;
    const sceneH = canvas.scene.dimensions.height;
    const bounds = this.getExactScreenBounds(sceneW, sceneH);

    this._terrainSunViewX = bounds.cx / sceneW;
  
    const effectivePx = sceneW * bounds.scale;
  
    const rawZoom = Math.log2(
      Math.max(256, effectivePx) / TILE_SIZE
    );
  
    const z = Math.max(
      0,
      Math.min(MAX_RASTER_ZOOM, Math.ceil(rawZoom))
    );
  
    const gridScreenPx = canvas.grid.size * bounds.scale;

    const smoothFade = (value, start, end) => {
      const t = Math.max(
        0,
        Math.min(1, (value - start) / (end - start))
      );

      return t * t * (3 - 2 * t);
    };

    // Matches the existing procedural terrain fade.
    const localReliefBlend = smoothFade(
      gridScreenPx, 0.35, 2.35
    );

    // Remove the coloured raster overlay earlier.
    const bakedColourFade = 1.0 - smoothFade(
      gridScreenPx, 0.20, 1.10
    );
  
    this.tileContainer.alpha = 1.0;
  
    const vectorBlend = Math.max(
      0,
      Math.min(1, (rawZoom - 5.4) / 0.8)
    );
  
    this._rasterWaterFade = 1.0 - vectorBlend;
  
    this.vectorContainer.alpha = vectorBlend;
    this.vectorContainer.visible = vectorBlend > 0.01;
  
    // Disable additional static hillshade overlays.
    this.hillshadeOverlay.alpha = 0;
    this.hillshadeOverlay.visible = false;

    if (this.normalHillshade) {
      this.normalHillshade.alpha = 0;
      this.normalHillshade.visible = false;
    }
  
    const tacticalFade = Math.max(
      0.28,
      Math.min(1, 1 - (rawZoom - 6.2) / 2.2)
    );
  
    this._baseMistAlpha = tacticalFade * 0.45;
    this._baseMistAlphaB = tacticalFade * 0.38;
  
    this._baseSmokeAlpha = Math.max(
      0.5,
      tacticalFade * 0.8
    );
  
    this.mistContainer.visible = this.state.showMist;
    this.mistContainerB.visible = this.state.showMist;
    this.smokeContainer.visible = this.state.showSmoke;
  
    // Fade planetary shadows into local terrain relief.
    const shadowFade = 1.0 - localReliefBlend;

    this.shadowContainer.visible =
      this.state.showShadows && shadowFade > 0.01;

    this.shadowContainer.alpha = shadowFade * 0.85;
  
    this.updatePlaceableCulling(bounds);
  
    this.updateSolarLighting(sceneW, sceneH);
  
    this.renderVisibleTiles(z, sceneW, sceneH, bounds);
  
    if (vectorBlend > 0.01) {
      this.renderVisibleVectors(
        sceneW,
        sceneH,
        bounds,
        rawZoom
      );
    }

    this.terrainDetail?.update?.(
      bounds,
      sceneW,
      sceneH,
      atlasWrapX(),
      vectorBlend
    );

    if (this.state.showSlope) {
      this.updateTerrainReadout(bounds.cx, bounds.cy);
    }
  }

  renderVisibleTiles(z, sceneW, sceneH, bounds) {
    const gridCount = 2 ** z;
    const tileSceneW = sceneW / gridCount;
    const tileSceneH = sceneH / gridCount;

    const leftTile =
      Math.floor(bounds.left / tileSceneW) - 2;

    const rightTile =
      Math.floor(bounds.right / tileSceneW) + 2;

    const minX = atlasWrapX()
      ? leftTile
      : Math.max(0, leftTile);

    const maxX = atlasWrapX()
      ? rightTile
      : Math.min(gridCount - 1, rightTile);

    const minY = Math.max(0, Math.floor(bounds.top / tileSceneH) - 2);
    const maxY = Math.min(gridCount - 1, Math.floor(bounds.bottom / tileSceneH) + 2);

    const tileKey = [
      z,
      sceneW,
      sceneH,
      minX,
      maxX,
      minY,
      maxY,
      atlasWrapX(),
      this.state.showMist,
      this.shadowContainer.visible,
      this.hillshadeOverlay.visible,
      this.waterContainer.renderable,
      this.biolumContainer.renderable
    ].join(":");
    
    if (this._rasterTileKey === tileKey) return;
    
    for (const container of [
      this.tileContainer,
      this.waterContainer,
      this.biolumContainer,
      this.mistContainer,
      this.mistContainerB,
      this.hillshadeOverlay
    ]) {
      for (const child of container.removeChildren()) {
        child.destroy();
      }
    }
    
    for (const sprite of this.shadowContainer.removeChildren()) {
      const shader =
        PIXI.Mesh && sprite instanceof PIXI.Mesh
          ? sprite.shader
          : null;
    
      sprite.destroy();
    
      shader?.destroy?.();
    }
    
    this._shadowTiles = [];
    this._shadowPairHour = -1;

    // Support all 24 hourly shadow layers (00-23)
    const shadowZ = Math.min(5, z);

    for (let tx = minX; tx <= maxX; tx++) {
      for (let ty = minY; ty <= maxY; ty++) {
        const px = tx * tileSceneW;
        const py = ty * tileSceneH;

        const baseSpr = new PIXI.Sprite(this.getTileTexture("base", z, tx, ty));
        baseSpr.position.set(px, py);
        baseSpr.width = tileSceneW;// + 1;
        baseSpr.height = tileSceneH;// + 1;
        this.tileContainer.addChild(baseSpr);

        if (
          this.waterContainer.renderable ||
          this.biolumContainer.renderable
        ) {
          const waterTex = this.getTileTexture("water", z, tx, ty);
        
          const waterSpr = new PIXI.Sprite(waterTex);
          waterSpr.position.set(px, py);
          waterSpr.width = tileSceneW;
          waterSpr.height = tileSceneH;
          waterSpr.tint = 0xffe6b3;
          this.waterContainer.addChild(waterSpr);
        
          const bioSpr = new PIXI.Sprite(waterTex);
          bioSpr.position.set(px, py);
          bioSpr.width = tileSceneW;
          bioSpr.height = tileSceneH;
          bioSpr.tint = 0x169ec4;
          this.biolumContainer.addChild(bioSpr);
        }

        if (this.hillshadeOverlay.visible) {
          const hsSpr = new PIXI.Sprite(this.getTileTexture("base", z, tx, ty));
          hsSpr.position.set(px, py);
          hsSpr.width = tileSceneW;// + 1;
          hsSpr.height = tileSceneH;// + 1;
          this.hillshadeOverlay.addChild(hsSpr);
        }

        if (this.state.showMist) {
          const mistTex = this.getTileTexture("mist", z, tx, ty);
          const mistSprA = new PIXI.Sprite(mistTex);
          mistSprA.position.set(px, py);
          mistSprA.width = tileSceneW;
          mistSprA.height = tileSceneH;
          this.mistContainer.addChild(mistSprA);

          const mistSprB = new PIXI.Sprite(mistTex);
          mistSprB.position.set(px, py);
          mistSprB.width = tileSceneW;
          mistSprB.height = tileSceneH;
          this.mistContainerB.addChild(mistSprB);
        }
      }
    }

    
    if (this.shadowContainer.visible) {

      const sGrid = 2 ** shadowZ;
      const sW = sceneW / sGrid;
      const sH = sceneH / sGrid;

      const shadowLeft =
        Math.floor(bounds.left / sW) - 2;

      const shadowRight =
        Math.floor(bounds.right / sW) + 2;

      const sMinX = atlasWrapX()
        ? shadowLeft
        : Math.max(0, shadowLeft);

      const sMaxX = atlasWrapX()
        ? shadowRight
        : Math.min(sGrid - 1, shadowRight);

      const sMinY = Math.max(0, Math.floor(bounds.top / sH) - 2);
      const sMaxY = Math.min(sGrid - 1, Math.floor(bounds.bottom / sH) + 2);

      for (let tx = sMinX; tx <= sMaxX; tx++) {
        for (let ty = sMinY; ty <= sMaxY; ty++) {

          const sprA = new PIXI.Sprite(PIXI.Texture.EMPTY);
          const sprB = new PIXI.Sprite(PIXI.Texture.EMPTY);

          const tile = {
            tx: atlasWrapX()
              ? atlasMod(tx, sGrid)
              : tx,
            ty,
            z: shadowZ,
            width: sW,
            height: sH,
            texA: null,
            texB: null,
            displayA: null,
            displayB: null,
            mesh: null,
            sprA: null,
            sprB: null
          };
          
          tile.mesh = this.createShadowMesh(
            tx * sW,
            ty * sH,
            sW,
            sH
          );
          
          if (tile.mesh) {
            this.shadowContainer.addChild(tile.mesh);
          } else {
            tile.sprA = new PIXI.Sprite(PIXI.Texture.EMPTY);
            tile.sprB = new PIXI.Sprite(PIXI.Texture.EMPTY);
          
            for (const spr of [tile.sprA, tile.sprB]) {
              spr.position.set(tx * sW, ty * sH);
              spr.alpha = 0;
              this.shadowContainer.addChild(spr);
            }
          }
          
          this._shadowTiles.push(tile);
        }
      }

      this.updateShadowBlend();
    }
  
    this._rasterTileKey = tileKey;
  }
  
  createShadowMesh(x, y, width, height) {
    const major = Number.parseInt(PIXI.VERSION, 10);
  
    if (
      !SHADOW_GPU_BLEND ||
      this._shadowGpuUnavailable ||
      ![6, 7].includes(major) ||
      !PIXI.MeshGeometry ||
      !PIXI.Shader?.from ||
      !PIXI.Mesh
    ) {
      return null;
    }
  
    const vertex = `
      precision highp float;
  
      attribute vec2 aVertexPosition;
      attribute vec2 aTextureCoord;
  
      uniform mat3 projectionMatrix;
      uniform mat3 translationMatrix;
  
      varying mediump vec2 vUV;
  
      void main() {
        vUV = aTextureCoord;
  
        gl_Position = vec4(
          (projectionMatrix *
           translationMatrix *
           vec3(aVertexPosition, 1.0)).xy,
          0.0,
          1.0
        );
      }
    `;
  
    const fragment = `
      precision mediump float;
  
      varying mediump vec2 vUV;
  
      uniform sampler2D uShadowA;
      uniform sampler2D uShadowB;
      uniform float uBlend;
      uniform float uOpacity;
  
      void main() {
        vec4 a = texture2D(uShadowA, vUV);
        vec4 b = texture2D(uShadowB, vUV);
  
        gl_FragColor = mix(a, b, uBlend) * uOpacity;
      }
    `;
  
    let geometry = null;
    let shader = null;
  
    try {
      geometry = new PIXI.MeshGeometry(
        new Float32Array([
          0, 0,
          width, 0,
          width, height,
          0, height
        ]),
        new Float32Array([
          0, 0,
          1, 0,
          1, 1,
          0, 1
        ]),
        new Uint16Array([
          0, 1, 2,
          0, 2, 3
        ])
      );
  
      shader = PIXI.Shader.from(vertex, fragment, {
        uShadowA: PIXI.Texture.EMPTY,
        uShadowB: PIXI.Texture.EMPTY,
        uBlend: 0,
        uOpacity: SHADOW_STRENGTH
      });
  
      shader.update = function () {
        this.uniforms.uOpacity =
          this.alpha * SHADOW_STRENGTH;
      };
  
      const mesh = new PIXI.Mesh(geometry, shader);
  
      mesh.position.set(x, y);
      mesh.visible = false;
  
      return mesh;
  
    } catch (error) {
      geometry?.destroy?.();
      shader?.destroy?.();
  
      this._shadowGpuUnavailable = true;
  
      console.warn(
        "World Atlas: using sprite shadow blending",
        error
      );
  
      return null;
    }
  }
  
  
  getShadowTexture(frame, tile) {
    const path = shadowFrameLabel(frame);
  
    const key =
      `${path}/${tile.z}/${tile.tx}/${tile.ty}`;
  
    const cached = this.shadowTextureCache.get(key);
  
    if (cached) return cached.tex;
  
    const url =
      `${ASSET_ROOT}/tiles/${SHADOW_TILE_LAYER}/${key}.png`;
  
    const tex = PIXI.Texture.from(url);
  
    tex.baseTexture.scaleMode = PIXI.SCALE_MODES.LINEAR;
  
    const entry = {
      tex,
      frame,
      failed: false
    };
  
    tex.baseTexture.once?.("error", () => {
      entry.failed = true;
    });
  
    this.shadowTextureCache.set(key, entry);
  
    return tex;
  }
  
  
  pruneShadowCache(keepKeys) {
    const retained = new Set();
  
    for (const tile of this._shadowTiles || []) {
      for (const tex of [
        tile.texA,
        tile.texB,
        tile.displayA,
        tile.displayB
      ]) {
        if (tex) retained.add(tex);
      }
    }
  
    for (const [key, entry] of this.shadowTextureCache) {
      const tex = entry.tex;
  
      if (keepKeys.has(key) || retained.has(tex)) {
        continue;
      }
  
      // Do not destroy textures that are still loading.
      if (
        !entry.failed &&
        !tex.baseTexture?.valid &&
        !tex.destroyed
      ) {
        continue;
      }
  
      this.shadowTextureCache.delete(key);
  
      if (!tex.destroyed) {
        tex.destroy(true);
      }
    }
  }
  
  
  displayShadowPair(tile, texA, texB, blend) {
    tile.displayA = texA;
    tile.displayB = texB;
  
    if (tile.mesh) {
      const uniforms = tile.mesh.shader.uniforms;
  
      uniforms.uShadowA = texA;
      uniforms.uShadowB = texB;
      uniforms.uBlend = blend;
  
      tile.mesh.visible = true;
  
      return;
    }
  
    // Sprite fallback if GPU blending is unavailable.
    for (const [spr, tex, weight] of [
      [tile.sprA, texA, 1 - blend],
      [tile.sprB, texB, blend]
    ]) {
      if (spr.texture !== tex) {
        spr.texture = tex;
        spr.width = tile.width;
        spr.height = tile.height;
      }
  
      spr.alpha = weight * SHADOW_STRENGTH;
    }
  }
  
  
  updateShadowBlend() {
    if (
      !this.state.showShadows ||
      !this.shadowContainer?.visible ||
      !this._shadowTiles?.length
    ) {
      return;
    }
  
    const h =
      ((this.state.simulatedHour % 24) + 24) % 24;
  
    if (!Number.isFinite(h)) return;
  
    // Four shadow frames per hour.
    const framePosition =
      h * (60 / SHADOW_FRAME_MINUTES);
  
    const frameA =
      Math.floor(framePosition) % SHADOW_FRAME_COUNT;
  
    const frameB =
      (frameA + 1) % SHADOW_FRAME_COUNT;
  
    const blend =
      framePosition - Math.floor(framePosition);
  
    const changed =
      this._shadowPairHour !== frameA;
  
    if (changed) {
      this._shadowPairHour = frameA;
  
      const keepKeys = new Set();
  
      for (const tile of this._shadowTiles) {
        for (
          let offset = 0;
          offset <= SHADOW_LOOKAHEAD;
          offset++
        ) {
          const frame =
            (frameA + offset) % SHADOW_FRAME_COUNT;
  
          const tex = this.getShadowTexture(frame, tile);
  
          const path = shadowFrameLabel(frame);
  
          keepKeys.add(
            `${path}/${tile.z}/${tile.tx}/${tile.ty}`
          );
  
          if (frame === frameA) tile.texA = tex;
          if (frame === frameB) tile.texB = tex;
        }
      }
  
      this._shadowKeepKeys = keepKeys;
    }
  
    const ready = tex =>
      !!tex &&
      !tex.destroyed &&
      !!(tex.baseTexture?.valid ?? tex.valid);
  
    for (const tile of this._shadowTiles) {
      const readyA = ready(tile.texA);
      const readyB = ready(tile.texB);
  
      if (readyA && readyB) {
        this.displayShadowPair(
          tile,
          tile.texA,
          tile.texB,
          blend
        );
  
      } else if (readyA) {
        this.displayShadowPair(
          tile,
          tile.texA,
          tile.texA,
          0
        );
  
      } else if (!tile.displayA && readyB) {
        this.displayShadowPair(
          tile,
          tile.texB,
          tile.texB,
          0
        );
      }
  
      // Otherwise retain the last successfully loaded shadows.
    }
  
    if (changed) {
      this.pruneShadowCache(this._shadowKeepKeys);
    }
  }

  smoothVectorRing(pts) {
    if (!pts || pts.length < 4) return pts;
  
    if (VECTOR_SMOOTH_PASSES <= 0) return pts;
  
    if (!this.vectorSmoothCache) {
      this.vectorSmoothCache = new WeakMap();
    }
  
    const cached = this.vectorSmoothCache.get(pts);
  
    if (cached) return cached;
  
    let ring = pts;
  
    // Remove the duplicate closing vertex if present.
    const first = ring[0];
    const last = ring[ring.length - 1];
  
    if (
      first[0] === last[0] &&
      first[1] === last[1]
    ) {
      ring = ring.slice(0, -1);
    }
  
    // Limit smoothing on especially large polygons.
    const passes = Math.min(
      VECTOR_SMOOTH_PASSES,
      ring.length > 4000 ? 1 : 2
    );
  
    for (let pass = 0; pass < passes; pass++) {
      const smoothed = [];
  
      for (let i = 0; i < ring.length; i++) {
        const a = ring[i];
        const b = ring[(i + 1) % ring.length];
  
        smoothed.push([
          a[0] * 0.8 + b[0] * 0.2,
          a[1] * 0.8 + b[1] * 0.2
        ]);
  
        smoothed.push([
          a[0] * 0.2 + b[0] * 0.8,
          a[1] * 0.2 + b[1] * 0.8
        ]);
      }
  
      ring = smoothed;
    }
  
    this.vectorSmoothCache.set(pts, ring);
  
    return ring;
  }

  renderVisibleVectors(sceneW, sceneH, bounds, rawZoom) {
    if (!this.vectors) return;
  
    for (const child of this.vectorContainer.removeChildren()) {
      child.destroy();
    }
  
    const firstCopy = atlasWrapX()
      ? Math.floor(bounds.left / sceneW)
      : 0;
  
    const lastCopy = atlasWrapX()
      ? Math.ceil(bounds.right / sceneW) - 1
      : 0;
  
    for (
      let copy = firstCopy;
      copy <= lastCopy;
      copy++
    ) {
      const offset = copy * sceneW;
  
      const localBounds = {
        ...bounds,
        left: Math.max(
          0,
          bounds.left - offset
        ),
        right: Math.min(
          sceneW,
          bounds.right - offset
        ),
        cx: bounds.cx - offset
      };
  
      if (localBounds.right <= localBounds.left) {
        continue;
      }
  
      const g = new PIXI.Graphics();
  
      g.position.set(offset, 0);
  
      this.vectorContainer.addChild(g);
  
      this.renderVectorCopy(
        sceneW,
        sceneH,
        localBounds,
        rawZoom,
        g
      );
    }
  }
  
  renderVectorCopy(sceneW, sceneH, bounds, rawZoom, g) {

    if (!this.biomeTextures) {
      const loadTex = (name) => {
        const t = PIXI.Texture.from(`${ASSET_ROOT}/${name}`);
        t.baseTexture.wrapMode = PIXI.WRAP_MODES.REPEAT;
        return t;
      };
      this.biomeTextures = {
        croft: loadTex("tex_croft_v2.png"),
        forest: loadTex("tex_forest_v2.png"),
        crimson: loadTex("tex_crimson_v2.png"),
        sea: loadTex("tex_sea.png")
      };
    }

    const BRUSH_SCALE = 1000.0;

    const texScale =
      BRUSH_SCALE * (canvas.grid.size / 100);

    const texMatrix = new PIXI.Matrix().scale(
      texScale,
      texScale
    );

    const WATER_BRUSH_SCALE = 100000;//36.0;

    const waterScale =
      WATER_BRUSH_SCALE * (canvas.grid.size / 100);

    const waterTexMatrix = new PIXI.Matrix().scale(
      waterScale,
      waterScale
    );

    const padX = (bounds.right - bounds.left) * 0.5;
    const padY = (bounds.bottom - bounds.top) * 0.5;
    
    const seaTexture = this.biomeTextures.sea;

    const seaTextureWidth =
      Math.max(1, seaTexture.width);

    const seaRepeats = Math.max(
      1,
      Math.round(sceneW / (seaTextureWidth * waterScale))
    );

    const seaScale =
      sceneW / (seaRepeats * seaTextureWidth);

    const seaMatrix = new PIXI.Matrix()
      .scale(seaScale, seaScale);

    g.beginTextureFill({
      texture: seaTexture,
      matrix: seaMatrix
    });
    
    const seaLeft = Math.max(
      0,
      bounds.left - padX
    );
    
    const seaRight = Math.min(
      sceneW,
      bounds.right + padX
    );
    
    g.drawRect(
      seaLeft,
      bounds.top - padY,
      seaRight - seaLeft,
      (bounds.bottom - bounds.top) + padY * 2
    );

    g.endFill();

    const vMinX = (bounds.left - padX) / sceneW;
    const vMaxX = (bounds.right + padX) / sceneW;
    const vMinY = (bounds.top - padY) / sceneH;
    const vMaxY = (bounds.bottom + padY) / sceneH;

    this._polygonBoundsCache ??= new WeakMap();

    const polyOverlapsView = (pts) => {
      let box = this._polygonBoundsCache.get(pts);

      if (!box) {
        let minX = Infinity;
        let maxX = -Infinity;
        let minY = Infinity;
        let maxY = -Infinity;

        for (const [px, py] of pts) {
          minX = Math.min(minX, px);
          maxX = Math.max(maxX, px);
          minY = Math.min(minY, py);
          maxY = Math.max(maxY, py);
        }

        box = { minX, maxX, minY, maxY };

        this._polygonBoundsCache.set(pts, box);
      }

      return !(
        box.maxX < vMinX ||
        box.minX > vMaxX ||
        box.maxY < vMinY ||
        box.minY > vMaxY
      );
    };

    const drawNoisyCoastalWaves = (list) => {
      if (!list) return;
      for (const pts of list) {
        if (!pts?.length || pts.length < 18 || !polyOverlapsView(pts)) continue;
        const step = pts.length > 4000 ? 3 : 2;
        for (let i = 0; i < pts.length - step; i += step) {
          const p1 = pts[i];
          const p2 = pts[i + step];
          const n = this.hash2D(p1[0] * 4000, p1[1] * 4000);
          if (n < 0.25) continue;

          const waveWidth = (1.5 + n * 4.0) / bounds.scale;
          const waveAlpha = 0.08 + n * 0.12;
          g.lineStyle(waveWidth, 0x5ab2c7, waveAlpha);
          g.moveTo(p1[0] * sceneW, p1[1] * sceneH);
          g.lineTo(p2[0] * sceneW, p2[1] * sceneH);
        }
      }
      g.lineStyle(0);
    };

    const drawStroke = (
      list,
      lineWidth,
      lineColor,
      lineAlpha
    ) => {
      if (!list) return;
    
      g.lineStyle(
        lineWidth / bounds.scale,
        lineColor,
        lineAlpha
      );
    
      for (const originalPts of list) {
        if (
          !originalPts?.length ||
          originalPts.length < 3 ||
          !polyOverlapsView(originalPts)
        ) continue;
    
        const pts = this.smoothVectorRing(originalPts);
    
        g.moveTo(
          pts[0][0] * sceneW,
          pts[0][1] * sceneH
        );
    
        for (let i = 1; i < pts.length; i++) {
          g.lineTo(
            pts[i][0] * sceneW,
            pts[i][1] * sceneH
          );
        }
    
        g.closePath();
      }
    
      g.lineStyle(0);
    };

    const drawCleanFill = (
      list,
      texture,
      fillColor = null,
      fillAlpha = 1.0,
      smooth = false,
      matrixOverride = null
    ) => {
      if (!list) return;
    
      for (const originalPts of list) {
        if (
          !originalPts?.length ||
          originalPts.length < 3 ||
          !polyOverlapsView(originalPts)
        ) continue;
    
        const pts = smooth
          ? this.smoothVectorRing(originalPts)
          : originalPts;
    
        const step =
          !smooth && pts.length > 4000 && rawZoom < 8
            ? 2
            : 1;
    
        if (texture) {
          if (texture) {
            g.beginTextureFill({
              texture,
              matrix: matrixOverride ?? (
                texture === this.biomeTextures.sea
                  ? seaMatrix
                  : texMatrix
                ),
              color: fillColor ?? 0xffffff,
              alpha: fillAlpha
            });
          }
        } else if (fillColor !== null) {
          g.beginFill(fillColor, fillAlpha);
        }
    
        g.moveTo(
          pts[0][0] * sceneW,
          pts[0][1] * sceneH
        );
    
        for (let i = step; i < pts.length; i += step) {
          g.lineTo(
            pts[i][0] * sceneW,
            pts[i][1] * sceneH
          );
        }
    
        g.closePath();
        g.endFill();
      }
    };

    const gridScreenPx = canvas.grid.size * bounds.scale;

    const shoreT = Math.max(
      0,
      Math.min(1, (gridScreenPx - 4) / 12)
    );

    const shoreBlend =
      shoreT * shoreT * (3 - 2 * shoreT);

    /*if (shoreBlend < 0.5) {
      drawNoisyCoastalWaves(this.vectors.coastlines);
    }*/

    if (shoreBlend < 1) {
      drawStroke(
        this.vectors.coastlines,
        3.5,
        0xb8a378,
        0.65 * (1 - shoreBlend)
      );
    }

    if (shoreBlend > 0.01) {
      drawStroke(
        this.vectors.coastlines,
        gridScreenPx * 2.0,
        0x739c91,
        0.55 * shoreBlend
      );
    }

    const brushMatrix = (brushScale) => {
      const scale =
        brushScale * (canvas.grid.size / 100);
    
      return new PIXI.Matrix().scale(scale, scale);
    };
    
    const regionalMatrix = brushMatrix(100);
    const localMatrix = brushMatrix(5);
    
    const lodBlend = (start, end) => {
      const t = Math.max(
        0,
        Math.min(
          1,
          (gridScreenPx - start) / (end - start)
        )
      );
    
      return t * t * (3 - 2 * t);
    };
    
    const regionalBlend = lodBlend(0.35, 2.0);
    const localBlend = lodBlend(6, 18);
    
    const fromMatrix = localBlend > 0
      ? regionalMatrix
      : texMatrix;
    
    const toMatrix = localBlend > 0
      ? localMatrix
      : regionalMatrix;
    
    const blend = localBlend > 0
      ? localBlend
      : regionalBlend;
    
    const drawBiomeFill = (
      list,
      texture,
      smooth = false
    ) => {
      const terrainTint = 0xd0d0d0;

      if (blend >= 0.999) {
        drawCleanFill(
          list, texture, terrainTint,
          1, smooth, toMatrix
        );
        return;
      }

      drawCleanFill(
        list, texture, terrainTint,
        1, smooth, fromMatrix
      );

      if (blend > 0.001) {
        drawCleanFill(
          list, texture, terrainTint,
          blend, smooth, toMatrix
        );
      }
    };
    
    drawBiomeFill(
      this.vectors.coastlines,
      this.biomeTextures.croft,
      true
    );
    
    drawBiomeFill(
      this.vectors.biomes?.forest,
      this.biomeTextures.forest,
      true
    );
    
    drawBiomeFill(
      this.vectors.biomes?.crimson_stone,
      this.biomeTextures.crimson,
      true
    );

    drawCleanFill(this.vectors.biomes?.polar_salt, null, 0xd4cfc5, 0.88);

    const bandStyles = [
      { key: "100", color: 0x7d7254, alpha: 0.14 },
      { key: "300", color: 0x8f825f, alpha: 0.18 },
      { key: "600", color: 0xa3936c, alpha: 0.22 },
      { key: "1200", color: 0xb8a67f, alpha: 0.26 },
      { key: "2200", color: 0xd1c29d, alpha: 0.32 }
    ];

    const bandFade = Math.max(
      0,
      Math.min(1, (10.0 - rawZoom) / 2.5)
    );

    for (const b of bandStyles) {
      drawCleanFill(
        this.vectors.elevation_bands?.[b.key],
        null,
        b.color,
        b.alpha * bandFade * 0.30,
        true
      );
    }

    const contourFade = this.state.showSlope
      ? 1
      : 1 - lodBlend(0.5, 2.0);

    if (contourFade > 0.01) {

      const contourSets =
        this.contours ??
        this.vectors.elevation_bands ??
        {};

      for (const [level, paths] of Object.entries(
        contourSets
      )) {

        const major = Number(level) % 500 === 0;

        g.lineStyle(
          (major ? 1.4 : 0.8) / bounds.scale,
          0x49382d,
          (this.state.showSlope ? 0.85 : 0.20)
            * contourFade
        );

        for (const original of paths) {

          if (
            !original ||
            original.length < 3 ||
            !polyOverlapsView(original)
          ) continue;

          const first = original[0];
          const last = original[original.length - 1];

          const closed =
            first[0] === last[0] &&
            first[1] === last[1];

          const points = closed
            ? this.smoothVectorRing(original)
            : original;

          g.moveTo(
            points[0][0] * sceneW,
            points[0][1] * sceneH
          );

          for (let i = 1; i < points.length; i++) {
            g.lineTo(
              points[i][0] * sceneW,
              points[i][1] * sceneH
            );
          }

          if (closed) g.closePath();
        }
      }

      g.lineStyle(0);
    }
    
    if (shoreBlend < 1) {
      drawStroke(
        this.vectors.coastlines,
        2.0,
        0x1a1520,
        0.85 * (1 - shoreBlend)
      );
    }
    
    if (shoreBlend > 0.01) {
      drawStroke(
        this.vectors.coastlines,
        gridScreenPx * 0.3,
        0xc7ad7f,
        0.45 * shoreBlend
      );
    }

    // Fade in tactical river details
    const riverFade = Math.max(
      0,
      Math.min(1, (gridScreenPx - 0.8) / 6)
    );

    // Natural earthen riverbanks
    if (riverFade > 0.01) {
      drawStroke(
        this.vectors.rivers,
        gridScreenPx * 0.8,
        0x806b45,
        0.75 * riverFade
      );
    }

    // Base river water with smoothed geometry
    drawCleanFill(
      this.vectors.rivers,
      this.biomeTextures.sea,
      null,
      1.0,
      true
    );

    // Local water material
    if (riverFade > 0.01) {
      const riverTextureScale = canvas.grid.size * 0.10;

      const riverMatrix = new PIXI.Matrix().scale(
        riverTextureScale,
        riverTextureScale
      );

      drawCleanFill(
        this.vectors.rivers,
        this.biomeTextures.sea,
        null,
        0.80 * riverFade,
        true,
        riverMatrix
      );

      // Shallow water
      drawCleanFill(
        this.vectors.river_shallows,
        null,
        0x719b98,
        0.25 * riverFade,
        true
      );

      // Deeper central channels
      drawCleanFill(
        this.vectors.river_channels,
        null,
        0x233b48,
        0.35 * riverFade,
        true
      );
    }
  }

  updateTerrainReadout(x, y) {
    const elevation = this.getElevationAt(x, y, true);
    const terrain = this.getTerrainSlopeAt(x, y);

    const el = document.getElementById("wa-elev-readout");
    const slopeEl = document.getElementById("wa-slope-readout");

    if (el) {
      el.textContent = Number.isFinite(elevation)
        ? `${Math.round(elevation).toLocaleString()} ft`
        : "—";
    }

    if (!slopeEl) return;

    if (!terrain) {
      slopeEl.textContent = "Unknown / water";
      slopeEl.style.color = "#aaaaaa";
      return;
    }

    const grade = terrain.grade;

    let label;
    let color;

    if (grade < 5) {
      label = "Level";
      color = "#8fc88c";
    } else if (grade < 15) {
      label = "Gentle";
      color = "#e1ca75";
    } else if (grade < 30) {
      label = "Steep";
      color = "#e5a15b";
    } else {
      label = "Very steep";
      color = "#e87972";
    }

    slopeEl.textContent =
      `${grade.toFixed(1)}% ` +
      `(${terrain.degrees.toFixed(1)}°) — ${label}`;

    slopeEl.style.color = color;
  }

  buildHUD() {
    document.getElementById("world-atlas-hud")?.remove();
    const hud = document.createElement("div");
    hud.id = "world-atlas-hud";
    hud.innerHTML = `
      <div class="wa-row">
        <span><strong>Elevation:</strong> <span id="wa-elev-readout">0 ft</span></span>
        <span><strong>Sun:</strong> <span id="wa-hour-readout">16:30</span></span>
      </div>
      <div class="wa-row">
        <span>
          <strong>Grade:</strong>
          <span id="wa-slope-readout">—</span>
        </span>
      </div>
      <div class="wa-controls">
        <button id="wa-btn-mist" class="active">Mist</button>
        <button id="wa-btn-smoke" class="active">Smoke</button>
        <button id="wa-btn-shadows" class="active">Shadows</button>
        <button id="wa-btn-slope">Survey</button>
        <button id="wa-btn-time" class="active">Pause Time</button>
      </div>
    `;
    document.body.appendChild(hud);

    const feetPerPixel =
        canvas.scene.grid.distance / canvas.grid.size;

    const worldWidthMiles =
        canvas.scene.dimensions.width *
        feetPerPixel / 5280;

    const worldHeightMiles =
        canvas.scene.dimensions.height *
        feetPerPixel / 5280;

    const worldSizeRow = document.createElement("div");

    worldSizeRow.className = "wa-row";

    worldSizeRow.textContent =
        `World: ${worldWidthMiles.toFixed(2)} × ` +
        `${worldHeightMiles.toFixed(2)} mi`;

    hud.prepend(worldSizeRow);

    const toggleBtn = (id, key) => {
      const el = document.getElementById(id);
      el.addEventListener("click", () => {
        this.state[key] = !this.state[key];
        el.classList.toggle("active", this.state[key]);
        this.updateViewport();
      });
    };
    toggleBtn("wa-btn-mist", "showMist");
    toggleBtn("wa-btn-smoke", "showSmoke");
    toggleBtn("wa-btn-shadows", "showShadows");
    toggleBtn("wa-btn-slope", "showSlope");
    
    const timeButton =
      document.getElementById("wa-btn-time");

      const updateTimeButton = () => {

        const linked = this.clock.linked;
    
        timeButton.disabled = linked;
    
        timeButton.textContent = linked
            ? "Calendaria"
            : this.state.autoTime
                ? "Pause Demo"
                : "Resume Demo";
    
        timeButton.title = linked
            ? "Use Calendaria to advance or pause world time"
            : "Local demonstration clock";
    
        timeButton.classList.toggle(
            "active",
            linked || this.state.autoTime
        );
    };
    
    timeButton.addEventListener("click", () => {
    
        if (this.clock.linked) return;
    
        this.state.autoTime = !this.state.autoTime;
    
        updateTimeButton();
    });

    updateTimeButton();


    canvas.stage.on("pointermove", ev => {
      if (this.state.showSlope) return;
      if (!this.rootContainer || this.rootContainer.destroyed) return;

      const pos = ev.data.getLocalPosition(this.rootContainer);

      this.updateTerrainReadout(pos.x, pos.y);
    });
  }
}

const atlas = new WorldAtlasEngine();

Hooks.on("updateWorldTime", () => {
  atlas.clock.invalidate();
});

Hooks.on("calendaria.ready", () => {
  atlas.clock.invalidate();
});

Hooks.on("calendaria.calendarSwitched", () => {
  atlas.clock.invalidate();
});

let atlasCameraPatched = false;

function atlasMod(value, period) {
  return ((value % period) + period) % period;
}

function getAtlasMapRect() {
  const d = canvas.scene.dimensions;
  const meta = atlas.elevMeta;

  return {
    x: (meta?.x_off ?? 0) * d.width,
    y: (meta?.y_off ?? 0) * d.height,
    width: (meta?.norm_w ?? 1) * d.width,
    height: (meta?.norm_h ?? 1) * d.height
  };
}

function atlasWrapX() {
  const m = atlas.elevMeta;

  return (
    WORLD_ATLAS_WRAP_X &&
    canvas.scene?.name === WORLD_ATLAS_SCENE &&
    !!m &&
    Math.abs(m.x_off) < 0.001 &&
    Math.abs(m.norm_w - 1) < 0.001
  );
}

function installAtlasCameraBounds() {
  if (atlasCameraPatched) return;

  if (typeof canvas._constrainView !== "function") {
    console.warn("World Atlas: camera constraints unavailable.");
    return;
  }

  const original = canvas._constrainView;

  canvas._constrainView = function (position = {}) {
    const view = original.call(this, position);

    if (this.scene?.name !== WORLD_ATLAS_SCENE) {
      return view;
    }

    const map = getAtlasMapRect();

    if (!(map.width > 0 && map.height > 0)) {
      return view;
    }

    const screenW =
      this.app?.renderer?.screen?.width ??
      window.innerWidth;

    const screenH =
      this.app?.renderer?.screen?.height ??
      window.innerHeight;

    const minScale = Math.max(
      screenW / map.width,
      screenH / map.height
    );

    const scale = Math.max(
      view.scale,
      minScale
    );

    const halfW = Math.min(
      map.width / 2,
      screenW / (scale * 2)
    );

    const halfH = Math.min(
      map.height / 2,
      screenH / (scale * 2)
    );

    const requestedX =
      Number.isFinite(position.x)
        ? position.x
        : view.x;

    const requestedY =
      Number.isFinite(position.y)
        ? position.y
        : view.y;

    const x = atlasWrapX()
      ? map.x + atlasMod(
          requestedX - map.x,
          map.width
        )
      : Math.max(
          map.x + halfW,
          Math.min(
            map.x + map.width - halfW,
            requestedX
          )
        );

    const y = Math.max(
      map.y + halfH,
      Math.min(
        map.y + map.height - halfH,
        requestedY
      )
    );

    return {
      ...view,
      x,
      y,
      scale
    };
  };

  atlasCameraPatched = true;
}

Hooks.on("canvasReady", () => {
  if (canvas.scene?.name !== WORLD_ATLAS_SCENE) {
    return;
  }

  installAtlasCameraBounds();
  canvas.pan({});
});

Hooks.once("init", () => {
  game.worldAtlas = atlas;
  CONFIG.Canvas.maxZoom = 128;
});

Hooks.once("ready", async () => {
  await atlas.loadData();
  if (canvas.ready) atlas.mountToCanvas();
});

Hooks.on("canvasReady", () => {
  if (atlas.vectors) atlas.mountToCanvas();
});

for (const event of [
  "drawToken",
  "refreshToken",
  "controlToken",
  "drawWall",
  "refreshWall",
  "controlWall"
]) {
  Hooks.on(event, () => {
      atlas.schedulePlaceableCulling();
  });
}

Hooks.on("canvasTearDown", () => {
  atlas.restorePlaceableCulling();

  atlas.terrainDetail?.destroy();
  atlas.terrainDetail = null;
});

Hooks.on("preUpdateToken", (tokenDoc, change) => {
  return;
  if ((change.x === undefined && change.y === undefined) || !atlas.elevGrid) return;
  const oldElev = atlas.getElevationAt(tokenDoc.x, tokenDoc.y);
  const newX = change.x ?? tokenDoc.x;
  const newY = change.y ?? tokenDoc.y;
  const newElev = atlas.getElevationAt(newX, newY);

  const deltaZ = newElev - oldElev;
  const dist2D = (Math.hypot(newX - tokenDoc.x, newY - tokenDoc.y) / canvas.scene.dimensions.size) * 5;

  const currentOffset = (tokenDoc.elevation || 0) - oldElev;
  change.elevation = newElev + Math.max(0, currentOffset);

  if (dist2D > 0 && Math.abs(deltaZ) > dist2D) {
    ui.notifications.info(`Steep Terrain: ${deltaZ > 0 ? "+" : ""}${deltaZ} ft elevation change over ${Math.round(dist2D)} ft.`);
  }
});

