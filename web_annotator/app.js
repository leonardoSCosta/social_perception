(() => {
  "use strict";

  const ZONE_COLORS = {
    corridor_wide: { fill: "rgba(168, 85, 247, 0.20)", stroke: "#9333ea", arrow: "#9333ea", label: "Corredor Largo" },
    corridor_narrow: { fill: "rgba(239, 68, 68, 0.20)", stroke: "#dc2626", arrow: "#dc2626", label: "Corredor Estreito" },
    hall: { fill: "rgba(59, 130, 246, 0.18)", stroke: "#2563eb", arrow: "#2563eb", label: "Hall" },
    elevator_hall: { fill: "rgba(14, 165, 233, 0.22)", stroke: "#0284c7", arrow: "#0284c7", label: "Hall Elevadores" },
    room: { fill: "rgba(34, 197, 94, 0.16)", stroke: "#16a34a", arrow: "#16a34a", label: "Sala" },
    open: { fill: "rgba(148, 163, 184, 0.15)", stroke: "#64748b", arrow: "#64748b", label: "Área Aberta" },
  };

  const AFF_COLORS = {
    chairs: { fill: "rgba(45, 212, 191, 0.32)", stroke: "#0d9488", label: "Cadeiras" },
    tables: { fill: "rgba(217, 134, 70, 0.32)", stroke: "#b45309", label: "Mesas" },
    vending_machine: { fill: "rgba(245, 158, 11, 0.32)", stroke: "#d97706", label: "Vending" },
    elevator: { fill: "rgba(56, 189, 248, 0.30)", stroke: "#0284c7", label: "Elevador" },
    reception: { fill: "rgba(244, 114, 182, 0.28)", stroke: "#db2777", label: "Recepção" },
    coffee: { fill: "rgba(161, 98, 7, 0.32)", stroke: "#854d0e", label: "Café" },
    custom: { fill: "rgba(129, 140, 248, 0.28)", stroke: "#4f46e5", label: "Custom" },
  };

  const state = {
    mapInfo: null,
    mapImage: null,
    bgSource: "map",
    semantics: null,
    iconsCatalog: [],
    iconImages: {},
    activeTool: "select",
    activeIconFile: "",
    toolCfg: {
      zone_type: "corridor_wide",
      corridor_width_m: 2.0,
      portal_trigger_radius_m: 1.5,
      bc_alert_radius_m: 2.5,
      int_mode: "R/U",
      int_critical: false,
      int_radius_m: 0.8,
      aff_category: "chairs",
      aff_mode: "rect",
      icon_size_m: 0.9,
    },
    layers: {
      zones: true,
      portals: true,
      blind_corners: true,
      interactive_elements: true,
      affordances: true,
      icons: true,
    },
    showGrid: true,
    view: { x: 40, y: 40, scale: 1.0 },
    selection: null, // { layer, index }
    draft: [], // array of map [x, y] points
    mouseMap: [0, 0],
    mousePx: [0, 0],
    panning: false,
    spaceDown: false,
    panStart: { x: 0, y: 0, vx: 0, vy: 0 },
    drag: null, // { kind, layer, index, subIndex, offset }
    undoStack: [],
    redoStack: [],
    dirty: false,
    counters: {},
  };

  const el = {
    mapSelect: document.getElementById("mapSelect"),
    bgSelect: document.getElementById("bgSelect"),
    btnUndo: document.getElementById("btnUndo"),
    btnRedo: document.getElementById("btnRedo"),
    btnFit: document.getElementById("btnFit"),
    btnSave: document.getElementById("btnSave"),
    btnExportSvg: document.getElementById("btnExportSvg"),
    chkGrid: document.getElementById("chkGrid"),
    saveBadge: document.getElementById("saveBadge"),
    toolButtons: document.getElementById("toolButtons"),
    toolOptions: document.getElementById("toolOptions"),
    toolHint: document.getElementById("toolHint"),
    iconGallery: document.getElementById("iconGallery"),
    iconUploadInput: document.getElementById("iconUploadInput"),
    inspectorBody: document.getElementById("inspectorBody"),
    entityList: document.getElementById("entityList"),
    entityCount: document.getElementById("entityCount"),
    statusCoord: document.getElementById("statusCoord"),
    statusZoom: document.getElementById("statusZoom"),
    statusFile: document.getElementById("statusFile"),
    canvasWrap: document.getElementById("canvasWrap"),
    canvas: document.getElementById("mapCanvas"),
  };
  const ctx = el.canvas.getContext("2d");

  function setBadge(text, cls = "") {
    el.saveBadge.textContent = text;
    el.saveBadge.className = "badge " + cls;
  }

  function markDirty() {
    state.dirty = true;
    setBadge("Não salvo", "dirty");
  }

  function snapshot() {
    return JSON.stringify(state.semantics);
  }

  function pushUndo() {
    if (!state.semantics) return;
    state.undoStack.push(snapshot());
    if (state.undoStack.length > 60) state.undoStack.shift();
    state.redoStack = [];
    markDirty();
  }

  function undo() {
    if (!state.undoStack.length) return;
    state.redoStack.push(snapshot());
    state.semantics = JSON.parse(state.undoStack.pop());
    state.selection = null;
    markDirty();
    refreshInspector();
    refreshEntityList();
    render();
  }

  function redo() {
    if (!state.redoStack.length) return;
    state.undoStack.push(snapshot());
    state.semantics = JSON.parse(state.redoStack.pop());
    state.selection = null;
    markDirty();
    refreshInspector();
    refreshEntityList();
    render();
  }

  function nextId(prefix) {
    state.counters[prefix] = (state.counters[prefix] || 0) + 1;
    const allIds = new Set();
    for (const k of ["zones", "portals", "blind_corners", "interactive_elements", "affordances", "icons"]) {
      for (const item of state.semantics[k] || []) allIds.add(item.id);
    }
    while (allIds.has(`${prefix}_${String(state.counters[prefix]).padStart(2, "0")}`)) {
      state.counters[prefix]++;
    }
    return `${prefix}_${String(state.counters[prefix]).padStart(2, "0")}`;
  }

  // Exact ROS map_server coordinate transforms
  function pixelToMap(u, v) {
    const { resolution: res, origin, height: H } = state.mapInfo;
    const [ox, oy, oyaw] = origin;
    const lx = (u + 0.5) * res;
    const ly = (H - v - 0.5) * res;
    const c = Math.cos(oyaw), s = Math.sin(oyaw);
    return [ox + c * lx - s * ly, oy + s * lx + c * ly];
  }

  function mapToPixel(x, y) {
    const { resolution: res, origin, height: H } = state.mapInfo;
    const [ox, oy, oyaw] = origin;
    const dx = x - ox, dy = y - oy;
    const c = Math.cos(oyaw), s = Math.sin(oyaw);
    const lx = c * dx + s * dy;
    const ly = -s * dx + c * dy;
    return [lx / res - 0.5, H - ly / res - 0.5];
  }

  function screenToMap(sx, sy) {
    const u = (sx - state.view.x) / state.view.scale;
    const v = (sy - state.view.y) / state.view.scale;
    state.mousePx = [u, v];
    return pixelToMap(u, v);
  }

  function mapToScreen(x, y) {
    const [u, v] = mapToPixel(x, y);
    return [u * state.view.scale + state.view.x, v * state.view.scale + state.view.y];
  }

  function dist2D(a, b) {
    return Math.hypot(a[0] - b[0], a[1] - b[1]);
  }

  function pointToSegDist(p, a, b) {
    const abx = b[0] - a[0], aby = b[1] - a[1];
    const len2 = abx * abx + aby * aby;
    if (len2 < 1e-12) return dist2D(p, a);
    const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2));
    return Math.hypot(p[0] - (a[0] + t * abx), p[1] - (a[1] + t * aby));
  }

  function pointInPoly(p, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1];
      const xj = poly[j][0], yj = poly[j][1];
      const intersect = (yi > p[1]) !== (yj > p[1]) &&
        p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi + 1e-12) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function polyCentroid(poly) {
    let sx = 0, sy = 0;
    for (const p of poly) { sx += p[0]; sy += p[1]; }
    return [sx / poly.length, sy / poly.length];
  }

  function resizeCanvas() {
    const r = el.canvasWrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    el.canvas.width = Math.max(1, Math.floor(r.width * dpr));
    el.canvas.height = Math.max(1, Math.floor(r.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    render();
  }

  function fitMapToView() {
    if (!state.mapImage) return;
    const r = el.canvasWrap.getBoundingClientRect();
    const sx = (r.width - 40) / state.mapImage.width;
    const sy = (r.height - 40) / state.mapImage.height;
    const scale = Math.max(0.1, Math.min(sx, sy));
    state.view.scale = scale;
    state.view.x = (r.width - state.mapImage.width * scale) / 2;
    state.view.y = (r.height - state.mapImage.height * scale) / 2;
    el.statusZoom.textContent = `Zoom: ${Math.round(scale * 100)}%`;
    render();
  }

  function rectFromThreeClicks(p1, p2, p3) {
    const ex = p2[0] - p1[0], ey = p2[1] - p1[1];
    const len = Math.hypot(ex, ey);
    if (len < 1e-4) return null;
    const nx = -ey / len, ny = ex / len;
    const depth = (p3[0] - p1[0]) * nx + (p3[1] - p1[1]) * ny;
    return [p1, p2, [p2[0] + nx * depth, p2[1] + ny * depth], [p1[0] + nx * depth, p1[1] + ny * depth]];
  }

  function getHints() {
    switch (state.activeTool) {
      case "select": return "Clique para selecionar. Arraste vértices/alças. Espaço+arrastar: Pan. Delete: remover.";
      case "zone": return "Zona (Polígono): clique nos vértices. Duplo-clique ou Enter fecha o polígono. Esc cancela.";
      case "zone_arrow": return "Seta da Zona: clique no início e depois no fim da seta dentro da zona selecionada (ou sobre uma zona).";
      case "portal_free": return "Portal Livre (R/U): clique no ponto inicial e no ponto final da porta.";
      case "portal_restricted": return "Portal Restrito (U/R-perm): clique no ponto inicial e no ponto final da porta.";
      case "blind_corner": return "Blind Corner (L): 3 cliques — (1) ponta do braço 1 → (2) vértice da esquina → (3) ponta do braço 2.";
      case "interactive": return "Elemento Interativo: clique no mapa para posicionar (configure R/U, U ou Crítico *).";
      case "affordance":
        return state.toolCfg.aff_mode === "rect"
          ? "Affordance (Retângulo): 3 cliques — (1) canto 1 → (2) canto 2 → (3) profundidade."
          : "Affordance (Polígono): clique nos vértices. Duplo-clique ou Enter fecha.";
      case "icon": return "Ícone (.png): escolha um ícone na galeria e clique no mapa para posicionar.";
      default: return "";
    }
  }

  function renderToolOptions() {
    const t = state.activeTool;
    let html = "";
    if (t === "zone") {
      html = `
        <div class="field-row"><label>Tipo de Zona</label>
          <select id="optZoneType">
            ${Object.entries(ZONE_COLORS).map(([k, v]) =>
              `<option value="${k}" ${state.toolCfg.zone_type === k ? "selected" : ""}>${v.label} (${k})</option>`
            ).join("")}
          </select>
        </div>
        <div class="field-row"><label>Largura nominal (m)</label>
          <input type="number" step="0.1" min="0.5" id="optZoneWidth" value="${state.toolCfg.corridor_width_m}"/>
        </div>`;
    } else if (t === "portal_free" || t === "portal_restricted") {
      html = `
        <div class="field-row"><label>Raio de disparo (m)</label>
          <input type="number" step="0.1" min="0.3" id="optPortalRadius" value="${state.toolCfg.portal_trigger_radius_m}"/>
        </div>`;
    } else if (t === "blind_corner") {
      html = `
        <div class="field-row"><label>Raio de alerta (m)</label>
          <input type="number" step="0.1" min="0.5" id="optBcRadius" value="${state.toolCfg.bc_alert_radius_m}"/>
        </div>`;
    } else if (t === "interactive") {
      html = `
        <div class="field-row"><label>Modo de interação</label>
          <select id="optIntMode">
            <option value="R/U" ${state.toolCfg.int_mode === "R/U" ? "selected" : ""}>R/U (Robô e Usuário)</option>
            <option value="U" ${state.toolCfg.int_mode === "U" ? "selected" : ""}>U (Apenas Usuário)</option>
          </select>
        </div>
        <label class="inline-check"><input type="checkbox" id="optIntCritical" ${state.toolCfg.int_critical ? "checked" : ""}/> Interação crítica (*)</label>
        <div class="field-row"><label>Raio de interação (m)</label>
          <input type="number" step="0.1" min="0.2" id="optIntRadius" value="${state.toolCfg.int_radius_m}"/>
        </div>`;
    } else if (t === "affordance") {
      html = `
        <div class="field-row"><label>Categoria</label>
          <select id="optAffCat">
            ${Object.entries(AFF_COLORS).map(([k, v]) =>
              `<option value="${k}" ${state.toolCfg.aff_category === k ? "selected" : ""}>${v.label}</option>`
            ).join("")}
          </select>
        </div>
        <div class="field-row"><label>Modo de desenho</label>
          <select id="optAffMode">
            <option value="rect" ${state.toolCfg.aff_mode === "rect" ? "selected" : ""}>Retângulo rotacionável (3 cliques)</option>
            <option value="poly" ${state.toolCfg.aff_mode === "poly" ? "selected" : ""}>Polígono livre</option>
          </select>
        </div>`;
    } else if (t === "icon") {
      html = `
        <div class="field-row"><label>Tamanho inicial (m)</label>
          <input type="number" step="0.1" min="0.2" id="optIconSize" value="${state.toolCfg.icon_size_m}"/>
        </div>`;
    }
    el.toolOptions.innerHTML = html;
    el.toolHint.textContent = getHints();

    const bind = (id, fn) => { const n = document.getElementById(id); if (n) n.addEventListener("change", fn); };
    bind("optZoneType", (e) => state.toolCfg.zone_type = e.target.value);
    bind("optZoneWidth", (e) => state.toolCfg.corridor_width_m = parseFloat(e.target.value) || 2.0);
    bind("optPortalRadius", (e) => state.toolCfg.portal_trigger_radius_m = parseFloat(e.target.value) || 1.5);
    bind("optBcRadius", (e) => state.toolCfg.bc_alert_radius_m = parseFloat(e.target.value) || 2.5);
    bind("optIntMode", (e) => state.toolCfg.int_mode = e.target.value);
    bind("optIntCritical", (e) => state.toolCfg.int_critical = e.target.checked);
    bind("optIntRadius", (e) => state.toolCfg.int_radius_m = parseFloat(e.target.value) || 0.8);
    bind("optAffCat", (e) => state.toolCfg.aff_category = e.target.value);
    bind("optAffMode", (e) => { state.toolCfg.aff_mode = e.target.value; state.draft = []; el.toolHint.textContent = getHints(); render(); });
    bind("optIconSize", (e) => state.toolCfg.icon_size_m = parseFloat(e.target.value) || 0.9);
  }

  function setTool(tool) {
    state.activeTool = tool;
    state.draft = [];
    for (const btn of el.toolButtons.querySelectorAll("button")) {
      btn.classList.toggle("active", btn.dataset.tool === tool);
    }
    renderToolOptions();
    render();
  }

  function renderIconGallery() {
    el.iconGallery.innerHTML = "";
    for (const ic of state.iconsCatalog) {
      const tile = document.createElement("div");
      tile.className = "icon-tile" + (state.activeIconFile === ic.file ? " selected" : "");
      tile.title = ic.label;
      tile.innerHTML = `<img src="${ic.url}" alt="${ic.label}"/><span>${ic.label}</span>`;
      tile.addEventListener("click", () => {
        state.activeIconFile = ic.file;
        renderIconGallery();
        if (state.activeTool !== "icon") setTool("icon");
      });
      el.iconGallery.appendChild(tile);
    }
  }

  function ensureIconLoaded(iconFile) {
    if (state.iconImages[iconFile]) return state.iconImages[iconFile];
    const meta = state.iconsCatalog.find((c) => c.file === iconFile);
    const url = meta ? meta.url : `/api/icons/file/${iconFile}`;
    const img = new Image();
    img.onload = () => render();
    img.src = url;
    state.iconImages[iconFile] = img;
    return img;
  }

  function hitTestHandles(sx, sy) {
    if (!state.selection || !state.semantics) return null;
    const { layer, index } = state.selection;
    const item = state.semantics[layer]?.[index];
    if (!item) return null;
    const rHit = 10;

    if (layer === "zones" || layer === "affordances") {
      for (let i = 0; i < item.polygon.length; i++) {
        const [px, py] = mapToScreen(...item.polygon[i]);
        if (Math.hypot(sx - px, sy - py) <= rHit) {
          return { kind: "poly_vertex", layer, index, subIndex: i };
        }
      }
      if (layer === "zones" && item.has_flow_arrow) {
        const [s1x, s1y] = mapToScreen(...item.flow_start);
        const [s2x, s2y] = mapToScreen(...item.flow_end);
        if (Math.hypot(sx - s1x, sy - s1y) <= rHit) return { kind: "flow_start", layer, index };
        if (Math.hypot(sx - s2x, sy - s2y) <= rHit) return { kind: "flow_end", layer, index };
      }
    } else if (layer === "portals") {
      const [p1x, p1y] = mapToScreen(...item.p1);
      const [p2x, p2y] = mapToScreen(...item.p2);
      if (Math.hypot(sx - p1x, sy - p1y) <= rHit) return { kind: "portal_p1", layer, index };
      if (Math.hypot(sx - p2x, sy - p2y) <= rHit) return { kind: "portal_p2", layer, index };
    } else if (layer === "blind_corners") {
      for (const k of ["vertex", "arm1_end", "arm2_end"]) {
        const [px, py] = mapToScreen(...item[k]);
        if (Math.hypot(sx - px, sy - py) <= rHit) return { kind: "bc_pt", layer, index, subKey: k };
      }
    } else if (layer === "interactive_elements") {
      const [px, py] = mapToScreen(...item.position);
      if (Math.hypot(sx - px, sy - py) <= rHit + 4) return { kind: "elem_pos", layer, index };
    } else if (layer === "icons") {
      const handles = getIconHandleScreenCoords(item);
      if (Math.hypot(sx - handles.rot[0], sy - handles.rot[1]) <= rHit) {
        return { kind: "icon_rot", layer, index };
      }
      if (Math.hypot(sx - handles.scale[0], sy - handles.scale[1]) <= rHit) {
        return { kind: "icon_scale", layer, index };
      }
      const [cx, cy] = mapToScreen(...item.position);
      const half = Math.max(14, (Math.max(item.width_m, item.height_m) / state.mapInfo.resolution) * state.view.scale * 0.5);
      if (Math.hypot(sx - cx, sy - cy) <= half) {
        return { kind: "icon_move", layer, index };
      }
    }
    return null;
  }

  function getIconHandleScreenCoords(ic) {
    const [cx, cy] = mapToScreen(...ic.position);
    const ppm = state.view.scale / state.mapInfo.resolution;
    const hw = (ic.width_m * ppm) / 2;
    const hh = (ic.height_m * ppm) / 2;
    const a = -ic.yaw_rad; // canvas Y is downward
    const ca = Math.cos(a), sa = Math.sin(a);
    const toScr = (lx, ly) => [cx + ca * lx - sa * ly, cy + sa * lx + ca * ly];
    return {
      center: [cx, cy],
      rot: toScr(0, -(hh + 20)),
      scale: toScr(hw, hh),
    };
  }

  function hitTestEntity(mp, sx, sy) {
    if (!state.semantics) return null;
    if (state.layers.icons) {
      for (let i = state.semantics.icons.length - 1; i >= 0; i--) {
        const ic = state.semantics.icons[i];
        const [cx, cy] = mapToScreen(...ic.position);
        const rad = Math.max(14, (Math.max(ic.width_m, ic.height_m) / state.mapInfo.resolution) * state.view.scale * 0.5);
        if (Math.hypot(sx - cx, sy - cy) <= rad) return { layer: "icons", index: i };
      }
    }
    if (state.layers.interactive_elements) {
      for (let i = state.semantics.interactive_elements.length - 1; i >= 0; i--) {
        const [px, py] = mapToScreen(...state.semantics.interactive_elements[i].position);
        if (Math.hypot(sx - px, sy - py) <= 13) return { layer: "interactive_elements", index: i };
      }
    }
    if (state.layers.blind_corners) {
      for (let i = state.semantics.blind_corners.length - 1; i >= 0; i--) {
        const bc = state.semantics.blind_corners[i];
        const [vx, vy] = mapToScreen(...bc.vertex);
        const [a1x, a1y] = mapToScreen(...bc.arm1_end);
        const [a2x, a2y] = mapToScreen(...bc.arm2_end);
        if (pointToSegDist([sx, sy], [vx, vy], [a1x, a1y]) <= 10 ||
            pointToSegDist([sx, sy], [vx, vy], [a2x, a2y]) <= 10) {
          return { layer: "blind_corners", index: i };
        }
      }
    }
    if (state.layers.portals) {
      for (let i = state.semantics.portals.length - 1; i >= 0; i--) {
        const p = state.semantics.portals[i];
        const [p1x, p1y] = mapToScreen(...p.p1);
        const [p2x, p2y] = mapToScreen(...p.p2);
        if (pointToSegDist([sx, sy], [p1x, p1y], [p2x, p2y]) <= 10) {
          return { layer: "portals", index: i };
        }
      }
    }
    if (state.layers.affordances) {
      for (let i = state.semantics.affordances.length - 1; i >= 0; i--) {
        if (pointInPoly(mp, state.semantics.affordances[i].polygon)) {
          return { layer: "affordances", index: i };
        }
      }
    }
    if (state.layers.zones) {
      for (let i = state.semantics.zones.length - 1; i >= 0; i--) {
        if (pointInPoly(mp, state.semantics.zones[i].polygon)) {
          return { layer: "zones", index: i };
        }
      }
    }
    return null;
  }

  function finishDraft() {
    if (!state.semantics) return;
    if (state.activeTool === "zone" && state.draft.length >= 3) {
      pushUndo();
      const id = nextId("zone");
      state.semantics.zones.push({
        id,
        label: id,
        zone_type: state.toolCfg.zone_type,
        corridor_width_m: state.toolCfg.corridor_width_m,
        polygon: state.draft.map((p) => [round4(p[0]), round4(p[1])]),
        has_flow_arrow: false,
      });
      state.selection = { layer: "zones", index: state.semantics.zones.length - 1 };
    } else if (state.activeTool === "affordance" && state.toolCfg.aff_mode === "poly" && state.draft.length >= 3) {
      pushUndo();
      const id = nextId("aff");
      state.semantics.affordances.push({
        id,
        label: id,
        category: state.toolCfg.aff_category,
        linked_element_id: "",
        polygon: state.draft.map((p) => [round4(p[0]), round4(p[1])]),
      });
      state.selection = { layer: "affordances", index: state.semantics.affordances.length - 1 };
    }
    state.draft = [];
    refreshInspector();
    refreshEntityList();
    render();
  }

  function round4(v) { return Math.round(v * 10000) / 10000; }

  function deleteSelected() {
    if (!state.selection || !state.semantics) return;
    const { layer, index } = state.selection;
    if (!state.semantics[layer] || index >= state.semantics[layer].length) return;
    pushUndo();
    state.semantics[layer].splice(index, 1);
    state.selection = null;
    refreshInspector();
    refreshEntityList();
    render();
  }

  function drawArrow(x1, y1, x2, y2, color, width = 3) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 1e-4) return;
    const ang = Math.atan2(dy, dx);
    const head = 10;
    const inset = Math.min(head * 0.7, len * 0.45);
    const ux = dx / len, uy = dy / len;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1 + ux * inset, y1 + uy * inset);
    ctx.lineTo(x2 - ux * inset, y2 - uy * inset);
    ctx.stroke();

    // Ponta em (x2, y2)
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(ang - 0.45), y2 - head * Math.sin(ang - 0.45));
    ctx.lineTo(x2 - head * Math.cos(ang + 0.45), y2 - head * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();

    // Ponta oposta em (x1, y1) — fluxo bidirecional
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 + head * Math.cos(ang - 0.45), y1 + head * Math.sin(ang - 0.45));
    ctx.lineTo(x1 + head * Math.cos(ang + 0.45), y1 + head * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function escapeXml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function imageToDataUrl(img) {
    if (!img || !img.complete || img.naturalWidth === 0) return "";
    const off = document.createElement("canvas");
    off.width = img.naturalWidth;
    off.height = img.naturalHeight;
    off.getContext("2d").drawImage(img, 0, 0);
    return off.toDataURL("image/png");
  }

  function svgBidirectionalArrow(x1, y1, x2, y2, color, width = 2.5) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 1e-4) return "";
    const ang = Math.atan2(dy, dx);
    const head = 9;
    const inset = Math.min(head * 0.7, len * 0.45);
    const ux = dx / len, uy = dy / len;
    const p2a = `${(x2 - head * Math.cos(ang - 0.45)).toFixed(2)},${(y2 - head * Math.sin(ang - 0.45)).toFixed(2)}`;
    const p2b = `${(x2 - head * Math.cos(ang + 0.45)).toFixed(2)},${(y2 - head * Math.sin(ang + 0.45)).toFixed(2)}`;
    const p1a = `${(x1 + head * Math.cos(ang - 0.45)).toFixed(2)},${(y1 + head * Math.sin(ang - 0.45)).toFixed(2)}`;
    const p1b = `${(x1 + head * Math.cos(ang + 0.45)).toFixed(2)},${(y1 + head * Math.sin(ang + 0.45)).toFixed(2)}`;
    return [
      `<line x1="${(x1 + ux * inset).toFixed(2)}" y1="${(y1 + uy * inset).toFixed(2)}" x2="${(x2 - ux * inset).toFixed(2)}" y2="${(y2 - uy * inset).toFixed(2)}" stroke="${color}" stroke-width="${width}"/>`,
      `<polygon points="${x2.toFixed(2)},${y2.toFixed(2)} ${p2a} ${p2b}" fill="${color}"/>`,
      `<polygon points="${x1.toFixed(2)},${y1.toFixed(2)} ${p1a} ${p1b}" fill="${color}"/>`,
    ].join("");
  }

  function exportSvg() {
    if (!state.mapImage || !state.mapInfo || !state.semantics) return;
    const W = state.mapImage.naturalWidth || state.mapImage.width;
    const H = state.mapImage.naturalHeight || state.mapImage.height;
    const ppm = 1.0 / state.mapInfo.resolution;
    const parts = [
      `<?xml version="1.0" encoding="UTF-8"?>`,
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="sans-serif">`,
      `<rect width="${W}" height="${H}" fill="#ffffff"/>`,
    ];

    const mapDataUrl = imageToDataUrl(state.mapImage);
    if (mapDataUrl) {
      parts.push(`<image href="${mapDataUrl}" x="0" y="0" width="${W}" height="${H}" style="image-rendering: pixelated;"/>`);
    }

    // 1. Zones
    if (state.layers.zones) {
      parts.push(`<g id="zones">`);
      for (const z of state.semantics.zones || []) {
        const style = ZONE_COLORS[z.zone_type] || ZONE_COLORS.open;
        const ptsStr = z.polygon.map((pt) => {
          const [x, y] = mapToPixel(...pt);
          return `${x.toFixed(2)},${y.toFixed(2)}`;
        }).join(" ");
        parts.push(`<polygon points="${ptsStr}" fill="${style.fill}" stroke="${style.stroke}" stroke-width="1.5"/>`);
        if (z.has_flow_arrow && z.flow_start && z.flow_end) {
          const [x1, y1] = mapToPixel(...z.flow_start);
          const [x2, y2] = mapToPixel(...z.flow_end);
          parts.push(svgBidirectionalArrow(x1, y1, x2, y2, style.arrow, 2.5));
        }
        const [cx, cy] = mapToPixel(...polyCentroid(z.polygon));
        parts.push(`<text x="${cx.toFixed(2)}" y="${(cy - 4).toFixed(2)}" font-size="11" font-weight="600" text-anchor="middle" fill="#111111">${escapeXml(z.label)}</text>`);
      }
      parts.push(`</g>`);
    }

    // 2. Affordances
    if (state.layers.affordances) {
      parts.push(`<g id="affordances">`);
      for (const aff of state.semantics.affordances || []) {
        const style = AFF_COLORS[aff.category] || AFF_COLORS.custom;
        const ptsStr = aff.polygon.map((pt) => {
          const [x, y] = mapToPixel(...pt);
          return `${x.toFixed(2)},${y.toFixed(2)}`;
        }).join(" ");
        parts.push(`<polygon points="${ptsStr}" fill="${style.fill}" stroke="${style.stroke}" stroke-width="1.5"/>`);
        const [cx, cy] = mapToPixel(...polyCentroid(aff.polygon));
        parts.push(`<text x="${cx.toFixed(2)}" y="${(cy + 3).toFixed(2)}" font-size="10" text-anchor="middle" fill="#111111">${escapeXml(aff.label)}</text>`);
      }
      parts.push(`</g>`);
    }

    // 3. Icons
    if (state.layers.icons) {
      parts.push(`<g id="icons">`);
      for (const ic of state.semantics.icons || []) {
        const [cx, cy] = mapToPixel(...ic.position);
        const wPx = ic.width_m * ppm;
        const hPx = ic.height_m * ppm;
        const deg = -ic.yaw_rad * 180 / Math.PI;
        const opacity = ic.opacity ?? 1.0;
        const iconUrl = imageToDataUrl(state.iconImages[ic.icon_file]);
        const transform = `translate(${cx.toFixed(2)} ${cy.toFixed(2)}) rotate(${deg.toFixed(2)})`;
        if (iconUrl) {
          parts.push(`<image href="${iconUrl}" x="${(-wPx / 2).toFixed(2)}" y="${(-hPx / 2).toFixed(2)}" width="${wPx.toFixed(2)}" height="${hPx.toFixed(2)}" opacity="${opacity}" transform="${transform}"/>`);
        } else {
          parts.push(`<rect x="${(-wPx / 2).toFixed(2)}" y="${(-hPx / 2).toFixed(2)}" width="${wPx.toFixed(2)}" height="${hPx.toFixed(2)}" fill="none" stroke="#60a5fa" stroke-width="1.5" opacity="${opacity}" transform="${transform}"/>`);
        }
      }
      parts.push(`</g>`);
    }

    // 4. Portals
    if (state.layers.portals) {
      parts.push(`<g id="portals">`);
      for (const p of state.semantics.portals || []) {
        const col = p.portal_type === "restricted" ? "#ef4444" : "#22c55e";
        const [x1, y1] = mapToPixel(...p.p1);
        const [x2, y2] = mapToPixel(...p.p2);
        const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
        parts.push(`<line x1="${x1.toFixed(2)}" y1="${y1.toFixed(2)}" x2="${x2.toFixed(2)}" y2="${y2.toFixed(2)}" stroke="${col}" stroke-width="3"/>`);
        parts.push(`<rect x="${(x1 - 4).toFixed(2)}" y="${(y1 - 4).toFixed(2)}" width="8" height="8" fill="${col}"/>`);
        parts.push(`<rect x="${(x2 - 4).toFixed(2)}" y="${(y2 - 4).toFixed(2)}" width="8" height="8" fill="${col}"/>`);
        parts.push(`<text x="${mx.toFixed(2)}" y="${(my - 7).toFixed(2)}" font-size="10" text-anchor="middle" fill="#111111">${escapeXml(p.label)}</text>`);
      }
      parts.push(`</g>`);
    }

    // 5. Blind Corners
    if (state.layers.blind_corners) {
      parts.push(`<g id="blind_corners">`);
      for (const bc of state.semantics.blind_corners || []) {
        const [vx, vy] = mapToPixel(...bc.vertex);
        const [a1x, a1y] = mapToPixel(...bc.arm1_end);
        const [a2x, a2y] = mapToPixel(...bc.arm2_end);
        const rPx = bc.alert_radius_m * ppm;
        parts.push(`<circle cx="${vx.toFixed(2)}" cy="${vy.toFixed(2)}" r="${rPx.toFixed(2)}" fill="rgba(249,115,22,0.08)" stroke="rgba(249,115,22,0.35)" stroke-width="1" stroke-dasharray="4 4"/>`);
        parts.push(`<polyline points="${a1x.toFixed(2)},${a1y.toFixed(2)} ${vx.toFixed(2)},${vy.toFixed(2)} ${a2x.toFixed(2)},${a2y.toFixed(2)}" fill="none" stroke="#f97316" stroke-width="3" stroke-dasharray="7 5"/>`);
        parts.push(`<text x="${(vx + 8).toFixed(2)}" y="${(vy - 6).toFixed(2)}" font-size="10" font-weight="700" fill="#ea580c">${escapeXml(bc.label)}</text>`);
      }
      parts.push(`</g>`);
    }

    // 6. Interactive Elements
    if (state.layers.interactive_elements) {
      parts.push(`<g id="interactive_elements">`);
      for (const ie of state.semantics.interactive_elements || []) {
        const [px, py] = mapToPixel(...ie.position);
        const col = ie.interaction_mode === "R/U" ? "#22c55e" : "#eab308";
        parts.push(`<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="7" fill="${col}" stroke="#111827" stroke-width="1.5"/>`);
        if (ie.critical) {
          parts.push(`<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="11" fill="none" stroke="#ef4444" stroke-width="1.5"/>`);
          parts.push(`<text x="${px.toFixed(2)}" y="${(py + 5).toFixed(2)}" font-size="14" font-weight="700" font-family="monospace" text-anchor="middle" fill="#111827">*</text>`);
        }
        parts.push(`<text x="${px.toFixed(2)}" y="${(py - 14).toFixed(2)}" font-size="10" text-anchor="middle" fill="#111111">${escapeXml(ie.label)}</text>`);
      }
      parts.push(`</g>`);
    }

    parts.push(`</svg>`);
    const blob = new Blob([parts.join("\n")], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.download = `${state.mapInfo.map_name}_annotated.svg`;
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function drawGrid() {
    if (!state.showGrid || !state.mapInfo) return;
    const r = el.canvasWrap.getBoundingClientRect();
    const pMin = screenToMap(0, r.height);
    const pMax = screenToMap(r.width, 0);
    const x0 = Math.floor(Math.min(pMin[0], pMax[0]));
    const x1 = Math.ceil(Math.max(pMin[0], pMax[0]));
    const y0 = Math.floor(Math.min(pMin[1], pMax[1]));
    const y1 = Math.ceil(Math.max(pMin[1], pMax[1]));
    const step = (x1 - x0) > 60 ? 5 : 1;
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    for (let x = Math.floor(x0 / step) * step; x <= x1; x += step) {
      const a = mapToScreen(x, y0), b = mapToScreen(x, y1);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    for (let y = Math.floor(y0 / step) * step; y <= y1; y += step) {
      const a = mapToScreen(x0, y), b = mapToScreen(x1, y);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    ctx.restore();
  }

  function renderToContext(targetCtx, width, height, forExport = false) {
    targetCtx.fillStyle = forExport ? "#ffffff" : "#0d1117";
    targetCtx.fillRect(0, 0, width, height);
    if (!state.mapImage || !state.mapInfo) return;

    targetCtx.save();
    if (!forExport) {
      targetCtx.translate(state.view.x, state.view.y);
      targetCtx.scale(state.view.scale, state.view.scale);
      targetCtx.imageSmoothingEnabled = state.view.scale < 2.0;
    }
    targetCtx.drawImage(state.mapImage, 0, 0);
    targetCtx.restore();

    const toScr = forExport ? (x, y) => mapToPixel(x, y) : mapToScreen;
    const ppm = (forExport ? 1.0 : state.view.scale) / state.mapInfo.resolution;

    if (!forExport) drawGrid();
    if (!state.semantics) return;

    // 1. Zones
    if (state.layers.zones) {
      state.semantics.zones.forEach((z, idx) => {
        const style = ZONE_COLORS[z.zone_type] || ZONE_COLORS.open;
        const sel = !forExport && state.selection?.layer === "zones" && state.selection?.index === idx;
        targetCtx.save();
        targetCtx.beginPath();
        z.polygon.forEach((pt, i) => {
          const [sx, sy] = toScr(...pt);
          i === 0 ? targetCtx.moveTo(sx, sy) : targetCtx.lineTo(sx, sy);
        });
        targetCtx.closePath();
        targetCtx.fillStyle = style.fill;
        targetCtx.fill();
        targetCtx.strokeStyle = sel ? "#ffffff" : style.stroke;
        targetCtx.lineWidth = sel ? 2.5 : 1.5;
        targetCtx.stroke();

        if (z.has_flow_arrow && z.flow_start && z.flow_end) {
          const a = toScr(...z.flow_start), b = toScr(...z.flow_end);
          if (!forExport) drawArrow(a[0], a[1], b[0], b[1], style.arrow, 3);
          else {
            targetCtx.strokeStyle = style.arrow; targetCtx.lineWidth = 2;
            targetCtx.beginPath(); targetCtx.moveTo(a[0], a[1]); targetCtx.lineTo(b[0], b[1]); targetCtx.stroke();
          }
        }
        const c = toScr(...polyCentroid(z.polygon));
        targetCtx.fillStyle = forExport ? "#111" : "#f8fafc";
        targetCtx.font = "600 11px sans-serif";
        targetCtx.textAlign = "center";
        targetCtx.fillText(z.label, c[0], c[1] - 4);
        if (sel) {
          z.polygon.forEach((pt) => {
            const [vx, vy] = toScr(...pt);
            targetCtx.fillStyle = "#fff";
            targetCtx.strokeStyle = style.stroke;
            targetCtx.lineWidth = 2;
            targetCtx.beginPath(); targetCtx.arc(vx, vy, 5, 0, Math.PI * 2); targetCtx.fill(); targetCtx.stroke();
          });
        }
        targetCtx.restore();
      });
    }

    // 2. Affordances
    if (state.layers.affordances) {
      state.semantics.affordances.forEach((aff, idx) => {
        const style = AFF_COLORS[aff.category] || AFF_COLORS.custom;
        const sel = !forExport && state.selection?.layer === "affordances" && state.selection?.index === idx;
        targetCtx.save();
        targetCtx.beginPath();
        aff.polygon.forEach((pt, i) => {
          const [sx, sy] = toScr(...pt);
          i === 0 ? targetCtx.moveTo(sx, sy) : targetCtx.lineTo(sx, sy);
        });
        targetCtx.closePath();
        targetCtx.fillStyle = style.fill;
        targetCtx.fill();
        targetCtx.strokeStyle = sel ? "#ffffff" : style.stroke;
        targetCtx.lineWidth = sel ? 2.5 : 1.5;
        targetCtx.stroke();
        const c = toScr(...polyCentroid(aff.polygon));
        targetCtx.fillStyle = forExport ? "#111" : "#e2e8f0";
        targetCtx.font = "10px sans-serif";
        targetCtx.textAlign = "center";
        targetCtx.fillText(aff.label, c[0], c[1] + 3);
        if (sel) {
          aff.polygon.forEach((pt) => {
            const [vx, vy] = toScr(...pt);
            targetCtx.fillStyle = "#fff"; targetCtx.strokeStyle = style.stroke; targetCtx.lineWidth = 2;
            targetCtx.beginPath(); targetCtx.arc(vx, vy, 5, 0, Math.PI * 2); targetCtx.fill(); targetCtx.stroke();
          });
        }
        targetCtx.restore();
      });
    }

    // 3. Icons
    if (state.layers.icons) {
      state.semantics.icons.forEach((ic, idx) => {
        const img = ensureIconLoaded(ic.icon_file);
        const [cx, cy] = toScr(...ic.position);
        const wPx = ic.width_m * ppm;
        const hPx = ic.height_m * ppm;
        const sel = !forExport && state.selection?.layer === "icons" && state.selection?.index === idx;
        targetCtx.save();
        targetCtx.translate(cx, cy);
        targetCtx.rotate(-ic.yaw_rad);
        targetCtx.globalAlpha = ic.opacity ?? 1.0;
        if (img && img.complete && img.naturalWidth > 0) {
          targetCtx.drawImage(img, -wPx / 2, -hPx / 2, wPx, hPx);
        } else {
          targetCtx.strokeStyle = "#60a5fa";
          targetCtx.strokeRect(-wPx / 2, -hPx / 2, wPx, hPx);
        }
        targetCtx.globalAlpha = 1.0;
        if (sel) {
          targetCtx.strokeStyle = "#3b82f6";
          targetCtx.lineWidth = 2;
          targetCtx.strokeRect(-wPx / 2, -hPx / 2, wPx, hPx);
          // Rotation handle
          targetCtx.beginPath(); targetCtx.moveTo(0, -hPx / 2); targetCtx.lineTo(0, -hPx / 2 - 20); targetCtx.stroke();
          targetCtx.fillStyle = "#60a5fa";
          targetCtx.beginPath(); targetCtx.arc(0, -hPx / 2 - 20, 6, 0, Math.PI * 2); targetCtx.fill();
          // Scale handle
          targetCtx.fillStyle = "#fff";
          targetCtx.fillRect(wPx / 2 - 5, hPx / 2 - 5, 10, 10);
        }
        targetCtx.restore();
      });
    }

    // 4. Portals
    if (state.layers.portals) {
      state.semantics.portals.forEach((p, idx) => {
        const col = p.portal_type === "restricted" ? "#ef4444" : "#22c55e";
        const sel = !forExport && state.selection?.layer === "portals" && state.selection?.index === idx;
        const a = toScr(...p.p1), b = toScr(...p.p2);
        const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        targetCtx.save();
        if (sel) {
          targetCtx.strokeStyle = col + "55";
          targetCtx.lineWidth = 1.5;
          targetCtx.setLineDash([4, 4]);
          targetCtx.beginPath(); targetCtx.arc(mid[0], mid[1], p.trigger_radius_m * ppm, 0, Math.PI * 2); targetCtx.stroke();
          targetCtx.setLineDash([]);
        }
        targetCtx.strokeStyle = sel ? "#fff" : col;
        targetCtx.lineWidth = sel ? 4.5 : 3;
        targetCtx.beginPath(); targetCtx.moveTo(a[0], a[1]); targetCtx.lineTo(b[0], b[1]); targetCtx.stroke();
        targetCtx.fillStyle = col;
        targetCtx.fillRect(a[0] - 4, a[1] - 4, 8, 8);
        targetCtx.fillRect(b[0] - 4, b[1] - 4, 8, 8);
        targetCtx.fillStyle = forExport ? "#111" : "#f8fafc";
        targetCtx.font = "10px sans-serif";
        targetCtx.textAlign = "center";
        targetCtx.fillText(p.label, mid[0], mid[1] - 7);
        targetCtx.restore();
      });
    }

    // 5. Blind Corners
    if (state.layers.blind_corners) {
      state.semantics.blind_corners.forEach((bc, idx) => {
        const sel = !forExport && state.selection?.layer === "blind_corners" && state.selection?.index === idx;
        const v = toScr(...bc.vertex), a1 = toScr(...bc.arm1_end), a2 = toScr(...bc.arm2_end);
        targetCtx.save();
        targetCtx.fillStyle = "rgba(249, 115, 22, 0.08)";
        targetCtx.strokeStyle = sel ? "rgba(249, 115, 22, 0.7)" : "rgba(249, 115, 22, 0.25)";
        targetCtx.lineWidth = 1;
        targetCtx.setLineDash([4, 4]);
        targetCtx.beginPath(); targetCtx.arc(v[0], v[1], bc.alert_radius_m * ppm, 0, Math.PI * 2); targetCtx.stroke();
        if (sel) targetCtx.fill();

        targetCtx.strokeStyle = sel ? "#fff" : "#f97316";
        targetCtx.lineWidth = sel ? 4 : 3;
        targetCtx.setLineDash([7, 5]);
        targetCtx.beginPath();
        targetCtx.moveTo(a1[0], a1[1]); targetCtx.lineTo(v[0], v[1]); targetCtx.lineTo(a2[0], a2[1]);
        targetCtx.stroke();
        targetCtx.setLineDash([]);

        if (sel) {
          for (const pt of [v, a1, a2]) {
            targetCtx.fillStyle = "#fff"; targetCtx.strokeStyle = "#f97316"; targetCtx.lineWidth = 2;
            targetCtx.beginPath(); targetCtx.arc(pt[0], pt[1], 5, 0, Math.PI * 2); targetCtx.fill(); targetCtx.stroke();
          }
        }
        targetCtx.fillStyle = "#fdba74";
        targetCtx.font = "bold 10px sans-serif";
        targetCtx.fillText(bc.label, v[0] + 8, v[1] - 6);
        targetCtx.restore();
      });
    }

    // 6. Interactive Elements
    if (state.layers.interactive_elements) {
      state.semantics.interactive_elements.forEach((ie, idx) => {
        const sel = !forExport && state.selection?.layer === "interactive_elements" && state.selection?.index === idx;
        const [px, py] = toScr(...ie.position);
        const col = ie.interaction_mode === "R/U" ? "#22c55e" : "#eab308";
        targetCtx.save();
        if (sel) {
          targetCtx.strokeStyle = col + "88";
          targetCtx.setLineDash([3, 3]);
          targetCtx.beginPath(); targetCtx.arc(px, py, ie.interaction_radius_m * ppm, 0, Math.PI * 2); targetCtx.stroke();
          targetCtx.setLineDash([]);
        }
        targetCtx.fillStyle = col;
        targetCtx.strokeStyle = sel ? "#fff" : "#111827";
        targetCtx.lineWidth = sel ? 2.5 : 1.5;
        targetCtx.beginPath(); targetCtx.arc(px, py, 7, 0, Math.PI * 2); targetCtx.fill(); targetCtx.stroke();
        if (ie.critical) {
          targetCtx.fillStyle = "#111827";
          targetCtx.font = "bold 14px monospace";
          targetCtx.textAlign = "center";
          targetCtx.textBaseline = "middle";
          targetCtx.fillText("*", px, py + 2);
          targetCtx.strokeStyle = "#ef4444";
          targetCtx.lineWidth = 1.5;
          targetCtx.beginPath(); targetCtx.arc(px, py, 11, 0, Math.PI * 2); targetCtx.stroke();
        }
        targetCtx.fillStyle = forExport ? "#111" : "#f8fafc";
        targetCtx.font = "10px sans-serif";
        targetCtx.textAlign = "center";
        targetCtx.fillText(ie.label, px, py - 14);
        targetCtx.restore();
      });
    }

    // Active draft preview
    if (!forExport && state.draft.length > 0) {
      targetCtx.save();
      let previewPts = [...state.draft, state.mouseMap];
      if (state.activeTool === "affordance" && state.toolCfg.aff_mode === "rect" && state.draft.length === 2) {
        const rect = rectFromThreeClicks(state.draft[0], state.draft[1], state.mouseMap);
        if (rect) previewPts = [...rect, rect[0]];
      }
      targetCtx.strokeStyle = "#38bdf8";
      targetCtx.lineWidth = 2;
      targetCtx.setLineDash([5, 4]);
      targetCtx.beginPath();
      previewPts.forEach((pt, i) => {
        const [sx, sy] = toScr(...pt);
        i === 0 ? targetCtx.moveTo(sx, sy) : targetCtx.lineTo(sx, sy);
      });
      targetCtx.stroke();
      targetCtx.setLineDash([]);
      state.draft.forEach((pt) => {
        const [sx, sy] = toScr(...pt);
        targetCtx.fillStyle = "#38bdf8";
        targetCtx.beginPath(); targetCtx.arc(sx, sy, 4, 0, Math.PI * 2); targetCtx.fill();
      });
      targetCtx.restore();
    }
  }

  function render() {
    const r = el.canvasWrap.getBoundingClientRect();
    renderToContext(ctx, r.width, r.height, false);
  }

  function refreshEntityList() {
    if (!state.semantics) return;
    const layers = [
      ["zones", "sw-zone"],
      ["portals", "sw-free"],
      ["blind_corners", "sw-bc"],
      ["interactive_elements", "sw-int"],
      ["affordances", "sw-aff"],
      ["icons", "sw-icon"],
    ];
    let total = 0;
    el.entityList.innerHTML = "";
    for (const [layer, sw] of layers) {
      const arr = state.semantics[layer] || [];
      total += arr.length;
      arr.forEach((item, idx) => {
        const div = document.createElement("div");
        const isSel = state.selection?.layer === layer && state.selection?.index === idx;
        div.className = "entity-item" + (isSel ? " selected" : "");
        let dotClass = sw;
        if (layer === "portals" && item.portal_type === "restricted") dotClass = "sw-rest";
        div.innerHTML = `<div class="meta"><span class="sw ${dotClass}"></span><span class="name">${item.label || item.id}</span></div><span class="muted">${item.id}</span>`;
        div.addEventListener("click", () => {
          state.selection = { layer, index: idx };
          refreshInspector();
          refreshEntityList();
          render();
        });
        el.entityList.appendChild(div);
      });
    }
    el.entityCount.textContent = String(total);
  }

  function refreshInspector() {
    if (!state.selection || !state.semantics) {
      el.inspectorBody.innerHTML = `<p class="muted">Nenhum elemento selecionado.</p>`;
      return;
    }
    const { layer, index } = state.selection;
    const item = state.semantics[layer]?.[index];
    if (!item) {
      el.inspectorBody.innerHTML = `<p class="muted">Nenhum elemento selecionado.</p>`;
      return;
    }

    let extra = "";
    if (layer === "zones") {
      extra = `
        <div class="field-row"><label>Tipo</label>
          <select id="insZoneType">
            ${Object.entries(ZONE_COLORS).map(([k, v]) => `<option value="${k}" ${item.zone_type === k ? "selected" : ""}>${v.label}</option>`).join("")}
          </select>
        </div>
        <div class="field-row"><label>Largura do corredor (m)</label>
          <input type="number" step="0.1" id="insZoneWidth" value="${item.corridor_width_m}"/>
        </div>
        <button id="insAddArrow">${item.has_flow_arrow ? "Redesenhar seta de fluxo" : "+ Adicionar seta de fluxo"}</button>`;
    } else if (layer === "portals") {
      extra = `
        <div class="field-row"><label>Permissão</label>
          <select id="insPortalType">
            <option value="free" ${item.portal_type === "free" ? "selected" : ""}>Livre (R/U)</option>
            <option value="restricted" ${item.portal_type === "restricted" ? "selected" : ""}>Restrito (U/R-permissão)</option>
          </select>
        </div>
        <div class="field-row"><label>Raio de disparo (m)</label>
          <input type="number" step="0.1" id="insPortalRadius" value="${item.trigger_radius_m}"/>
        </div>`;
    } else if (layer === "blind_corners") {
      extra = `
        <div class="field-row"><label>Raio de alerta (m)</label>
          <input type="number" step="0.1" id="insBcRadius" value="${item.alert_radius_m}"/>
        </div>`;
    } else if (layer === "interactive_elements") {
      extra = `
        <div class="field-row"><label>Modo</label>
          <select id="insIntMode">
            <option value="R/U" ${item.interaction_mode === "R/U" ? "selected" : ""}>R/U (Robô e Usuário)</option>
            <option value="U" ${item.interaction_mode === "U" ? "selected" : ""}>U (Apenas Usuário)</option>
          </select>
        </div>
        <label class="inline-check"><input type="checkbox" id="insIntCrit" ${item.critical ? "checked" : ""}/> Interação crítica (*)</label>
        <div class="field-row"><label>Raio (m)</label>
          <input type="number" step="0.1" id="insIntRad" value="${item.interaction_radius_m}"/>
        </div>`;
    } else if (layer === "affordances") {
      const elemOptions = [`<option value="">(nenhum)</option>`].concat(
        (state.semantics.interactive_elements || []).map((e) =>
          `<option value="${e.id}" ${item.linked_element_id === e.id ? "selected" : ""}>${e.label} (${e.id})</option>`
        )
      ).join("");
      extra = `
        <div class="field-row"><label>Categoria</label>
          <select id="insAffCat">
            ${Object.entries(AFF_COLORS).map(([k, v]) => `<option value="${k}" ${item.category === k ? "selected" : ""}>${v.label}</option>`).join("")}
          </select>
        </div>
        <div class="field-row"><label>Elemento vinculado</label>
          <select id="insAffLink">${elemOptions}</select>
        </div>`;
    } else if (layer === "icons") {
      extra = `
        <div class="field-row-inline">
          <div class="field-row"><label>Largura (m)</label><input type="number" step="0.05" min="0.1" id="insIconW" value="${item.width_m}"/></div>
          <div class="field-row"><label>Altura (m)</label><input type="number" step="0.05" min="0.1" id="insIconH" value="${item.height_m}"/></div>
        </div>
        <div class="field-row-inline">
          <div class="field-row"><label>Yaw (graus)</label><input type="number" step="5" id="insIconYaw" value="${Math.round(item.yaw_rad * 180 / Math.PI)}"/></div>
          <div class="field-row"><label>Opacidade</label><input type="number" step="0.1" min="0.1" max="1" id="insIconOp" value="${item.opacity}"/></div>
        </div>`;
    }

    el.inspectorBody.innerHTML = `
      <div class="field-row"><label>ID</label><input type="text" id="insId" value="${item.id}"/></div>
      <div class="field-row"><label>Label</label><input type="text" id="insLabel" value="${item.label}"/></div>
      ${extra}
      <button id="insDelete" class="danger">Excluir elemento</button>
    `;

    const bind = (id, ev, fn) => { const n = document.getElementById(id); if (n) n.addEventListener(ev, fn); };
    bind("insId", "change", (e) => { pushUndo(); item.id = e.target.value.trim() || item.id; refreshEntityList(); });
    bind("insLabel", "change", (e) => { pushUndo(); item.label = e.target.value; refreshEntityList(); render(); });
    bind("insZoneType", "change", (e) => { pushUndo(); item.zone_type = e.target.value; render(); });
    bind("insZoneWidth", "change", (e) => { pushUndo(); item.corridor_width_m = parseFloat(e.target.value) || 2.0; });
    bind("insAddArrow", "click", () => setTool("zone_arrow"));
    bind("insPortalType", "change", (e) => { pushUndo(); item.portal_type = e.target.value; refreshEntityList(); render(); });
    bind("insPortalRadius", "change", (e) => { pushUndo(); item.trigger_radius_m = parseFloat(e.target.value) || 1.5; render(); });
    bind("insBcRadius", "change", (e) => { pushUndo(); item.alert_radius_m = parseFloat(e.target.value) || 2.5; render(); });
    bind("insIntMode", "change", (e) => { pushUndo(); item.interaction_mode = e.target.value; render(); });
    bind("insIntCrit", "change", (e) => { pushUndo(); item.critical = e.target.checked; render(); });
    bind("insIntRad", "change", (e) => { pushUndo(); item.interaction_radius_m = parseFloat(e.target.value) || 0.8; render(); });
    bind("insAffCat", "change", (e) => { pushUndo(); item.category = e.target.value; render(); });
    bind("insAffLink", "change", (e) => { pushUndo(); item.linked_element_id = e.target.value; });
    bind("insIconW", "change", (e) => { pushUndo(); item.width_m = Math.max(0.05, parseFloat(e.target.value) || 0.8); render(); });
    bind("insIconH", "change", (e) => { pushUndo(); item.height_m = Math.max(0.05, parseFloat(e.target.value) || 0.8); render(); });
    bind("insIconYaw", "change", (e) => { pushUndo(); item.yaw_rad = round4((parseFloat(e.target.value) || 0) * Math.PI / 180); render(); });
    bind("insIconOp", "change", (e) => { pushUndo(); item.opacity = Math.min(1, Math.max(0.1, parseFloat(e.target.value) || 1)); render(); });
    bind("insDelete", "click", deleteSelected);
  }

  function loadBackgroundImage(fitAfter = false) {
    if (!state.mapInfo) return;
    const mapName = state.mapInfo.map_name;
    const img = new Image();
    img.onload = () => {
      state.mapImage = img;
      if (fitAfter) fitMapToView();
      else render();
    };
    img.onerror = () => {
      setBadge(`Falha ao carregar ${state.bgSource}.pgm`, "err");
    };
    img.src = `/api/maps/${encodeURIComponent(mapName)}/image.png?source=${encodeURIComponent(state.bgSource)}&t=${Date.now()}`;
  }

  async function loadMap(mapName) {
    setBadge("Carregando...");
    const infoRes = await fetch(`/api/maps/${encodeURIComponent(mapName)}/info`);
    state.mapInfo = await infoRes.json();
    const obsOpt = el.bgSelect.querySelector('option[value="obstacles"]');
    if (obsOpt) {
      obsOpt.disabled = !state.mapInfo.has_obstacles_image;
    }
    if (!state.mapInfo.has_obstacles_image && state.bgSource === "obstacles") {
      state.bgSource = "map";
    }
    el.bgSelect.value = state.bgSource;

    const semRes = await fetch(`/api/maps/${encodeURIComponent(mapName)}/semantics`);
    state.semantics = await semRes.json();
    state.undoStack = [];
    state.redoStack = [];
    state.selection = null;
    state.draft = [];
    state.dirty = false;

    loadBackgroundImage(true);
    el.statusFile.textContent = `config/semantics/${mapName}/semantics.yaml`;
    setBadge("Carregado", "ok");
    refreshInspector();
    refreshEntityList();
  }

  async function saveSemantics() {
    if (!state.mapInfo || !state.semantics) return;
    setBadge("Salvando...");
    try {
      const res = await fetch(`/api/maps/${encodeURIComponent(state.mapInfo.map_name)}/semantics`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.semantics),
      });
      const data = await res.json();
      if (!data.ok) throw new Error(data.error || "Erro ao salvar");
      state.semantics = data.semantics;
      state.dirty = false;
      setBadge("Salvo!", "ok");
      el.statusFile.textContent = data.path;
    } catch (err) {
      setBadge("Erro: " + err.message, "err");
    }
  }

  async function loadIcons() {
    const res = await fetch("/api/icons");
    const data = await res.json();
    state.iconsCatalog = data.icons || [];
    if (!state.activeIconFile && state.iconsCatalog.length > 0) {
      state.activeIconFile = state.iconsCatalog[0].file;
    }
    renderIconGallery();
  }

  async function init() {
    const res = await fetch("/api/maps");
    const data = await res.json();
    el.mapSelect.innerHTML = "";
    for (const m of data.maps || []) {
      const opt = document.createElement("option");
      opt.value = m.name;
      opt.textContent = m.has_semantics ? `${m.name} ✓` : m.name;
      el.mapSelect.appendChild(opt);
    }
    await loadIcons();
    const initial = (data.default_map && data.maps.some((m) => m.name === data.default_map))
      ? data.default_map
      : (data.maps[0]?.name || "");
    if (initial) {
      el.mapSelect.value = initial;
      await loadMap(initial);
    }
    renderToolOptions();
    resizeCanvas();
  }

  // Event bindings
  el.mapSelect.addEventListener("change", () => loadMap(el.mapSelect.value));
  el.bgSelect.addEventListener("change", () => {
    state.bgSource = el.bgSelect.value;
    loadBackgroundImage(false);
  });
  el.btnSave.addEventListener("click", saveSemantics);
  el.btnUndo.addEventListener("click", undo);
  el.btnRedo.addEventListener("click", redo);
  el.btnFit.addEventListener("click", fitMapToView);
  el.chkGrid.addEventListener("change", (e) => { state.showGrid = e.target.checked; render(); });
  el.btnExportSvg.addEventListener("click", exportSvg);

  el.toolButtons.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-tool]");
    if (btn) setTool(btn.dataset.tool);
  });

  document.querySelectorAll(".layer-toggles input[data-layer]").forEach((chk) => {
    chk.addEventListener("change", () => {
      state.layers[chk.dataset.layer] = chk.checked;
      render();
    });
  });

  el.iconUploadInput.addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    const res = await fetch("/api/icons/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (data.ok) {
      await loadIcons();
      state.activeIconFile = data.icon.file;
      renderIconGallery();
      setTool("icon");
    } else {
      setBadge("Upload falhou: " + data.error, "err");
    }
    e.target.value = "";
  });

  el.canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = el.canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const newScale = Math.max(0.1, Math.min(20, state.view.scale * factor));
    state.view.x = mx - (mx - state.view.x) * (newScale / state.view.scale);
    state.view.y = my - (my - state.view.y) * (newScale / state.view.scale);
    state.view.scale = newScale;
    el.statusZoom.textContent = `Zoom: ${Math.round(newScale * 100)}%`;
    render();
  }, { passive: false });

  el.canvas.addEventListener("mousedown", (e) => {
    if (!state.mapInfo || !state.semantics) return;
    const r = el.canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const mp = screenToMap(sx, sy);

    if (e.button === 1 || state.spaceDown) {
      state.panning = true;
      state.panStart = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y };
      return;
    }
    if (e.button !== 0) return;

    if (state.activeTool === "select") {
      const handle = hitTestHandles(sx, sy);
      if (handle) {
        pushUndo();
        state.drag = handle;
        return;
      }
      const hit = hitTestEntity(mp, sx, sy);
      state.selection = hit;
      refreshInspector();
      refreshEntityList();
      render();
      return;
    }

    if (state.activeTool === "zone") {
      state.draft.push(mp);
      render();
    } else if (state.activeTool === "zone_arrow") {
      state.draft.push(mp);
      if (state.draft.length === 2) {
        let zIdx = (state.selection?.layer === "zones") ? state.selection.index : -1;
        if (zIdx < 0) {
          zIdx = state.semantics.zones.findIndex((z) => pointInPoly(state.draft[0], z.polygon));
        }
        if (zIdx >= 0) {
          pushUndo();
          state.semantics.zones[zIdx].has_flow_arrow = true;
          state.semantics.zones[zIdx].flow_start = [round4(state.draft[0][0]), round4(state.draft[0][1])];
          state.semantics.zones[zIdx].flow_end = [round4(state.draft[1][0]), round4(state.draft[1][1])];
          state.selection = { layer: "zones", index: zIdx };
        }
        state.draft = [];
        refreshInspector();
      }
      render();
    } else if (state.activeTool === "portal_free" || state.activeTool === "portal_restricted") {
      state.draft.push(mp);
      if (state.draft.length === 2) {
        pushUndo();
        const id = nextId("portal");
        state.semantics.portals.push({
          id,
          label: state.activeTool === "portal_restricted" ? "Portal Restrito" : "Portal Livre",
          portal_type: state.activeTool === "portal_restricted" ? "restricted" : "free",
          p1: [round4(state.draft[0][0]), round4(state.draft[0][1])],
          p2: [round4(state.draft[1][0]), round4(state.draft[1][1])],
          trigger_radius_m: state.toolCfg.portal_trigger_radius_m,
          connects_zones: [],
        });
        state.draft = [];
        state.selection = { layer: "portals", index: state.semantics.portals.length - 1 };
        refreshInspector();
        refreshEntityList();
      }
      render();
    } else if (state.activeTool === "blind_corner") {
      state.draft.push(mp);
      if (state.draft.length === 3) {
        pushUndo();
        const id = nextId("bc");
        state.semantics.blind_corners.push({
          id,
          label: "Blind Corner",
          arm1_end: [round4(state.draft[0][0]), round4(state.draft[0][1])],
          vertex: [round4(state.draft[1][0]), round4(state.draft[1][1])],
          arm2_end: [round4(state.draft[2][0]), round4(state.draft[2][1])],
          alert_radius_m: state.toolCfg.bc_alert_radius_m,
        });
        state.draft = [];
        state.selection = { layer: "blind_corners", index: state.semantics.blind_corners.length - 1 };
        refreshInspector();
        refreshEntityList();
      }
      render();
    } else if (state.activeTool === "interactive") {
      pushUndo();
      const id = nextId("elem");
      state.semantics.interactive_elements.push({
        id,
        label: state.toolCfg.int_critical ? "Crítico" : (state.toolCfg.int_mode === "R/U" ? "Elem R/U" : "Elem U"),
        position: [round4(mp[0]), round4(mp[1])],
        interaction_mode: state.toolCfg.int_mode,
        critical: state.toolCfg.int_critical,
        interaction_radius_m: state.toolCfg.int_radius_m,
      });
      state.selection = { layer: "interactive_elements", index: state.semantics.interactive_elements.length - 1 };
      refreshInspector();
      refreshEntityList();
      render();
    } else if (state.activeTool === "affordance") {
      state.draft.push(mp);
      if (state.toolCfg.aff_mode === "rect" && state.draft.length === 3) {
        const rect = rectFromThreeClicks(state.draft[0], state.draft[1], state.draft[2]);
        if (rect) {
          pushUndo();
          const id = nextId("aff");
          state.semantics.affordances.push({
            id,
            label: AFF_COLORS[state.toolCfg.aff_category]?.label || id,
            category: state.toolCfg.aff_category,
            linked_element_id: "",
            polygon: rect.map((p) => [round4(p[0]), round4(p[1])]),
          });
          state.selection = { layer: "affordances", index: state.semantics.affordances.length - 1 };
          refreshInspector();
          refreshEntityList();
        }
        state.draft = [];
      }
      render();
    } else if (state.activeTool === "icon" && state.activeIconFile) {
      pushUndo();
      const id = nextId("icon");
      const meta = state.iconsCatalog.find((c) => c.file === state.activeIconFile);
      state.semantics.icons.push({
        id,
        label: meta?.label || id,
        icon_file: state.activeIconFile,
        position: [round4(mp[0]), round4(mp[1])],
        width_m: state.toolCfg.icon_size_m,
        height_m: state.toolCfg.icon_size_m,
        yaw_rad: 0.0,
        opacity: 1.0,
      });
      state.selection = { layer: "icons", index: state.semantics.icons.length - 1 };
      refreshInspector();
      refreshEntityList();
      render();
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (!state.mapInfo) return;
    if (state.panning) {
      state.view.x = state.panStart.vx + (e.clientX - state.panStart.x);
      state.view.y = state.panStart.vy + (e.clientY - state.panStart.y);
      render();
      return;
    }
    const r = el.canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const mp = screenToMap(sx, sy);
    state.mouseMap = mp;
    el.statusCoord.textContent =
      `map: (${mp[0].toFixed(2)}, ${mp[1].toFixed(2)}) m | px: (${Math.round(state.mousePx[0])}, ${Math.round(state.mousePx[1])})`;

    if (state.drag && state.semantics) {
      const d = state.drag;
      const item = state.semantics[d.layer][d.index];
      if (d.kind === "poly_vertex") {
        item.polygon[d.subIndex] = [round4(mp[0]), round4(mp[1])];
      } else if (d.kind === "flow_start") {
        item.flow_start = [round4(mp[0]), round4(mp[1])];
      } else if (d.kind === "flow_end") {
        item.flow_end = [round4(mp[0]), round4(mp[1])];
      } else if (d.kind === "portal_p1") {
        item.p1 = [round4(mp[0]), round4(mp[1])];
      } else if (d.kind === "portal_p2") {
        item.p2 = [round4(mp[0]), round4(mp[1])];
      } else if (d.kind === "bc_pt") {
        item[d.subKey] = [round4(mp[0]), round4(mp[1])];
      } else if (d.kind === "elem_pos" || d.kind === "icon_move") {
        item.position = [round4(mp[0]), round4(mp[1])];
      } else if (d.kind === "icon_rot") {
        const dx = mp[0] - item.position[0], dy = mp[1] - item.position[1];
        item.yaw_rad = round4(Math.atan2(dy, dx) - Math.PI / 2);
      } else if (d.kind === "icon_scale") {
        const dx = mp[0] - item.position[0], dy = mp[1] - item.position[1];
        const c = Math.cos(-item.yaw_rad), s = Math.sin(-item.yaw_rad);
        const lx = c * dx - s * dy, ly = s * dx + c * dy;
        item.width_m = Math.max(0.15, Math.round(Math.abs(lx) * 2 * 100) / 100);
        item.height_m = Math.max(0.15, Math.round(Math.abs(ly) * 2 * 100) / 100);
      }
      render();
      return;
    }

    if (state.draft.length > 0) render();
  });

  window.addEventListener("mouseup", () => {
    state.panning = false;
    if (state.drag) {
      state.drag = null;
      refreshInspector();
    }
  });

  el.canvas.addEventListener("dblclick", (e) => {
    if (state.activeTool === "zone" || (state.activeTool === "affordance" && state.toolCfg.aff_mode === "poly")) {
      e.preventDefault();
      // Remove duplicate point added by the second mousedown of dblclick
      if (state.draft.length > 3) state.draft.pop();
      finishDraft();
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") { state.spaceDown = true; e.preventDefault(); }
    if (e.key === "Enter") finishDraft();
    if (e.key === "Escape") { state.draft = []; render(); }
    if (e.key === "Delete" || e.key === "Backspace") deleteSelected();
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); saveSemantics(); }
  });
  window.addEventListener("keyup", (e) => { if (e.code === "Space") state.spaceDown = false; });
  window.addEventListener("resize", resizeCanvas);

  init();
})();

