#!/usr/bin/env python3
"""Flask REST backend & static server for the Social Perception Semantic Map Annotator."""

import argparse
import io
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image


SCHEMA_VERSION = 1


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    stem = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    return stem.strip("._") or "icon.png"


def validate_map_name(map_name: str) -> str:
    if (
        not map_name
        or map_name in {".", ".."}
        or "/" in map_name
        or "\\" in map_name
        or ".." in map_name
    ):
        raise ValueError(f"Invalid map name: {map_name!r}")
    return map_name


def resolve_paths(workspace_root_arg: Optional[str]) -> Tuple[Path, Path, Path, Path]:
    script_dir = Path(__file__).resolve().parent
    pkg_dir = script_dir.parent

    # Locate workspace root containing robot_data/maps or data/maps
    candidates: List[Path] = []
    if workspace_root_arg:
        candidates.append(Path(workspace_root_arg).expanduser().resolve())
    if os.environ.get("WORKSPACE_ROOT"):
        candidates.append(Path(os.environ["WORKSPACE_ROOT"]).expanduser().resolve())
    candidates.extend([Path.cwd().resolve(), *pkg_dir.parents])

    maps_root: Optional[Path] = None
    ws_root: Optional[Path] = None
    for cand in candidates:
        for rel in (Path("src/socialdroids/robot_data/maps"), Path("data/maps")):
            m = cand / rel
            if m.is_dir():
                maps_root = m
                ws_root = cand
                break
        if maps_root is not None:
            break

    if maps_root is None or ws_root is None:
        raise FileNotFoundError(
            "Could not locate robot_data/maps or data/maps. Pass --workspace-root."
        )

    # Prefer source tree directories so edits persist directly in the repo
    src_pkg = ws_root / "src" / "phd" / "social_perception"
    if src_pkg.is_dir():
        semantics_root = src_pkg / "config" / "semantics"
        icons_root = src_pkg / "assets" / "icons"
        web_root = src_pkg / "web_annotator"
    else:
        semantics_root = pkg_dir / "config" / "semantics"
        icons_root = pkg_dir / "assets" / "icons"
        web_root = pkg_dir / "web_annotator"

    semantics_root.mkdir(parents=True, exist_ok=True)
    (icons_root / "custom").mkdir(parents=True, exist_ok=True)
    return maps_root, semantics_root, icons_root, web_root


def resolve_obstacles_image_path(map_dir: Path) -> Optional[Path]:
    obs_yaml = map_dir / "obstacles.yaml"
    if obs_yaml.is_file():
        try:
            raw_obs = yaml.safe_load(obs_yaml.read_text(encoding="utf-8")) or {}
            obs_rel = raw_obs.get("image", "obstacles.pgm")
            obs_path = (map_dir / obs_rel).resolve()
            if obs_path.is_file():
                return obs_path
        except Exception:
            pass
    fallback = (map_dir / "obstacles.pgm").resolve()
    return fallback if fallback.is_file() else None


def load_map_info(maps_root: Path, map_name: str) -> Tuple[Dict, Path]:
    safe_name = validate_map_name(map_name)
    map_dir = maps_root / safe_name
    map_yaml_path = map_dir / "map.yaml"
    if not map_yaml_path.is_file():
        raise FileNotFoundError(f"map.yaml not found for map '{safe_name}' at {map_yaml_path}")

    raw = yaml.safe_load(map_yaml_path.read_text(encoding="utf-8")) or {}
    image_rel = raw.get("image", "map.pgm")
    image_path = (map_dir / image_rel).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Map image not found: {image_path}")

    with Image.open(image_path) as im:
        width, height = im.size

    origin = raw.get("origin", [0.0, 0.0, 0.0])
    origin_list = [
        float(origin[0]) if len(origin) > 0 else 0.0,
        float(origin[1]) if len(origin) > 1 else 0.0,
        float(origin[2]) if len(origin) > 2 else 0.0,
    ]
    info = {
        "map_name": safe_name,
        "map_yaml": "map.yaml",
        "image": image_rel,
        "resolution": float(raw.get("resolution", 0.05)),
        "origin": origin_list,
        "width": int(raw.get("width", width)),
        "height": int(raw.get("height", height)),
        "has_obstacles_image": resolve_obstacles_image_path(map_dir) is not None,
    }
    return info, image_path


def _clean_map_reference(info: Dict) -> Dict:
    return {
        "map_name": info["map_name"],
        "map_yaml": info["map_yaml"],
        "image": info["image"],
        "resolution": info["resolution"],
        "origin": info["origin"],
        "width": info["width"],
        "height": info["height"],
    }


def empty_semantics(info: Dict) -> Dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "frame_id": "map",
        "map_reference": _clean_map_reference(info),
        "zones": [],
        "portals": [],
        "blind_corners": [],
        "interactive_elements": [],
        "affordances": [],
        "icons": [],
    }


def sanitize_point2d(pt, field_name: str) -> List[float]:
    if not isinstance(pt, (list, tuple)) or len(pt) != 2:
        raise ValueError(f"{field_name} must be a [x, y] pair")
    x, y = float(pt[0]), float(pt[1])
    if x != x or y != y:
        raise ValueError(f"{field_name} contains NaN")
    return [round(x, 4), round(y, 4)]


def normalize_semantics_payload(payload: Dict, info: Dict) -> Dict:
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")

    out = {
        "schema_version": SCHEMA_VERSION,
        "frame_id": str(payload.get("frame_id", "map") or "map"),
        "map_reference": _clean_map_reference(info),
        "zones": [],
        "portals": [],
        "blind_corners": [],
        "interactive_elements": [],
        "affordances": [],
        "icons": [],
    }

    for z in payload.get("zones", []):
        poly = [sanitize_point2d(p, "zone.polygon") for p in z.get("polygon", [])]
        if len(poly) < 3:
            raise ValueError(f"Zone '{z.get('id', '?')}' needs at least 3 polygon points")
        entry = {
            "id": str(z["id"]),
            "label": str(z.get("label", z["id"])),
            "zone_type": str(z.get("zone_type", "corridor_wide")),
            "corridor_width_m": round(float(z.get("corridor_width_m", 2.0)), 3),
            "polygon": poly,
            "has_flow_arrow": bool(z.get("has_flow_arrow", False)),
        }
        if entry["has_flow_arrow"] and z.get("flow_start") and z.get("flow_end"):
            entry["flow_start"] = sanitize_point2d(z["flow_start"], "zone.flow_start")
            entry["flow_end"] = sanitize_point2d(z["flow_end"], "zone.flow_end")
        else:
            entry["has_flow_arrow"] = False
        out["zones"].append(entry)

    for p in payload.get("portals", []):
        out["portals"].append({
            "id": str(p["id"]),
            "label": str(p.get("label", p["id"])),
            "portal_type": str(p.get("portal_type", "free")),
            "p1": sanitize_point2d(p["p1"], "portal.p1"),
            "p2": sanitize_point2d(p["p2"], "portal.p2"),
            "trigger_radius_m": round(float(p.get("trigger_radius_m", 1.5)), 3),
            "connects_zones": [str(z) for z in p.get("connects_zones", [])],
        })

    for bc in payload.get("blind_corners", []):
        out["blind_corners"].append({
            "id": str(bc["id"]),
            "label": str(bc.get("label", bc["id"])),
            "vertex": sanitize_point2d(bc["vertex"], "blind_corner.vertex"),
            "arm1_end": sanitize_point2d(bc["arm1_end"], "blind_corner.arm1_end"),
            "arm2_end": sanitize_point2d(bc["arm2_end"], "blind_corner.arm2_end"),
            "alert_radius_m": round(float(bc.get("alert_radius_m", 2.5)), 3),
        })

    for el in payload.get("interactive_elements", []):
        out["interactive_elements"].append({
            "id": str(el["id"]),
            "label": str(el.get("label", el["id"])),
            "position": sanitize_point2d(el["position"], "interactive_element.position"),
            "interaction_mode": str(el.get("interaction_mode", "R/U")),
            "critical": bool(el.get("critical", False)),
            "interaction_radius_m": round(float(el.get("interaction_radius_m", 0.8)), 3),
        })

    for aff in payload.get("affordances", []):
        poly = [sanitize_point2d(p, "affordance.polygon") for p in aff.get("polygon", [])]
        if len(poly) < 3:
            raise ValueError(
                f"Affordance '{aff.get('id', '?')}' needs at least 3 polygon points"
            )
        out["affordances"].append({
            "id": str(aff["id"]),
            "label": str(aff.get("label", aff["id"])),
            "category": str(aff.get("category", "chairs")),
            "linked_element_id": str(aff.get("linked_element_id", "") or ""),
            "polygon": poly,
        })

    for ic in payload.get("icons", []):
        out["icons"].append({
            "id": str(ic["id"]),
            "label": str(ic.get("label", ic["id"])),
            "icon_file": str(ic["icon_file"]),
            "position": sanitize_point2d(ic["position"], "icon.position"),
            "width_m": round(max(0.05, float(ic.get("width_m", 0.8))), 3),
            "height_m": round(max(0.05, float(ic.get("height_m", 0.8))), 3),
            "yaw_rad": round(float(ic.get("yaw_rad", 0.0)), 4),
            "opacity": round(min(1.0, max(0.1, float(ic.get("opacity", 1.0)))), 3),
        })

    return out


def write_yaml_atomic(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp", prefix=".semantics_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def create_app(
    workspace_root: Optional[str] = None,
    default_map_name: str = "",
) -> Flask:
    maps_root, semantics_root, icons_root, web_root = resolve_paths(workspace_root)
    app = Flask(__name__, static_folder=str(web_root), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload cap
    app.config["MAPS_ROOT"] = maps_root
    app.config["SEMANTICS_ROOT"] = semantics_root
    app.config["ICONS_ROOT"] = icons_root
    app.config["DEFAULT_MAP_NAME"] = default_map_name

    @app.route("/")
    def index():
        return send_from_directory(str(web_root), "index.html")

    @app.route("/api/maps", methods=["GET"])
    def api_list_maps():
        maps = []
        for entry in sorted(maps_root.iterdir()):
            if entry.is_dir() and (entry / "map.yaml").is_file():
                sem_path = semantics_root / entry.name / "semantics.yaml"
                maps.append({
                    "name": entry.name,
                    "has_semantics": sem_path.is_file(),
                    "semantics_path": str(sem_path),
                })
        return jsonify({
            "maps": maps,
            "default_map": app.config["DEFAULT_MAP_NAME"],
            "semantics_root": str(semantics_root),
        })

    @app.route("/api/maps/<map_name>/info", methods=["GET"])
    def api_map_info(map_name: str):
        try:
            info, _ = load_map_info(maps_root, map_name)
            return jsonify(info)
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 404

    @app.route("/api/maps/<map_name>/image.png", methods=["GET"])
    def api_map_image(map_name: str):
        try:
            source = request.args.get("source", "map").strip().lower()
            info, map_image_path = load_map_info(maps_root, map_name)
            if source == "obstacles":
                obs_path = resolve_obstacles_image_path(maps_root / info["map_name"])
                if obs_path is None:
                    return jsonify({"error": "obstacles.pgm not available for this map"}), 404
                image_path = obs_path
            else:
                image_path = map_image_path
            with Image.open(image_path) as im:
                if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
                    # Normalize 16-bit/float PGM to 8-bit grayscale
                    im_conv = im.point(lambda x: x / 256.0).convert("L")
                elif im.mode not in ("L", "RGB", "RGBA"):
                    im_conv = im.convert("L")
                else:
                    im_conv = im.copy()
                buf = io.BytesIO()
                im_conv.save(buf, format="PNG")
                buf.seek(0)
            return send_file(buf, mimetype="image/png")
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 404

    @app.route("/api/maps/<map_name>/semantics", methods=["GET"])
    def api_get_semantics(map_name: str):
        try:
            info, _ = load_map_info(maps_root, map_name)
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 404

        sem_path = semantics_root / info["map_name"] / "semantics.yaml"
        if not sem_path.is_file():
            return jsonify(empty_semantics(info))

        data = yaml.safe_load(sem_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            return jsonify(empty_semantics(info))
        base = empty_semantics(info)
        for key in (
            "schema_version", "frame_id", "zones", "portals",
            "blind_corners", "interactive_elements", "affordances", "icons",
        ):
            if key in data and data[key] is not None:
                base[key] = data[key]
        return jsonify(base)

    @app.route("/api/maps/<map_name>/semantics", methods=["POST"])
    def api_save_semantics(map_name: str):
        try:
            info, _ = load_map_info(maps_root, map_name)
            payload = request.get_json(force=True, silent=False)
            normalized = normalize_semantics_payload(payload, info)
            sem_path = semantics_root / info["map_name"] / "semantics.yaml"
            write_yaml_atomic(sem_path, normalized)
            return jsonify({
                "ok": True,
                "path": str(sem_path),
                "semantics": normalized,
            })
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @app.route("/api/icons", methods=["GET"])
    def api_list_icons():
        icons = []
        if icons_root.is_dir():
            for p in sorted(icons_root.glob("*.png")):
                icons.append({
                    "file": p.name,
                    "label": p.stem.replace("_", " ").title(),
                    "url": f"/api/icons/file/{p.name}",
                    "custom": False,
                })
            custom_dir = icons_root / "custom"
            if custom_dir.is_dir():
                for p in sorted(custom_dir.glob("*.png")):
                    rel = f"custom/{p.name}"
                    icons.append({
                        "file": rel,
                        "label": p.stem.replace("_", " ").title(),
                        "url": f"/api/icons/file/{rel}",
                        "custom": True,
                    })
        return jsonify({"icons": icons})

    @app.route("/api/icons/file/<path:icon_relpath>", methods=["GET"])
    def api_get_icon_file(icon_relpath: str):
        target = (icons_root / icon_relpath).resolve()
        try:
            target.relative_to(icons_root.resolve())
        except ValueError:
            return jsonify({"error": "Forbidden path"}), 403
        if not target.is_file() or target.suffix.lower() != ".png":
            return jsonify({"error": "Icon not found"}), 404
        return send_file(str(target), mimetype="image/png")

    @app.route("/api/icons/upload", methods=["POST"])
    def api_upload_icon():
        if "file" not in request.files:
            return jsonify({"ok": False, "error": "Missing file field"}), 400
        f = request.files["file"]
        if not f.filename:
            return jsonify({"ok": False, "error": "Empty filename"}), 400
        safe = sanitize_filename(f.filename)
        if not safe.lower().endswith(".png"):
            safe += ".png"

        try:
            raw = f.read()
            with Image.open(io.BytesIO(raw)) as im:
                if im.format != "PNG":
                    return jsonify({"ok": False, "error": "File is not a valid PNG image"}), 400
                rgba = im.convert("RGBA")
                custom_dir = icons_root / "custom"
                custom_dir.mkdir(parents=True, exist_ok=True)
                dest = custom_dir / safe
                rgba.save(dest, format="PNG")
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Invalid PNG: {exc}"}), 400

        rel = f"custom/{safe}"
        return jsonify({
            "ok": True,
            "icon": {
                "file": rel,
                "label": Path(safe).stem.replace("_", " ").title(),
                "url": f"/api/icons/file/{rel}",
                "custom": True,
            },
        })

    return app


def main():
    parser = argparse.ArgumentParser(
        description="Web-based Semantic Map Annotator for social_perception"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--map-name", default="", help="Default map to open")
    parser.add_argument("--workspace-root", default="", help="Workspace root directory")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    app = create_app(
        workspace_root=args.workspace_root or None,
        default_map_name=args.map_name,
    )
    print(
        f"[semantic_map_annotator] Maps: {app.config['MAPS_ROOT']}\n"
        f"[semantic_map_annotator] Semantics: {app.config['SEMANTICS_ROOT']}\n"
        f"[semantic_map_annotator] Icons: {app.config['ICONS_ROOT']}\n"
        f"[semantic_map_annotator] Open http://{args.host}:{args.port} in your browser",
        flush=True,
    )
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()

