#!/usr/bin/env python3
"""Generate clean top-down architectural RGBA PNG icons (128x128) for the semantic map editor."""

import math
from pathlib import Path
from PIL import Image, ImageDraw

SIZE = 128
SS = 2  # supersampling factor for crisp anti-aliased edges
W = SIZE * SS
H = SIZE * SS


def new_canvas():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def save_icon(img: Image.Image, path: Path):
    resample = getattr(Image, "Resampling", Image).LANCZOS
    out = img.resize((SIZE, SIZE), resample)
    out.save(path, format="PNG")


def make_door(color_leaf, color_frame, restricted=False):
    img = new_canvas()
    d = ImageDraw.Draw(img)
    # Wall jambs
    d.rectangle([16, 150, 56, 186], fill=(50, 55, 62, 255))
    d.rectangle([200, 150, 240, 186], fill=(50, 55, 62, 255))
    # Threshold bar
    d.rectangle([56, 162, 200, 174], fill=color_frame)
    # Door swing arc
    d.arc([56 - 144, 168 - 144, 56 + 144, 168 + 144], start=270, end=360, fill=color_frame, width=6)
    # Door leaf (open slightly or perpendicular)
    d.rectangle([56, 28, 72, 168], fill=color_leaf, outline=(30, 30, 30, 255), width=4)
    # Hinge dot
    d.ellipse([48, 160, 64, 176], fill=(40, 40, 40, 255))
    if restricted:
        # Lock / badge circle
        d.ellipse([130, 86, 186, 142], fill=(210, 45, 45, 255), outline=(255, 255, 255, 255), width=5)
        d.line([144, 100, 172, 128], fill=(255, 255, 255, 255), width=7)
        d.line([172, 100, 144, 128], fill=(255, 255, 255, 255), width=7)
    else:
        # Green check badge
        d.ellipse([130, 86, 186, 142], fill=(34, 160, 85, 255), outline=(255, 255, 255, 255), width=5)
        d.line([144, 115, 155, 126, 174, 102], fill=(255, 255, 255, 255), width=7, joint="curve")
    return img


def make_emergency_exit():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    # Red frame
    d.rounded_rectangle([24, 24, 232, 232], radius=24, fill=(205, 45, 45, 255), outline=(255, 255, 255, 255), width=8)
    # White door opening
    d.rectangle([58, 52, 146, 204], fill=(250, 250, 250, 255))
    # Inner tilted green leaf
    d.polygon([(58, 52), (118, 68), (118, 192), (58, 204)], fill=(34, 170, 90, 255))
    # Running arrow pointing right
    d.rectangle([136, 114, 182, 142], fill=(255, 255, 255, 255))
    d.polygon([(176, 94), (214, 128), (176, 162)], fill=(255, 255, 255, 255))
    return img


def make_elevator():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    # Shaft outer frame
    d.rounded_rectangle([22, 26, 234, 230], radius=14, fill=(62, 74, 88, 255), outline=(25, 30, 38, 255), width=6)
    # Cabin interior
    d.rectangle([40, 44, 216, 198], fill=(226, 236, 244, 255), outline=(90, 108, 126, 255), width=4)
    # Sliding twin doors
    d.rectangle([48, 190, 124, 214], fill=(42, 157, 143, 255), outline=(25, 65, 60, 255), width=4)
    d.rectangle([132, 190, 208, 214], fill=(42, 157, 143, 255), outline=(25, 65, 60, 255), width=4)
    # Up/Down arrows inside cabin
    d.polygon([(102, 76), (78, 116), (126, 116)], fill=(45, 70, 95, 255))
    d.rectangle([92, 114, 112, 154], fill=(45, 70, 95, 255))
    d.polygon([(154, 156), (130, 116), (178, 116)], fill=(45, 70, 95, 255))
    d.rectangle([144, 78, 164, 118], fill=(45, 70, 95, 255))
    return img


def make_chair():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    # Base casters (subtle cross)
    d.line([54, 140, 202, 140], fill=(70, 78, 86, 255), width=10)
    d.line([128, 66, 128, 206], fill=(70, 78, 86, 255), width=10)
    # Seat cushion
    d.rounded_rectangle([54, 72, 202, 206], radius=34, fill=(46, 196, 182, 255), outline=(24, 92, 86, 255), width=6)
    # Armrests
    d.rounded_rectangle([32, 88, 58, 184], radius=12, fill=(38, 120, 115, 255), outline=(20, 62, 60, 255), width=4)
    d.rounded_rectangle([198, 88, 224, 184], radius=12, fill=(38, 120, 115, 255), outline=(20, 62, 60, 255), width=4)
    # Backrest (top)
    d.rounded_rectangle([46, 36, 210, 82], radius=20, fill=(28, 138, 130, 255), outline=(20, 62, 60, 255), width=6)
    return img


def make_table():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    # Drop shadow
    d.rounded_rectangle([28, 52, 234, 212], radius=20, fill=(0, 0, 0, 65))
    # Tabletop wood
    d.rounded_rectangle([22, 44, 228, 204], radius=20, fill=(198, 134, 74, 255), outline=(105, 62, 28, 255), width=7)
    # Inner bevel grain lines
    d.rounded_rectangle([38, 60, 212, 188], radius=12, outline=(168, 108, 54, 255), width=4)
    for y in (92, 124, 156):
        d.line([48, y, 202, y], fill=(176, 114, 58, 190), width=4)
    return img


def make_vending_machine():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([32, 20, 224, 236], radius=14, fill=(52, 58, 68, 255), outline=(20, 22, 28, 255), width=6)
    # Display glass front
    d.rounded_rectangle([48, 36, 174, 172], radius=8, fill=(244, 162, 97, 255), outline=(255, 228, 196, 255), width=4)
    # Shelves with snacks
    for row_y in (66, 104, 142):
        d.line([54, row_y, 168, row_y], fill=(60, 40, 25, 255), width=5)
        for idx, col_x in enumerate((64, 96, 128)):
            c = [(231, 111, 81, 255), (42, 157, 143, 255), (233, 196, 106, 255)][idx % 3]
            d.rectangle([col_x, row_y - 22, col_x + 22, row_y - 4], fill=c, outline=(40, 40, 40, 255), width=2)
    # Keypad panel
    d.rectangle([184, 48, 212, 144], fill=(210, 218, 226, 255))
    for ky in (60, 82, 104, 126):
        d.ellipse([190, ky, 200, ky + 10], fill=(40, 48, 56, 255))
        d.ellipse([202, ky, 210, ky + 8], fill=(230, 80, 50, 255))
    # Dispenser tray
    d.rounded_rectangle([48, 186, 208, 220], radius=6, fill=(28, 32, 38, 255), outline=(140, 150, 160, 255), width=3)
    return img


def make_reception_desk():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    # Curved reception desk top view
    d.arc([24, 52, 232, 260], start=180, end=360, fill=(105, 62, 28, 255), width=62)
    d.arc([30, 58, 226, 254], start=182, end=358, fill=(208, 148, 92, 255), width=48)
    # Straight front lip bar
    d.rounded_rectangle([24, 156, 232, 206], radius=16, fill=(184, 122, 68, 255), outline=(105, 62, 28, 255), width=6)
    # Computer monitor on desk
    d.rectangle([98, 114, 158, 134], fill=(38, 44, 52, 255), outline=(210, 220, 230, 255), width=3)
    d.rectangle([120, 134, 136, 148], fill=(38, 44, 52, 255))
    # Bell / icon
    d.ellipse([172, 168, 198, 194], fill=(244, 211, 94, 255), outline=(120, 90, 20, 255), width=3)
    return img


def make_plant():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    cx, cy = W // 2, H // 2
    # Outer pot ring
    d.ellipse([cx - 66, cy - 66, cx + 66, cy + 66], fill=(166, 102, 58, 255), outline=(92, 50, 24, 255), width=6)
    d.ellipse([cx - 50, cy - 50, cx + 50, cy + 50], fill=(78, 52, 34, 255))
    # Layered leafy rosette
    for i in range(8):
        ang = i * (2 * math.pi / 8.0)
        lx = cx + math.cos(ang) * 58
        ly = cy + math.sin(ang) * 58
        d.ellipse([lx - 34, ly - 34, lx + 34, ly + 34], fill=(56, 163, 75, 255), outline=(28, 92, 42, 255), width=4)
    for i in range(6):
        ang = (i + 0.5) * (2 * math.pi / 6.0)
        lx = cx + math.cos(ang) * 32
        ly = cy + math.sin(ang) * 32
        d.ellipse([lx - 26, ly - 26, lx + 26, ly + 26], fill=(98, 198, 86, 255), outline=(38, 118, 48, 255), width=3)
    d.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(144, 224, 110, 255))
    return img


def make_restroom():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([24, 24, 232, 232], radius=24, fill=(42, 157, 143, 255), outline=(255, 255, 255, 255), width=8)
    # Divider
    d.line([128, 54, 128, 202], fill=(255, 255, 255, 255), width=7)
    # Left figure (circle head + trapezoid torso)
    d.ellipse([66, 58, 98, 90], fill=(255, 255, 255, 255))
    d.rounded_rectangle([60, 96, 104, 154], radius=10, fill=(255, 255, 255, 255))
    d.rectangle([66, 150, 78, 198], fill=(255, 255, 255, 255))
    d.rectangle([86, 150, 98, 198], fill=(255, 255, 255, 255))
    # Right figure (circle head + dress triangle)
    d.ellipse([158, 58, 190, 90], fill=(255, 255, 255, 255))
    d.polygon([(174, 96), (146, 166), (202, 166)], fill=(255, 255, 255, 255))
    d.rectangle([158, 164, 170, 198], fill=(255, 255, 255, 255))
    d.rectangle([178, 164, 190, 198], fill=(255, 255, 255, 255))
    return img


def make_coffee_machine():
    img = new_canvas()
    d = ImageDraw.Draw(img)
    # Machine body
    d.rounded_rectangle([32, 32, 224, 224], radius=18, fill=(76, 52, 42, 255), outline=(36, 24, 18, 255), width=6)
    # Top warming plate
    d.rounded_rectangle([48, 48, 208, 106], radius=10, fill=(138, 106, 86, 255))
    # Control lights
    d.ellipse([66, 66, 88, 88], fill=(231, 111, 81, 255))
    d.ellipse([104, 66, 126, 88], fill=(46, 196, 182, 255))
    d.ellipse([142, 66, 164, 88], fill=(233, 196, 106, 255))
    # Cup top-down view
    d.ellipse([84, 122, 172, 210], fill=(246, 242, 236, 255), outline=(180, 170, 160, 255), width=5)
    d.ellipse([98, 136, 158, 196], fill=(102, 60, 34, 255))
    d.arc([158, 154, 194, 180], start=270, end=90, fill=(246, 242, 236, 255), width=10)
    return img


def main():
    pkg_root = Path(__file__).resolve().parent.parent
    icons_dir = pkg_root / "assets" / "icons"
    custom_dir = icons_dir / "custom"
    icons_dir.mkdir(parents=True, exist_ok=True)
    custom_dir.mkdir(parents=True, exist_ok=True)
    (custom_dir / ".gitkeep").touch()

    catalog = {
        "door_free.png": make_door((64, 196, 112, 255), (34, 150, 78, 255), restricted=False),
        "door_restricted.png": make_door((224, 92, 82, 255), (190, 44, 44, 255), restricted=True),
        "emergency_exit.png": make_emergency_exit(),
        "elevator.png": make_elevator(),
        "chair.png": make_chair(),
        "table.png": make_table(),
        "vending_machine.png": make_vending_machine(),
        "reception_desk.png": make_reception_desk(),
        "plant.png": make_plant(),
        "restroom.png": make_restroom(),
        "coffee_machine.png": make_coffee_machine(),
    }

    for fname, img in catalog.items():
        save_icon(img, icons_dir / fname)
        print(f"Generated {icons_dir / fname}")


if __name__ == "__main__":
    main()
