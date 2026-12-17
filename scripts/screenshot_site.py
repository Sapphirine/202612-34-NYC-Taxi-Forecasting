"""Screenshot the project website at desktop and phone width, light and dark (visual QA, slide images).
Needs: pip install playwright && python -m playwright install chromium-headless-shell
Usage: python scripts/screenshot_site.py [out_dir]     (default outputs/screenshots)
"""
import os
import sys
import time

from playwright.sync_api import sync_playwright

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "outputs", "screenshots")
os.makedirs(OUT, exist_ok=True)
url = "file://" + os.path.join(ROOT, "site", "index.html")
with sync_playwright() as p:
    b = p.chromium.launch()
    for name, vp in [("desktop", {"width": 1440, "height": 900}), ("phone", {"width": 390, "height": 844})]:
        for theme in ("light", "dark"):
            page = b.new_page(viewport=vp, color_scheme=theme, device_scale_factor=1)
            errs = []
            page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errs.append(str(e)))
            page.goto(url, wait_until="networkidle")
            time.sleep(4)
            page.screenshot(path=os.path.join(OUT, f"site_{name}_{theme}.png"), full_page=True)
            w = page.evaluate("document.documentElement.scrollWidth")
            print(f"{name} {theme}: scrollWidth={w} (viewport {vp['width']}), errors={errs[:5]}", flush=True)
            page.close()
    b.close()
