"""Capture crisp real Chinese WebUI screenshots via Playwright."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/synapflow-bio/runs/bio03_eval/screenshots")
URL = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:7861"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/data/synapflow/cache/ms-playwright")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1480, "height": 900})
        page.goto(URL, wait_until="networkidle")
        page.click("#btnReset")
        page.wait_for_timeout(400)

        # 1) Teach 3 associations & show live firing/synapses
        for t, l in [("苹果", "水果"), ("天空", "蓝色"), ("大海", "蓝色")]:
            page.fill("#teachText", t)
            page.fill("#teachLabel", l)
            page.click("#btnTeach")
            page.wait_for_timeout(500)
        page.fill("#testText", "苹果")
        page.click("#btnTest")
        page.wait_for_timeout(700)
        page.screenshot(path=str(OUT_DIR / "01_assoc_teaching_and_canvas.png"))

        # 2) Correction + GPU1 sleep consolidation
        page.fill("#teachText", "苹果")
        page.fill("#teachLabel", "食物")
        page.click("#btnTeach")
        page.wait_for_timeout(600)
        page.click("#btnSleep")
        page.wait_for_timeout(1200)
        page.screenshot(path=str(OUT_DIR / "02_correction_dual_gpu_sleep.png"))

        # 3) Bio World (MiniGrid strict 2x2 + Noisy-TV + active foveation + GPU1 consolidation)
        page.click('.tab[data-tab="world"]')
        page.click('.w-scene[data-m="strict_2x2"]')
        page.wait_for_timeout(400)
        for _ in range(3):
            page.click("#btnWorldStep")
            page.wait_for_timeout(250)
        page.click("#btnWorldConsolidate")
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT_DIR / "03_bioworld_minigrid_2x2.png"))

        # 4) Raw Chinese sentence self-supervised learning + surprisal curve
        page.click('.tab[data-tab="seq"]')
        for _ in range(3):
            for s in ["苹果是一种水果。", "香蕉是一种水果。", "小猫喜欢吃鱼。"]:
                page.fill("#seqInput", s)
                page.click("#btnSeqLearn")
                page.wait_for_timeout(200)
        page.fill("#genPrompt", "苹果")
        page.click("#btnGen")
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT_DIR / "04_seq_learning_and_surprisal.png"))

        # 5) Zero-hardcoding L2 dendritic QA (unseen "西瓜"!)
        page.click('.tab[data-tab="qa"]')
        page.click("#btnQaSeed")
        page.wait_for_timeout(600)
        page.fill("#qaFact", "西瓜是一种水果。")
        page.click("#btnQaAbsorb")
        page.wait_for_timeout(400)
        page.fill("#qaAsk", "西瓜是什么？")
        page.click("#btnQaAsk")
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT_DIR / "05_zero_hardcoding_dendritic_qa.png"))

        browser.close()
    print("Captured 5 screenshots ->", OUT_DIR)


if __name__ == "__main__":
    main()
