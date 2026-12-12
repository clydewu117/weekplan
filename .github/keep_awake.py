"""Open the hosted demo in a real browser and wake it if Streamlit has put it to sleep.

It only loads the page. It never presses "Run agent", so it uses no LLM credits.
"""
import sys
import time

from playwright.sync_api import sync_playwright

URL = "https://weekplan-eep500.streamlit.app/"
TIMEOUT_S = 240


def app_loaded(page) -> bool:
    # The app itself is rendered inside an iframe, so look in every frame.
    return any(f.get_by_role("heading", name="1 · This week").count() for f in page.frames)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
    wake = page.get_by_role("button", name="get this app back up")
    deadline = time.time() + TIMEOUT_S
    clicked = False
    while time.time() < deadline:
        if app_loaded(page):
            page.wait_for_timeout(10_000)  # stay connected briefly so it counts as a visit
            print("App is up" + (" (it was asleep and has been woken)." if clicked else "."))
            browser.close()
            sys.exit(0)
        if not clicked and wake.count():
            print("App is asleep; waking it.")
            wake.first.click()
            clicked = True
        page.wait_for_timeout(2_000)
    print(f"App did not load within {TIMEOUT_S} s. Page text: {page.inner_text('body')[:300]!r}")
    browser.close()
    sys.exit(1)
