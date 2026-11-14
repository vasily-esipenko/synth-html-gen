import json
import re
from pathlib import Path
from time import perf_counter

from playwright.sync_api import sync_playwright

from .documents import make_target

MEASURE_FIELDS = """(page) => {
    const bounds = page.getBoundingClientRect();
    const fields = [...page.querySelectorAll('[id]')]
        .filter(el => !el.id.startsWith('layout-'));
    const normalize = s => s.replace(/\\s+/g, ' ').trim();
    const results = fields.map(el => {
        let visible = true;
        for (let p = el; p; p = p.parentElement) {
            const style = getComputedStyle(p);
            if (style.display === 'none' || style.visibility !== 'visible'
                || Number(style.opacity) < 0.1) visible = false;
        }
        const range = document.createRange();
        range.selectNodeContents(el);
        const rects = [...range.getClientRects()]
            .filter(r => r.width > 0 && r.height > 0);
        const inside = rects.length && rects.every(r => {
            if (r.left < bounds.left - 1 || r.top < bounds.top - 1
                || r.right > bounds.right + 1
                || r.bottom > bounds.bottom + 1) return false;
            for (let p = el; p && p !== page; p = p.parentElement) {
                const s = getComputedStyle(p), b = p.getBoundingClientRect();
                if (/(hidden|clip|scroll|auto)/.test(s.overflowX)
                    && (r.left < b.left - 1 || r.right > b.right + 1))
                    return false;
                if (/(hidden|clip|scroll|auto)/.test(s.overflowY)
                    && (r.top < b.top - 1 || r.bottom > b.bottom + 1))
                    return false;
            }
            return true;
        });
        return {id: el.id, text: normalize(el.innerText || ''),
            valid: Boolean(visible && inside
                && parseFloat(getComputedStyle(el).fontSize) >= 6
                && normalize(el.innerText || '')
                    === normalize(el.textContent)),
            rects: rects.map(r => [r.left, r.top, r.right, r.bottom])};
    });
    for (let i = 0; i < results.length; i++) {
        for (let j = i + 1; j < results.length; j++) {
            const overlaps = results[i].rects.some(a =>
                results[j].rects.some(b =>
                    Math.min(a[2], b[2]) - Math.max(a[0], b[0]) > 2
                    && Math.min(a[3], b[3]) - Math.max(a[1], b[1]) > 2));
            if (overlaps) {
                results[i].valid = false;
                results[j].valid = false;
            }
        }
    }
    return results;
}"""


class Renderer:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.runtime = sync_playwright().start()
        self.browser = self.runtime.chromium.launch()

    def render(
        self, html: str, pages: list[dict], spec: dict, output: Path
    ) -> dict:
        started = perf_counter()
        context = self.browser.new_context(
            java_script_enabled=False,
            device_scale_factor=1,
            service_workers="block",
        )
        context.route("**/*", lambda route: route.abort())
        try:
            browser_page = context.new_page()
            browser_page.set_default_timeout(self.config["timeout_ms"])
            render_css = """
                html, body { margin:0 !important; padding:0 !important; }
                .page { box-sizing:border-box !important;
                    position:relative !important; margin:0 !important;
                    transform:none !important; overflow:visible !important; }
                *, *::before, *::after { animation:none !important;
                    transition:none !important; }
                """
            browser_page.set_content(
                html.replace("</html>", f"<style>{render_css}</style></html>"),
                wait_until="load",
            )
            if not browser_page.locator("img[src]").evaluate_all(
                "images => images.every(img => "
                "img.complete && img.naturalWidth > 0)"
            ):
                raise ValueError("An embedded image failed to load")
            rows = []
            for index, page in enumerate(pages):
                browser_page.set_viewport_size(
                    {"width": page["width"], "height": page["height"]}
                )
                element = browser_page.locator(".page").nth(index)
                element.evaluate(
                    """(el, size) => {
                        el.style.setProperty('width', size.width+'px',
                            'important');
                        el.style.setProperty('height', size.height+'px',
                            'important');
                    }""",
                    {"width": page["width"], "height": page["height"]},
                )
                measured = element.evaluate(MEASURE_FIELDS)
                invalid = [r["id"] for r in measured if not r["valid"]]
                for field in measured:
                    key = re.sub(r"__(?:[2-9]|[1-9]\d+)$", "", field["id"])
                    if field["text"] != page["values"][key]:
                        invalid.append(field["id"])
                if invalid:
                    raise ValueError(f"Hidden/clipped/overlapping: {invalid}")
                name = f"page_{index + 1:03d}"
                element.screenshot(
                    path=str(output / f"{name}.jpg"),
                    type="jpeg",
                    quality=self.config["jpeg_quality"],
                    scale="css",
                )
                target = make_target(spec, page)
                (output / f"{name}.json").write_text(
                    json.dumps(target, ensure_ascii=False, indent=2)
                )
                rows.append(
                    {
                        "file_name": f"{name}.jpg",
                        "page_index": index,
                        "ground_truth": json.dumps(target, ensure_ascii=False),
                    }
                )
            return {
                "pages": rows,
                "render_seconds": perf_counter() - started,
            }
        finally:
            context.close()

    def close(self) -> None:
        self.browser.close()
        self.runtime.stop()
