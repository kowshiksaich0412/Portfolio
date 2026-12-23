"""Optional axe-core audit in local Chrome. Test tooling is never shipped.

Requires playwright and a locally available axe.min.js (for example from axe-core).
"""
from pathlib import Path
import argparse
import json
import sys
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axe', required=True, type=Path)
    parser.add_argument('--chrome')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    paths = ['index.html', 'about.html', 'experience.html', 'projects.html', 'certifications.html', 'contact.html', '404.html']
    paths += ['projects/'+p['slug']+'.html' for p in json.loads((ROOT / 'data/projects.json').read_text(encoding='utf-8'))]
    output = ROOT / 'test-results'
    output.mkdir(exist_ok=True)
    results = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=args.chrome)
        for theme in ['light', 'dark']:
            for width in [390, 1440]:
                context = browser.new_context(viewport={'width': width, 'height': 1000}, color_scheme=theme, reduced_motion='reduce')
                context.add_init_script(f"localStorage.setItem('portfolio-theme-v2', {json.dumps(theme)});")
                page = context.new_page()
                for path in paths:
                    page.goto(args.base_url.rstrip('/')+'/'+path)
                    page.add_script_tag(path=str(args.axe))
                    audit = page.evaluate("""async () => {
                        const results = await axe.run(document, {runOnly: {type: 'tag', values: ['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa','best-practice']}});
                        return {violations: results.violations, incomplete: results.incomplete.map(item => ({id:item.id,impact:item.impact})), passes: results.passes.length};
                    }""")
                    results.append({'page': path, 'theme': theme, 'width': width, **audit})
                    if audit['violations']:
                        print('FAIL:', theme, width, path, [item['id'] for item in audit['violations']], flush=True)
                    if path == 'index.html':
                        page.locator('img[loading="lazy"]').evaluate_all('(images) => images.forEach(image => image.loading = "eager")')
                        page.wait_for_function('Array.from(document.images).every(image => image.complete && image.naturalWidth > 0)')
                        page.screenshot(path=str(output / f'home-{theme}-{width}-final.png'), full_page=True)
                print(f'Completed axe scans: {theme} / {width}px / {len(paths)} pages.', flush=True)
                context.close()
        browser.close()
    (output / 'accessibility-report.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    count = sum(len(item['violations']) for item in results)
    print(f'{"PASS" if not count else "FAIL"}: {len(results)} page/theme/viewport axe scans; {count} automated violations. Manual checks are still required.')
    return bool(count)

if __name__ == '__main__': sys.exit(main())
