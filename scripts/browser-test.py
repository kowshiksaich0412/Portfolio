"""Optional Chrome/Playwright regression checks; not required to view the site.

Install the test dependency with: python -m pip install playwright
Use --chrome with a local Chrome/Chromium executable, or install Playwright Chromium.
"""
from pathlib import Path
import argparse
import json
import sys
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = [360, 390, 768, 1024, 1440, 1920]
PAGES = ['index.html', 'about.html', 'experience.html', 'projects.html', 'certifications.html', 'contact.html', '404.html']
PROJECTS = json.loads((ROOT / 'data/projects.json').read_text(encoding='utf-8'))
PAGES += ['projects/'+p['slug']+'.html' for p in PROJECTS]

def run(base, chrome=None):
    artifacts = ROOT / 'test-results'
    artifacts.mkdir(exist_ok=True)
    errors, console_errors = [], []
    checks = 0
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=chrome)
        context = browser.new_context(viewport={'width': 1440, 'height': 1000}, color_scheme='light', reduced_motion='reduce')
        page = context.new_page()
        def capture(filename):
            page.locator('img[loading="lazy"]').evaluate_all('(images) => images.forEach(image => image.loading = "eager")')
            page.wait_for_function('Array.from(document.images).every(image => image.complete && image.naturalWidth > 0)')
            page.screenshot(path=str(artifacts / filename), full_page=True)
        page.on('pageerror', lambda exc: console_errors.append(str(exc)))
        page.on('response', lambda response: console_errors.append(f'HTTP {response.status}: {response.url}') if response.status >= 400 and response.url.startswith(base) else None)
        for width in WIDTHS:
            page.set_viewport_size({'width': width, 'height': 1000})
            for path in PAGES:
                page.goto(base+'/'+path, wait_until='networkidle')
                assert page.locator('h1').count() == 1, path
                overflow = page.evaluate('document.documentElement.scrollWidth > window.innerWidth')
                if overflow: errors.append(f'Horizontal overflow at {width}px: {path}')
                checks += 1
            print(f'PASS: {width}px — 16 pages, headings and horizontal overflow.', flush=True)
        page.set_viewport_size({'width': 1440, 'height': 1000})
        page.goto(base+'/index.html')
        capture('home-1440.png')
        page.keyboard.press('Tab')
        assert page.locator('.skip-link').evaluate('(el) => el === document.activeElement')
        page.keyboard.press('Enter')
        assert page.evaluate('document.activeElement.id') == 'main-content'
        checks += 2
        page.locator('.theme-toggle').click()
        assert page.locator('html').get_attribute('data-theme') == 'dark'
        assert page.locator('.theme-toggle').get_attribute('aria-pressed') == 'true'
        page.reload()
        assert page.locator('html').get_attribute('data-theme') == 'dark'
        page.goto(base+'/projects/vision-transformer.html')
        assert page.locator('html').get_attribute('data-theme') == 'dark'
        page.goto(base+'/index.html')
        capture('home-dark-1440.png')
        page.locator('.theme-toggle').click()
        checks += 4
        page.goto(base+'/projects.html')
        assert page.locator('[data-project]:visible').count() == 9
        for button in page.locator('[data-filter]').all():
            category = button.get_attribute('data-filter')
            button.click()
            expected = sum(category == 'All Projects' or category in p['categories'] for p in PROJECTS)
            assert page.locator('[data-project]:visible').count() == expected, category
            assert button.get_attribute('aria-pressed') == 'true'
            checks += 1
        page.get_by_role('button', name='All Projects', exact=True).click()
        for query, expected in [('pYtOrCh', 1), ('Pillow', 1), ('Flask', 4), ('VERA', 1), ('no-such-project', 0), ('<script>alert(1)</script>', 0)]:
            page.locator('#project-search').fill(query)
            assert page.locator('[data-project]:visible').count() == expected, query
            checks += 1
        assert page.locator('#empty-state').is_visible()
        page.locator('#clear-filters').click()
        assert page.locator('[data-project]:visible').count() == 9
        assert page.locator('#project-search').evaluate('(el) => el === document.activeElement')
        page.get_by_role('button', name='Deep Learning', exact=True).click()
        page.locator('#project-search').fill('Flask')
        assert page.locator('[data-project]:visible').count() == 0
        page.locator('#clear-filters').click()
        checks += 3
        # Follow every case-study link from the actual collection.
        links = page.locator('.card-links > a:first-child').evaluate_all('(els) => els.map(el => el.href)')
        for link in links:
            page.goto(link)
            assert page.locator('#architecture img').is_visible()
            assert page.locator('a[href^="https://github.com/"]').count() > 0
            checks += 1
        page.set_viewport_size({'width': 390, 'height': 844})
        page.goto(base+'/index.html')
        menu = page.locator('.menu-toggle')
        assert menu.is_visible() and not page.locator('.site-nav').is_visible()
        menu.click()
        assert menu.get_attribute('aria-expanded') == 'true'
        assert page.locator('.site-nav').is_visible()
        page.keyboard.press('Escape')
        assert menu.get_attribute('aria-expanded') == 'false'
        assert menu.evaluate('(el) => el === document.activeElement')
        menu.click()
        page.locator('.site-nav').get_by_role('link', name='Projects', exact=True).click()
        assert page.url.endswith('/projects.html')
        page.goto(base+'/index.html')
        capture('home-390.png')
        resume_exists = (ROOT / 'assets/documents/Kowshik-Sai-Chikolu-Resume.pdf').is_file()
        assert bool(page.locator('a[download]').count()) == resume_exists, 'Resume availability must match its download links.'
        checks += 6
        context.close()
        # No-JS fallback: the page must retain all content and usable mobile navigation.
        offline = browser.new_context(java_script_enabled=False, viewport={'width': 360, 'height': 800}, color_scheme='light')
        raw = offline.new_page()
        raw.goto(base+'/projects.html')
        assert raw.locator('[data-project]:visible').count() == 9
        assert raw.locator('.site-nav').is_visible()
        assert not raw.locator('.filter-panel').is_visible()
        checks += 3
        offline.close()
        # The refreshed design opens light even when the OS prefers dark.
        themed = browser.new_context(color_scheme='dark')
        themed_page = themed.new_page()
        themed_page.goto(base+'/index.html')
        assert themed_page.locator('html').get_attribute('data-theme') == 'light'
        themed_page.emulate_media(color_scheme='light')
        assert themed_page.locator('html').get_attribute('data-theme') == 'light'
        checks += 2
        themed.close()
        # Plain local-file preview requires no server or build step.
        local = browser.new_page()
        local.goto((ROOT / 'projects.html').as_uri())
        assert local.locator('[data-project]:visible').count() == 9
        local.locator('#project-search').fill('VERA')
        assert local.locator('[data-project]:visible').count() == 1
        checks += 2
        browser.close()
    if console_errors: errors.extend(console_errors)
    report = {'checks': checks, 'pages': len(PAGES), 'widths': WIDTHS, 'errors': errors, 'browser': 'Chromium / local Chrome' if chrome else 'Playwright Chromium'}
    (artifacts / 'browser-report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for error in errors: print('ERROR:', error)
    print(f'{"PASS" if not errors else "FAIL"}: {checks} browser checks; {len(errors)} errors. Screenshots and report in test-results/.')
    return bool(errors)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--chrome')
    args = parser.parse_args()
    sys.exit(run(args.base_url.rstrip('/'), args.chrome))
