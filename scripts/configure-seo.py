"""Configure canonical metadata and a sitemap after a real website URL is supplied."""
from pathlib import Path
from urllib.parse import urlsplit
from html import escape
import argparse
import json
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

def configure(base_url=None):
    config_path = ROOT / 'site-config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if base_url is not None:
        config['production_url'] = base_url.rstrip('/')
    base = config.get('production_url')
    if base:
        parts = urlsplit(base)
        if parts.scheme != 'https' or not parts.hostname or parts.query or parts.fragment or parts.username or parts.password or '..' in parts.path.split('/'):
            raise ValueError('Use a confirmed HTTPS public URL with optional repository subpath; no query, fragment or credentials.')
        config['production_url'] = base = base.rstrip('/')
    pages = sorted(list(ROOT.glob('*.html')) + list((ROOT / 'projects').glob('*.html')))
    urls = []
    for path in pages:
        text = path.read_text(encoding='utf-8')
        text = re.sub(r'<link rel="canonical"[^>]*>\s*', '', text)
        text = re.sub(r'<meta property="og:url"[^>]*>\s*', '', text)
        text = re.sub(r'<script id="deployment-base">.*?</script>', '', text, flags=re.S)
        if base and path.name != '404.html':
            relative = path.relative_to(ROOT).as_posix()
            url = base + '/' + ('' if relative == 'index.html' else relative)
            urls.append(url)
            tags = f'<link rel="canonical" href="{escape(url, quote=True)}"><meta property="og:url" content="{escape(url, quote=True)}">'
            text = text.replace('</head>', tags+'</head>')
        if base and path.name == '404.html':
            base_path = urlsplit(base).path.rstrip('/')+'/'
            # A custom 404 is served at the missing route, not at /404.html.
            # Set the confirmed deployment subpath before any relative assets load.
            script = '<script id="deployment-base">if(location.protocol!=="file:"){const base=document.createElement("base");base.href=new URL('+json.dumps(base_path)+',location.origin).href;document.head.prepend(base);}</script>'
            text = text.replace('<meta name="viewport"', script+'<meta name="viewport"', 1)
        path.write_text(text, encoding='utf-8')
    sitemap = ROOT / 'sitemap.xml'
    robots = 'User-agent: *\nAllow: /\n'
    if base:
        ET.register_namespace('', 'http://www.sitemaps.org/schemas/sitemap/0.9')
        ns = '{http://www.sitemaps.org/schemas/sitemap/0.9}'
        tree = ET.Element(ns+'urlset')
        for url in urls:
            ET.SubElement(ET.SubElement(tree, ns+'url'), ns+'loc').text = url
        ET.ElementTree(tree).write(sitemap, encoding='utf-8', xml_declaration=True)
        robots += f'\nSitemap: {base}/sitemap.xml\n'
    elif sitemap.exists(): sitemap.unlink()
    (ROOT / 'robots.txt').write_text(robots, encoding='utf-8')
    config_path.write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    print(f'SEO configured for {base}.' if base else 'Production URL pending: no canonical URLs or sitemap generated.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', help='Confirmed public HTTPS URL, including a repository subpath if applicable.')
    configure(parser.parse_args().base_url)
