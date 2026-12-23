"""Validate the static public site using the Python standard library."""
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
MAIN_PAGES = ['index.html', 'about.html', 'experience.html', 'projects.html', 'certifications.html', 'contact.html', '404.html']
PROJECT_SLUGS = ['vision-transformer', 'genius-ai-assistant', 'kastack-rag', 'gist-mentoring-system', 'vera-ai-bot', 'loan-approval-prediction', 'house-price-prediction', 'abkr-infra', 'cinephile-telugu']
CSS = ['variables', 'main', 'components', 'responsive', 'project', 'certificates']
JS = ['main', 'theme', 'project-filter']

def public_files(root=ROOT):
    files = MAIN_PAGES + [f'projects/{slug}.html' for slug in PROJECT_SLUGS]
    files += [f'assets/css/{name}.css' for name in CSS] + [f'assets/js/{name}.js' for name in JS]
    files += [f'assets/images/projects/{slug}-{variant}.svg' for slug in PROJECT_SLUGS for variant in ['card', 'architecture']]
    files += ['assets/icons/favicon.svg', 'robots.txt', '.nojekyll']
    config_path = ROOT / 'site-config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    for item in config.get('public_assets', []):
        candidate = Path(item)
        if not isinstance(item, str) or candidate.is_absolute() or '..' in candidate.parts or '\\' in item:
            raise ValueError(f'Invalid public asset path: {item!r}')
        if not item.startswith(('assets/images/', 'assets/documents/')) or candidate.suffix.lower() not in {'.webp', '.png', '.jpg', '.jpeg', '.avif', '.svg', '.pdf'}:
            raise ValueError(f'Unsupported public asset: {item}')
        files.append(item)
    if config.get('production_url'):
        files.append('sitemap.xml')
    return set(files)

class Document(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.ids, self.refs, self.metas, self.links = [], [], [], []
        self.headings, self.images, self.script_json = [], [], []
        self.title = ''
        self.in_title = self.in_json = self.in_nav = False
        self.main_navigation = []
        self.feed(text)

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if attrs.get('id'):
            self.ids.append(attrs['id'])
        if tag == 'title':
            self.in_title = True
        if tag == 'meta':
            self.metas.append(attrs)
        if tag == 'nav' and attrs.get('aria-label') == 'Main navigation':
            self.in_nav = True
        if tag == 'a' and self.in_nav:
            self.main_navigation.append(attrs.get('href', ''))
        if tag in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
            self.headings.append(tag)
        if tag == 'img':
            self.images.append(attrs)
        if tag == 'script' and attrs.get('type') == 'application/ld+json':
            self.in_json = True
        if tag == 'link':
            self.links.append(attrs)
        for attr in ['href', 'src', 'poster']:
            if attrs.get(attr):
                self.refs.append(attrs[attr])
        if attrs.get('srcset'):
            self.refs += [part.strip().split()[0] for part in attrs['srcset'].split(',')]

    def handle_endtag(self, tag):
        if tag == 'title': self.in_title = False
        if tag == 'script': self.in_json = False
        if tag == 'nav': self.in_nav = False

    def handle_data(self, data):
        if self.in_title: self.title += data
        if self.in_json: self.script_json.append(data)

def validate(root=ROOT, staged=False):
    root = root.resolve()
    errors, warnings = [], []
    try:
        allowed = public_files(root)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return [str(exc)], []
    pages = [root / path for path in sorted(allowed) if path.endswith('.html')]
    documents = {}
    for item in allowed:
        path = root / item
        if not path.is_file():
            errors.append(f'Missing required public file: {item}')
        elif path.is_symlink():
            errors.append(f'Symlink cannot be deployed: {item}')
    for path in pages:
        if not path.is_file(): continue
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding='utf-8')
        doc = Document(text)
        documents[path] = doc
        duplicate_ids = [key for key, count in Counter(doc.ids).items() if count > 1]
        if duplicate_ids: errors.append(f'{relative}: duplicate IDs: {duplicate_ids}')
        if not doc.title.strip(): errors.append(f'{relative}: missing title')
        descriptions = [meta.get('content', '') for meta in doc.metas if meta.get('name') == 'description']
        if len(descriptions) != 1 or not descriptions[0].strip(): errors.append(f'{relative}: missing/duplicate description')
        for prop in ['og:title', 'og:description', 'og:type']:
            if not any(meta.get('property') == prop and meta.get('content') for meta in doc.metas): errors.append(f'{relative}: missing {prop}')
        for name in ['twitter:card', 'twitter:title', 'twitter:description', 'viewport']:
            if not any(meta.get('name') == name and meta.get('content') for meta in doc.metas): errors.append(f'{relative}: missing {name}')
        if doc.headings.count('h1') != 1: errors.append(f'{relative}: expected exactly one h1')
        if 'main-content' not in doc.ids: errors.append(f'{relative}: missing main content target')
        if 'lang="en"' not in text: errors.append(f'{relative}: missing language')
        expected_nav = {('../' if path.parent.name == 'projects' else '')+name for name in MAIN_PAGES[:6]}
        if set(doc.main_navigation) != expected_nav: errors.append(f'{relative}: incomplete main navigation')
        for image in doc.images:
            if 'alt' not in image: errors.append(f'{relative}: image missing alt: {image.get("src")}')
            if not image.get('width') or not image.get('height'): errors.append(f'{relative}: image has no layout dimensions')
        for raw in doc.script_json:
            try: json.loads(raw)
            except json.JSONDecodeError: errors.append(f'{relative}: invalid JSON-LD')
        if not doc.script_json: errors.append(f'{relative}: missing structured data')
        if re.search(r'(?:sk-[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC )?PRIVATE KEY-----)', text):
            errors.append(f'{relative}: possible secret in public HTML')
    titles = [doc.title for doc in documents.values()]
    if len(titles) != len(set(titles)): errors.append('Page titles are not unique')
    descriptions = [next((m['content'] for m in doc.metas if m.get('name') == 'description'), '') for doc in documents.values()]
    if len(descriptions) != len(set(descriptions)): errors.append('Meta descriptions are not unique')
    for path, doc in documents.items():
        for ref in doc.refs:
            parts = urlsplit(ref)
            if parts.scheme in ['https', 'http', 'mailto', 'tel']: continue
            if parts.scheme or parts.netloc or ref.startswith(('/', '\\')):
                errors.append(f'{path.name}: invalid or root-relative URL: {ref}')
                continue
            target = (path.parent / unquote(parts.path)).resolve() if parts.path else path
            try: target_relative = target.relative_to(root).as_posix()
            except ValueError:
                errors.append(f'{path.name}: local path escapes public root: {ref}')
                continue
            if not target.is_file(): errors.append(f'{path.name}: broken reference: {ref}'); continue
            if target_relative not in allowed: errors.append(f'{path.name}: reference outside public allowlist: {ref}')
            if parts.fragment and target.suffix == '.html':
                target_doc = documents.get(target)
                if target_doc and unquote(parts.fragment) not in target_doc.ids: errors.append(f'{path.name}: missing anchor: {ref}')
    for item in allowed:
        path = root / item
        if not path.is_file(): continue
        if path.suffix == '.svg':
            try: ET.parse(path)
            except ET.ParseError: errors.append(f'Invalid SVG: {item}')
        if path.suffix == '.css':
            for ref in re.findall(r'url\([\'"]?([^\)\'"\s]+)', path.read_text(encoding='utf-8')):
                if not ref.startswith('data:') and not (path.parent / ref).is_file(): errors.append(f'{item}: broken CSS asset: {ref}')
    if staged:
        actual = {path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file()}
        for item in actual - allowed: errors.append(f'Unexpected file in public package: {item}')
    for asset, label in [('assets/documents/Kowshik-Sai-Chikolu-Resume.pdf', 'Resume PDF')]:
        if not (root / asset).is_file(): warnings.append(f'{label} not supplied; no download/image link rendered.')
    if not any((root / 'assets/images/profile' / name).is_file() for name in ['kowshik-sai.webp', 'kowshik-sai.jpeg']):
        warnings.append('Profile photograph not supplied; no image link rendered.')
    config = json.loads((ROOT / 'site-config.json').read_text(encoding='utf-8'))
    if not config.get('production_url'):
        warnings.append('Production URL not supplied; canonical URLs and sitemap intentionally omitted.')
        for path, doc in documents.items():
            if any(link.get('rel') == 'canonical' for link in doc.links): errors.append(f'{path.name}: canonical exists without configured production URL')
    if not errors: print(f'PASS: {len(documents)} pages; {len(allowed)} public files; links, anchors, navigation, metadata, IDs, JSON-LD, SVG and asset references valid.')
    return errors, warnings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--staged', action='store_true', help='Reject every file outside the public allowlist.')
    args = parser.parse_args()
    errors, warnings = validate(args.root, args.staged)
    for warning in warnings: print('INFO:', warning)
    for error in errors: print('ERROR:', error)
    sys.exit(bool(errors))
