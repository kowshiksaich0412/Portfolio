"""Optional authoring utility. Generated HTML works without Python or a build step."""
from pathlib import Path
from html import escape
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = json.loads((ROOT / 'data/projects.json').read_text(encoding='utf-8'))
RESUME_CONTENT = json.loads((ROOT / 'data/resume.json').read_text(encoding='utf-8'))
CREDENTIALS = json.loads((ROOT / 'data/credentials.json').read_text(encoding='utf-8'))
CONTACT = RESUME_CONTENT['contact']
NAME = 'Kowshik Sai Chikolu'
GITHUB = 'https://github.com/kowshiksaich0412'
LINKEDIN = 'https://www.linkedin.com/in/chikolu-kowshik-sai/'
RESUME = ROOT / 'assets/documents/Kowshik-Sai-Chikolu-Resume.pdf'
PROFILE = next((ROOT / 'assets/images/profile' / name for name in ['kowshik-sai.webp', 'kowshik-sai.jpeg'] if (ROOT / 'assets/images/profile' / name).is_file()), ROOT / 'assets/images/profile/kowshik-sai.webp')
NAV = [('Home', 'index.html'), ('About', 'about.html'), ('Experience', 'experience.html'), ('Projects', 'projects.html'), ('Certifications', 'certifications.html'), ('Contact', 'contact.html')]
SKILLS = [
    ('Artificial Intelligence & Machine Learning', 'Supervised Learning · Unsupervised Learning · Classification · Regression · Deep Learning · Computer Vision · Natural Language Processing · Transfer Learning · Vision Transformers'),
    ('Programming', 'Python · JavaScript · SQL · Java · C · C++ · HTML5 · CSS3'),
    ('Generative AI', 'LLM Applications · Retrieval-Augmented Generation · Prompt Engineering · OpenAI API · Gemini API · LangChain · LangGraph'),
    ('Frameworks & Libraries', 'Scikit-learn · TensorFlow · PyTorch · Pandas · NumPy · OpenCV · Matplotlib · Seaborn · Hugging Face Transformers'),
    ('Backend & Web Development', 'Flask · FastAPI · Django · REST APIs · Node.js · Express.js · React fundamentals'),
    ('Databases', 'MySQL · PostgreSQL · MongoDB · SQLite · ChromaDB · TinyDB'),
    ('Developer Tools', 'Git · GitHub · VS Code · Jupyter Notebook · Postman'),
    ('Data Science', 'Exploratory Data Analysis · Data Preprocessing · Feature Engineering · Predictive Modeling · Statistical Analysis'),
]
EXPERIENCE = RESUME_CONTENT['experience']
PATHS = {
    'arrow': '<path d="M4 12h16m-6-6 6 6-6 6"/>',
    'external': '<path d="M14 4h6v6m0-6-9 9"/><path d="M10 4H5a1 1 0 0 0-1 1v14a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-5"/>',
    'github': '<path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-4a3.5 3.5 0 0 0-1-2.7c3.3-.4 6.8-1.6 6.8-7.3a5.7 5.7 0 0 0-1.6-4A5.3 5.3 0 0 0 20 .1S18.7-.3 16 1.6a14.8 14.8 0 0 0-8 0C5.3-.3 4 .1 4 .1A5.3 5.3 0 0 0 3.8 4a5.7 5.7 0 0 0-1.6 4c0 5.7 3.5 6.9 6.8 7.3A3.5 3.5 0 0 0 8 18v4" transform="translate(1 1) scale(.9)"/>',
    'linkedin': '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M7 10v7m0-10v.1M11 17v-7m0 3c0-4 6-4 6 0v4"/>',
    'theme': '<path d="M20.5 13A8.5 8.5 0 0 1 11 3.5 8.5 8.5 0 1 0 20.5 13Z"/>',
    'menu': '<path d="M4 6h16M4 12h16M4 18h16"/>',
    'file': '<path d="M14 3H5v18h14V8zM14 3v5h5M8 12h8M8 16h5"/>',
    'data': '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
    'model': '<circle cx="12" cy="12" r="3"/><path d="m5 5 5 5m4 4 5 5m0-14-5 5m-4 4-5 5"/><circle cx="4" cy="4" r="2"/><circle cx="20" cy="4" r="2"/><circle cx="4" cy="20" r="2"/><circle cx="20" cy="20" r="2"/>',
    'app': '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M7 6.5h.1M10 6.5h.1m-2 6-2 2 2 2m8-4 2 2-2 2"/>',
    'award': '<circle cx="12" cy="8" r="5"/><path d="m8 12-2 9 6-3 6 3-2-9"/>',
    'search': '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
}

def icon(name):
    return f'<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">{PATHS[name]}</svg>'

def external(url, text, cls='text-link'):
    return f'<a class="{cls}" href="{escape(url)}" target="_blank" rel="noopener noreferrer">{text}{icon("external")}<span class="sr-only"> (opens in a new tab)</span></a>'

def resume_link(prefix='', cls='button secondary'):
    if RESUME.is_file():
        return f'<a class="{cls}" href="{prefix}assets/documents/{RESUME.name}" download title="Download resume (PDF)">{icon("file")}Download resume</a>'
    return ''

def profile_image(cls='profile-photo', lazy=False):
    if not PROFILE.is_file():
        return ''
    width, height = (536, 736) if PROFILE.suffix == '.jpeg' else (160, 160)
    loading = 'loading="lazy"' if lazy else 'fetchpriority="high"'
    return f'<img src="assets/images/profile/{PROFILE.name}" alt="Kowshik Sai Chikolu" width="{width}" height="{height}" class="{cls}" decoding="async" {loading}>'

def certificate_image(record):
    label = record['title'] + (' — ' + record['recognition'] if record.get('recognition') else '')
    return f'''<a class="certificate-preview" href="{escape(record['asset'])}" target="_blank" rel="noopener noreferrer"><img src="{escape(record['asset'])}" alt="{escape(label)} certificate awarded to Chikolu Kowshik Sai" width="{record['width']}" height="{record['height']}" loading="lazy" decoding="async"><span class="sr-only">Open full certificate in a new tab</span></a>'''

def certificate_actions(record):
    title = escape(record['title'])
    links = external(record['asset'], f'View certificate<span class="sr-only"> — {title}</span>')
    if record.get('credential_url'):
        links += external(record['credential_url'], 'Coursera credential')
    return '<div class="certificate-actions">'+links+'</div>'

def certificate_card(record, heading=3):
    gold = '<span class="recognition-badge">Gold</span>' if record.get('recognition') == 'Gold' else '<span class="document-badge">Document supplied</span>'
    topic = f'<p>{escape(record["topic"])}</p>' if record.get('topic') else ''
    dates = f'Issued {record["date"]} · {record["period"]}' if record.get('period') else record['date']
    return f'''<article class="credential certificate-card" id="{record['id']}">{certificate_image(record)}<div class="certificate-body">{gold}<h{heading}>{escape(record['title'])}</h{heading}>{topic}<p>{escape(record['issuer'])}</p><p class="certificate-date">{escape(dates)}</p>{certificate_actions(record)}</div></article>'''

def internship_evidence(experience_id):
    records = [record for record in CREDENTIALS['internship_documents'] if record['experience'] == experience_id]
    public = [record for record in records if record.get('asset')]
    if public:
        figures = ''.join(f'<figure>{certificate_image(record)}<figcaption>{escape(record["title"])}</figcaption></figure>' for record in public)
        return f'<details class="internship-evidence"><summary>View {len(public)} supporting certificates</summary><div class="internship-evidence-grid">{figures}</div><p class="evidence-caption">Training, project and internship certificates for the same March–May 2026 internship.</p></details>'
    if records:
        return '<p class="evidence-caption">Completion certificate supplied · 120-hour internship.<br><a class="text-link" href="certifications.html#iidt-completion">View completion details'+icon('arrow')+'</a></p>'
    return ''

def header(active, prefix):
    links = ''.join(f'<a href="{prefix}{file}"'+(' aria-current="page"' if title == active else '')+f'>{title}</a>' for title, file in NAV)
    resume = resume_link(prefix) or f'<span class="resume-unavailable" title="Resume PDF has not been supplied">{icon("file")}Resume pending</span>'
    return f'''<a class="skip-link" href="#main-content">Skip to content</a>
    <header class="site-header"><div class="container header-inner">
      <a class="brand" href="{prefix}index.html"><span class="brand-mark" aria-hidden="true">K/</span><span>Kowshik Sai<span class="muted">.</span></span><span class="sr-only"> Chikolu — home</span></a>
      <nav class="site-nav" id="site-navigation" aria-label="Main navigation">{links}</nav>
      <div class="header-actions"><button class="icon-button theme-toggle" type="button" aria-label="Switch to dark theme" aria-pressed="false">{icon('theme')}</button>{resume}<button class="icon-button menu-toggle" type="button" aria-controls="site-navigation" aria-expanded="false" aria-label="Open navigation">{icon('menu')}</button></div>
    </div></header>'''

def footer(prefix):
    return f'''<footer class="site-footer"><div class="container"><div class="footer-top"><div><a class="brand" href="{prefix}index.html"><span class="brand-mark" aria-hidden="true">K/</span>{NAME}</a><p>Machine learning. Thoughtful systems. Practical engineering.</p></div><nav class="footer-nav" aria-label="Footer navigation"><a href="{prefix}about.html">About</a><a href="{prefix}projects.html">Projects</a><a href="{prefix}contact.html">Contact</a><a href="{GITHUB}" target="_blank" rel="noopener noreferrer">GitHub ↗<span class="sr-only"> (opens in a new tab)</span></a><a href="{LINKEDIN}" target="_blank" rel="noopener noreferrer">LinkedIn ↗<span class="sr-only"> (opens in a new tab)</span></a></nav></div><div class="footer-bottom"><span>© 2026 {NAME}. All rights reserved.</span><span>Built with HTML, CSS &amp; a little JavaScript.</span></div></div></footer>'''

def page(path, title, description, content, active='', structured=None, project=False, noindex=False):
    prefix = '../' if '/' in path else ''
    seo = json.dumps(structured or {'@context': 'https://schema.org', '@type': 'Person', 'name': NAME, 'jobTitle': 'AI/ML Engineer', 'sameAs': [GITHUB, LINKEDIN], 'knowsAbout': ['Machine Learning', 'Deep Learning', 'Generative AI', 'Python']}, ensure_ascii=False).replace('</', '<\\/')
    scripts = f'<script src="{prefix}assets/js/main.js" defer></script>'
    if path == 'projects.html':
        scripts += f'<script src="{prefix}assets/js/project-filter.js" defer></script>'
    certificate_styles = f'<link rel="stylesheet" href="{prefix}assets/css/certificates.css">' if path in ['certifications.html', 'experience.html'] else ''
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} | {NAME}</title><meta name="description" content="{escape(description, quote=True)}">
<meta name="color-scheme" content="light dark"><meta name="theme-color" content="#f8fafb">
<meta property="og:type" content="{'article' if project else 'website'}"><meta property="og:site_name" content="{NAME} — AI/ML Engineer"><meta property="og:title" content="{escape(title, quote=True)}"><meta property="og:description" content="{escape(description, quote=True)}">
<meta name="twitter:card" content="summary"><meta name="twitter:title" content="{escape(title, quote=True)}"><meta name="twitter:description" content="{escape(description, quote=True)}">
{'<meta name="robots" content="noindex, follow">' if noindex else ''}<link rel="icon" href="{prefix}assets/icons/favicon.svg" type="image/svg+xml">
<script src="{prefix}assets/js/theme.js"></script>
<link rel="stylesheet" href="{prefix}assets/css/variables.css"><link rel="stylesheet" href="{prefix}assets/css/main.css"><link rel="stylesheet" href="{prefix}assets/css/components.css">{f'<link rel="stylesheet" href="{prefix}assets/css/project.css">' if project else ''}<link rel="stylesheet" href="{prefix}assets/css/responsive.css">{certificate_styles}
<script type="application/ld+json">{seo}</script>{scripts}</head><body>{header(active, prefix)}<main id="main-content" tabindex="-1">{content}</main>{footer(prefix)}</body></html>'''
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding='utf-8')

def crumbs(current, project=False):
    prefix = '../' if project else ''
    mid = f'<a href="../projects.html">Projects</a><span aria-hidden="true">/</span>' if project else ''
    return f'<nav class="breadcrumbs" aria-label="Breadcrumb"><a href="{prefix}index.html">Home</a><span aria-hidden="true">/</span>{mid}<span aria-current="page">{escape(current)}</span></nav>'

def page_hero(title, eyebrow, lead, current=None, extra=''):
    return f'<div class="container page-hero">{crumbs(current or title)}<span class="eyebrow">{eyebrow}</span><h1>{title}</h1><p class="lead">{lead}</p>{extra}</div>'

def section_head(index, eyebrow, title, link=''):
    return f'<div class="section-head"><div><span class="eyebrow">{index} / {eyebrow}</span><h2>{title}</h2></div>{link}</div>'

def project_card(p, prefix=''):
    href = f'{prefix}projects/{p["slug"]}.html'
    tags = ''.join(f'<li>{escape(t)}</li>' for t in p['stack'][:4])
    cats = escape(json.dumps(p['categories']), quote=True)
    logo = p.get('logo')
    visual_src = prefix + logo['src'] if logo else f'{prefix}assets/images/projects/{p["slug"]}-card.svg'
    visual_width, visual_height = (logo['width'], logo['height']) if logo else (600, 230)
    visual_alt = escape(logo['alt']) if logo else ''
    visual_label = 'BRAND LOGO' if logo else 'ARCHITECTURE'
    return f'''<article class="project-card" data-project="{p['slug']}" data-categories="{cats}">
    <div class="project-visual {p['color']}"><span class="visual-label"><span>PROJECT / {p['number']}</span><span>{visual_label}</span></span><img src="{visual_src}" alt="{visual_alt}" width="{visual_width}" height="{visual_height}" loading="lazy"></div>
    <div class="project-card-body"><span class="project-category">{escape(p['eyebrow'])}</span><h3><a href="{href}">{escape(p['short_title'])}</a></h3><p>{escape(p['description'])}</p><ul class="tags" aria-label="Selected technologies">{tags}</ul><span class="sr-only">Full technology stack: {escape(', '.join(p['stack']))}</span><div class="project-achievement">{escape(p['achievement'])}</div><div class="card-links"><a class="text-link" href="{href}">View case study{icon('arrow')}</a>{external(GITHUB+'/'+p['repo'], icon('github')+'GitHub', 'text-link repo-link')}</div></div></article>'''

def skills():
    return '<div class="skills-grid">'+''.join(f'<article class="skill-card"><span class="skill-index">0{i+1} / TOOLKIT</span><h3>{escape(title)}</h3><p>{escape(text)}</p></article>' for i, (title, text) in enumerate(SKILLS))+'</div>'

def education():
    record = RESUME_CONTENT['education']
    return f'''<article class="education-card"><span class="eyebrow">{escape(record['duration'])}</span><h3>B.Tech in Computer Science<br>&amp; Engineering</h3><p>Specialization in Artificial Intelligence &amp; Machine Learning</p><p>{escape(record['institution'])}</p><p>Affiliated to {escape(record['university_affiliation'])}</p><p class="academic-classification">{escape(record['classification'])}</p><div class="academic-results"><div><strong>{escape(record['cgpa'])}<span class="muted">/10</span></strong><small>Academic CGPA</small></div><div><strong>{escape(record['percentage'])}<span class="muted">%</span></strong><small>Academic percentage</small></div></div></article>'''

def timeline(detailed=False):
    result = '<div class="timeline">'
    for record in EXPERIENCE:
        description = '<ul class="clean-list">'+''.join(f'<li>{escape(item)}</li>' for item in record['responsibilities'])+'</ul>' if detailed else f'<p>{escape(record["summary"])}</p>'
        evidence = internship_evidence(record['id']) if detailed else ''
        result += f'<article class="timeline-item" id="{record["id"]}"><span class="timeline-date">{escape(record["dates"])}</span><h3>{escape(record["organization"])}</h3><p class="timeline-role">{escape(record["role"])}</p>{description}{evidence}</article>'
    return result+'</div>'

def brand_logo(logo, prefix='', cls='creative-logo', lazy=True):
    loading = 'loading="lazy"' if lazy else 'fetchpriority="high"'
    return f'<img class="{cls}" src="{prefix}{escape(logo["src"])}" alt="{escape(logo["alt"])}" width="{logo["width"]}" height="{logo["height"]}" {loading} decoding="async">'

def creative():
    logo = next(project['logo'] for project in PROJECTS if project['slug'] == 'cinephile-telugu')
    return f'''<div class="creative-strip">{brand_logo(logo)}<div><span class="eyebrow">Beyond Engineering</span><h3>Mr. Cinephile Telugu</h3><p>Founder, independent film reviewer and content creator. Film criticism, technical cinema analysis and visual storytelling meet a structured 12-point review methodology—and a self-built editorial platform containing 169 reviews. My creative practice also spans editorial writing, video editing, digital content creation and audience development.</p><p class="creative-stats">Approximately 11,000 Instagram followers · 274 posts · As of 22 December 2026, supplied figures</p><div class="social-links">{external('https://www.instagram.com/mr_cinephile_telugu/', 'Instagram')}{external('https://linktr.ee/Mr_Cinephile', 'Creative links')}</div></div><a class="text-link" href="projects/cinephile-telugu.html">The engineering{icon('arrow')}</a></div>'''

def system_panel():
    nodes = [('data', 'Data & context', 'Images · conversations · structured records'), ('model', 'Models & intelligence', 'Machine learning · retrieval · AI providers'), ('app', 'Useful applications', 'Python APIs · responsive interfaces')]
    body = ''
    for i, (symbol, title, desc) in enumerate(nodes):
        if i:
            body += '<div class="pipeline-connector" aria-hidden="true"></div>'
        body += f'<div class="pipeline-node"><span class="node-symbol" aria-hidden="true">{icon(symbol)}</span><div><strong>{title}</strong><small>{desc}</small></div><span class="node-count">0{i+1}</span></div>'
    return f'''<aside class="system-panel" aria-label="Engineering approach: data and context, models and intelligence, useful applications"><div class="system-panel-top"><span>THE ENGINEERING APPROACH</span><span class="panel-dots" aria-hidden="true"><i></i><i></i><i></i></span></div><div class="system-body"><p class="system-caption">From data to something useful.</p>{body}</div><div class="system-panel-bottom"><span><i class="status-dot" aria-hidden="true"></i>DESIGNED WITH PURPOSE</span><span>PYTHON / AI / WEB</span></div></aside>'''

def certifications_page():
    jump_links = '<nav class="certificate-jump-links" aria-label="Certification sections"><a href="#machine-learning">Machine learning</a><a href="#technical-certificates">Technical certificates</a><a href="#internship-documents">Internship documents</a><a href="#learning-records">Additional learning</a></nav>'
    content = page_hero('Learning, with direction.', 'Certifications / Documented learning', 'AI, software engineering and technical foundations, supported by the certificate documents below. Internship evidence and additional learning records are grouped separately.', 'Certifications', extra=jump_links)
    ml = CREDENTIALS['learning'][0]
    courses = ''.join(f'<li>{escape(course)}</li>' for course in ml['courses'])
    content += f'''<section class="section container" aria-labelledby="machine-learning-heading">{section_head('01', 'Foundational specialization', '<span id="machine-learning-heading">Machine Learning Specialization</span>')}<article class="certificate-feature" id="machine-learning">{certificate_image(ml)}<div class="certificate-body"><span class="document-badge">Specialization · 3 courses</span><h3>Three courses. One learning path.</h3><p>{escape(ml['issuer'])}<br>Completed {escape(ml['date'])}</p><ul>{courses}</ul><p>Online, non-credit specialization. The certificate title is “Machine Learning”; its constituent courses are grouped here to avoid duplicate learning-path counts.</p>{certificate_actions(ml)}<p class="certificate-context" style="margin-top:16px;margin-bottom:0">Credential link as printed on the supplied certificate.</p></div></article></section>'''
    technical = ''.join(certificate_card(record) for record in CREDENTIALS['learning'][1:])
    content += f'''<section class="section container" id="technical-certificates" aria-labelledby="technical-heading">{section_head('02', 'Technical foundations', '<span id="technical-heading">Across the engineering toolkit.</span>')}<p class="certificate-context">Six Gold Certificates of Appreciation and a Java Full Stack course completion certificate. Wipro TalentNext and NASSCOM FutureSkills are the issuers shown for the foundation courses; the Cisco course titles do not imply a separate Cisco-issued professional certification. Completion dates are omitted where the documents do not show them.</p><div class="certificate-grid">{technical}</div></section>'''
    embrizon = [record for record in CREDENTIALS['internship_documents'] if record['experience'] == 'embrizon']
    iidt = next(record for record in CREDENTIALS['internship_documents'] if record['experience'] == 'iidt-blackbuck')
    content += f'''<section class="section container" id="internship-documents" aria-labelledby="internship-documents-heading">{section_head('03', 'Applied experience', '<span id="internship-documents-heading">The work behind the learning.</span>', '<a class="text-link" href="experience.html">Experience timeline'+icon('arrow')+'</a>')}<div class="internship-group" id="embrizon-documents"><h3>Embrizon Technologies</h3><p class="certificate-context">Machine Learning with Python · March–May 2026. Training, project and internship documents support the same internship and are not counted as three separate internships. Each document is dated 1 May 2026.</p><div class="certificate-grid">{''.join(certificate_card(record, heading=4) for record in embrizon)}</div></div><article class="completion-details" id="iidt-completion"><span class="document-badge">Completion certificate supplied</span><h3>IIDT / Blackbuck Engineers</h3><p>{escape(iidt['topic'])}<br>{escape(iidt['period'])}</p><p>Mentored by the International Institute of Digital Technologies, Tirupati, in collaboration with Blackbucks Engineers. Completion details are transcribed from the supplied certificate.</p><a class="text-link" href="experience.html#iidt-blackbuck">View internship details{icon('arrow')}</a></article></section>'''
    additional = ''
    for record in CREDENTIALS['additional_learning']:
        issuer = escape(record['issuer'])+' · ' if record['issuer'] else ''
        additional += f'<article class="credential" id="{record["id"]}">{icon("award")}<h3>{escape(record["title"])}</h3><p>{issuer}{escape(record["date"])}</p><p class="credential-note">Listed in the supplied resume or brief. Certificate document and credential link pending.</p></article>'
    content += f'''<section class="section container" id="learning-records" aria-labelledby="learning-records-heading">{section_head('04', 'Continued learning', '<span id="learning-records-heading">Additional learning records.</span>')}<div class="learning-records">{additional}</div><p class="certificate-context" style="margin-top:28px;margin-bottom:0">Certificate images are owner-supplied documents. Their contents have been reviewed for this portfolio; independent issuer verification is not claimed.</p></section>'''
    page('certifications.html', 'Certifications & Learning', 'Explore Kowshik Sai Chikolu’s Machine Learning specialization, Wipro TalentNext foundation and Java Full Stack certificates, and internship completion documents.', content, 'Certifications')

def homepage():
    featured = ''.join(project_card(p) for p in PROJECTS if p['featured'])
    compact = ''.join(f'<a class="compact-project" href="projects/{p["slug"]}.html"><span class="project-number">{p["number"]}</span><div><strong>{escape(p["short_title"])}</strong><small>{escape(p["eyebrow"])}</small></div>{icon("arrow")}</a>' for p in PROJECTS if not p['featured'])
    identity = f'<div class="hero-intro">{profile_image()}<span class="eyebrow">AI / ML Engineer · Python Developer</span></div>'
    content = f'''<section class="hero container" aria-labelledby="hero-heading"><div class="hero-grid"><div>{identity}<h1 id="hero-heading">Kowshik Sai<br><span class="name-end">Chikolu.</span></h1><p class="hero-title">Intelligent systems. Practical impact.</p><p class="hero-description">Building intelligent systems through machine learning, generative AI and practical software engineering.</p><div class="actions"><a class="button" href="projects.html">View projects{icon('arrow')}</a>{resume_link() or '<a class="button secondary" href="about.html">Get to know me</a>'}</div><div class="social-links">{external(GITHUB, icon('github')+'GitHub')}{external(LINKEDIN, icon('linkedin')+'LinkedIn')}<a href="mailto:{escape(CONTACT['email'])}">Email{icon('arrow')}</a></div></div>{system_panel()}</div><div class="hero-note"><span>ML / DEEP LEARNING / GENERATIVE AI / BACKEND</span><span>ENGINEERING FIRST. ALWAYS CURIOUS.</span></div></section>
    <div class="container"><div class="metrics" aria-label="Professional highlights"><div class="metric"><strong>09</strong><span>Engineering &amp; web projects</span></div><div class="metric"><strong>03</strong><span>Internships</span></div><div class="metric"><strong>8.38<span class="sr-only"> out of 10</span></strong><span>Academic CGPA / 10</span></div><div class="metric"><strong>99.88%</strong><span>Reported ViT project accuracy</span><small>Academic experiment; not field validated</small></div></div></div>
    <section class="section container" aria-labelledby="skills-heading">{section_head('01', 'Technical toolkit', '<span id="skills-heading">A foundation built to build.</span>', '<p>Tools and methods across the AI application lifecycle.<br>Experience varies by technology and project.</p>')}{skills()}</section>
    <section class="section container" aria-labelledby="featured-heading">{section_head('02', 'Selected engineering', '<span id="featured-heading">Ideas, implemented.</span>', '<a class="text-link" href="projects.html">All 9 projects'+icon('arrow')+'</a>')}<div class="project-grid">{featured}<div class="all-projects-card"><span class="big-arrow">{icon('arrow')}</span><span class="eyebrow">Keep exploring</span><h3>Different problems.<br>One engineering mindset.</h3><p>Classification, regression, responsive web experiences and automated publishing.</p><a class="text-link" href="projects.html">Explore the project index{icon('arrow')}</a></div></div></section>
    <section class="section container" aria-labelledby="more-heading">{section_head('03', 'More work', '<span id="more-heading">Beyond the featured five.</span>')}<div class="compact-projects">{compact}</div></section>
    <section class="section container"><div class="two-columns"><div>{section_head('04', 'Education', 'The academic foundation.')}{education()}</div><div>{section_head('05', 'Experience', 'Learning through practice.')}{timeline()}<a class="text-link" href="experience.html">View experience{icon('arrow')}</a></div></div></section>
    <section class="section container" aria-labelledby="certs-heading">{section_head('06', 'Continued learning', '<span id="certs-heading">Knowledge, kept moving.</span>', '<a class="text-link" href="certifications.html">All certifications'+icon('arrow')+'</a>')}<div class="cert-summary"><article class="cert-tile">{icon('award')}<h3>Machine Learning Specialization</h3><p>DeepLearning.AI &amp; Stanford Online · 29 June 2024<br><a href="certifications.html#machine-learning">View certificate</a></p></article><article class="cert-tile">{icon('award')}<h3>Modern AI · Gold</h3><p>Wipro TalentNext &amp; NASSCOM FutureSkills<br><a href="certifications.html#modern-ai">View certificate</a></p></article><article class="cert-tile">{icon('award')}<h3>Java Full Stack</h3><p>Wipro TalentNext · July–October 2025<br><a href="certifications.html#java-full-stack">View certificate</a></p></article></div></section>
    <section class="section container" aria-label="Beyond Engineering">{creative()}</section>
    <section class="section container contact-banner"><div><span class="eyebrow">Let’s connect</span><h2>Have an interesting problem?</h2><p>Let’s talk about machine learning, AI applications or thoughtful software.</p></div><a class="button" href="contact.html">Start a conversation{icon('arrow')}</a></section>'''
    page('index.html', 'AI/ML Engineer · Machine Learning & Python', 'Kowshik Sai Chikolu — AI/ML Engineer building machine learning, generative AI, computer vision and Python backend applications. Explore nine technical projects.', content, 'Home')

def main_pages():
    summary = 'I am an AI and Machine Learning engineering graduate with hands-on experience in developing intelligent applications, computer vision systems, predictive machine learning models, conversational AI solutions and Python-based backend services. My interests include transforming complex problems into practical, scalable and reliable technology solutions.'
    about = page_hero('Curiosity, translated<br>into working systems.', 'About / Engineering with intent', 'I’m Kowshik Sai Chikolu, an AI/ML Engineer working across machine learning, generative AI, data science and Python backend development.', 'About')
    about += f'''<section class="section container"><div class="two-columns"><div>{profile_image('about-profile', lazy=True)}<span class="eyebrow">The perspective</span><h2>From understanding data<br>to delivering applications.</h2></div><div><p>{summary}</p><p class="muted">My project work spans transformer-based image classification, conversational retrieval, voice interfaces, academic workflows and event-driven APIs. In two four-member academic projects, I led model development, coding and documentation.</p><div class="actions">{resume_link()}</div></div></div></section><section class="section container"><div class="two-columns"><div>{section_head('01', 'Education', '<span id="education">A focused foundation.</span>')}{education()}<p class="notice" style="margin-top:20px">Degree, grades and First Class with Distinction are listed in the supplied provisional certificate, issued 23 July 2026 for the April 2026 examination. Mode of study: Regular. Medium of instruction: English.</p></div><div>{section_head('02', 'Working principles', 'How I approach a problem.')}<div class="stack"><article class="content-card"><span class="eyebrow">01 / Understand</span><h3>Start with the problem.</h3><p>Choose data, models and interfaces in the context of the task they need to support.</p></article><article class="content-card"><span class="eyebrow">02 / Implement</span><h3>Connect the whole workflow.</h3><p>Think beyond a model notebook: input processing, APIs, persistence and an interface all shape the application.</p></article><article class="content-card"><span class="eyebrow">03 / Evaluate</span><h3>Make the limits visible.</h3><p>Distinguish documented experiments from verified outcomes and identify what needs further validation.</p></article></div></div></div></section><section class="section container">{section_head('03', 'Technical toolkit', 'Across the application lifecycle.')}{skills()}</section><section class="section container">{creative()}</section>'''
    page('about.html', 'About', 'Meet Kowshik Sai Chikolu: AI/ML engineering graduate, Python developer and academic team lead. Education, skills and engineering perspective.', about, 'About')
    exp = page_hero('Experience in practice.', 'Experience / Internship timeline', 'Three internships across 2025–2026 complement my academic and independent engineering projects.', 'Experience')
    exp += f'''<section class="section container"><h2 class="sr-only">Internship timeline and project leadership</h2><div class="two-columns"><div>{timeline(True)}</div><aside><div class="content-card"><span class="eyebrow">Applied learning</span><h3>The full modeling workflow.</h3><p>My internships covered structured-data preparation, exploratory analysis, feature engineering and the development and evaluation of machine learning models.</p><p>Roles and responsibilities follow the supplied resume. Embrizon and IIDT / Blackbuck completion documents support the listed periods and training. A Prowork certificate has not been supplied.</p><a class="text-link" href="certifications.html#internship-documents">Supporting documents{icon('arrow')}</a><div class="actions">{resume_link()}</div></div><div class="content-card" style="margin-top:20px"><span class="eyebrow">Project leadership</span><h3>Leading through implementation.</h3><p>Team lead for the Vision Transformer and GIST mentoring academic projects, with responsibilities in model development, implementation and technical documentation.</p><a class="text-link" href="projects.html">Explore the engineering work{icon('arrow')}</a></div></aside></div></section>'''
    page('experience.html', 'Internship Experience', 'Internship timeline for Kowshik Sai Chikolu: Embrizon, Prowork and IIDT / Blackbuck, with confirmed dates and transparent record status.', exp, 'Experience')
    categories = ['All Projects', 'Artificial Intelligence', 'Machine Learning', 'Deep Learning', 'Generative AI', 'NLP', 'Backend Development', 'Web Development']
    buttons = ''.join(f'<button class="filter-button" type="button" data-filter="{c}" aria-pressed="{str(i == 0).lower()}">{c}</button>' for i, c in enumerate(categories))
    projects = page_hero('An index of things built.', 'Projects / 09 engineering & web projects', 'From transformer representations to useful APIs. Explore the implementation, architecture, results and tradeoffs behind each project.', 'Projects')
    projects += f'''<section class="section container" aria-label="Project collection"><h2 class="sr-only">Project collection</h2><div class="filter-panel" hidden><label class="search-label" for="project-search">Search by project title, description or technology</label><div class="search-wrap">{icon('search')}<input class="project-search" type="search" id="project-search" placeholder="Try Python, computer vision, or Flask…" autocomplete="off" aria-controls="project-collection"></div><div class="filter-buttons" role="group" aria-label="Filter projects by category">{buttons}</div></div><noscript><p class="notice">All nine projects are shown below. Enable JavaScript to use search and category filters.</p></noscript><p class="results-status" id="results-status" role="status" aria-live="polite" aria-atomic="true">9 projects</p><div class="project-grid" id="project-collection">{''.join(project_card(p) for p in PROJECTS)}</div><div class="empty-state" id="empty-state" hidden><h2>No matching projects.</h2><p>Try another technology or reset the search and category filter.</p><button class="button secondary" type="button" id="clear-filters">Reset filters</button></div></section>'''
    page('projects.html', 'Engineering Projects', 'Explore nine machine learning, computer vision, generative AI, NLP, backend and web development projects by Kowshik Sai Chikolu. Search and filter the collection.', projects, 'Projects')
    certifications_page()
    contact = page_hero('Let’s build a connection.', 'Contact / Open a conversation', 'For engineering opportunities, project discussions or conversations about AI and practical software, send me an email or connect through my professional profiles.', 'Contact')
    contact += f'''<section class="section container"><div class="contact-grid"><a class="contact-option" href="{LINKEDIN}" target="_blank" rel="noopener noreferrer">{icon('linkedin')}<h2>Connect on LinkedIn.</h2><p>Professional conversations, engineering opportunities and project collaboration.</p><span>chikolu-kowshik-sai {icon('external')}</span><span class="sr-only"> (opens in a new tab)</span></a><a class="contact-option" href="{GITHUB}" target="_blank" rel="noopener noreferrer">{icon('github')}<h2>Explore the source.</h2><p>Browse the repositories and the implementation behind the portfolio projects.</p><span>kowshiksaich0412 {icon('external')}</span><span class="sr-only"> (opens in a new tab)</span></a></div><div class="two-columns" style="margin-top:32px"><div class="content-card"><span class="eyebrow">Resume</span><h3>A closer look at my background.</h3>{resume_link() or '<p>The latest resume PDF has not been supplied yet. Connect on LinkedIn for a professional conversation.</p>'}</div><div class="content-card"><span class="eyebrow">Direct contact</span><h3>Email me directly.</h3><div class="direct-contact"><a class="text-link" href="mailto:{escape(CONTACT['email'])}">{escape(CONTACT['email'])}{icon('arrow')}</a><a class="text-link" href="tel:{escape(CONTACT['phone_uri'])}">{escape(CONTACT['phone'])}</a><p>{escape(CONTACT['location'])}</p></div></div></div></section>'''
    page('contact.html', 'Contact', 'Connect with AI/ML Engineer Kowshik Sai Chikolu on LinkedIn and explore technical work on GitHub. Professional opportunities and project conversations.', contact, 'Contact')
    page('404.html', 'Page Not Found', 'This page could not be found. Return to Kowshik Sai Chikolu’s portfolio or explore the engineering project collection.', '<section class="container not-found"><span class="error-code">404 / PAGE NOT FOUND</span><h1>A small detour.</h1><p class="muted">The page you’re looking for may have moved, or the address may be incomplete. There’s plenty of engineering to explore from here.</p><div class="actions"><a class="button" href="index.html">Back to home'+icon('arrow')+'</a><a class="button secondary" href="projects.html">Explore projects</a></div></section>', noindex=True)

def diagram(p, card=False):
    """Original architecture graphics; these are diagrams, never application screenshots."""
    if card:
        # Short, intentionally abstract project-specific technical illustration.
        labels = {'vision-transformer': ['LEAF IMAGE', 'ViT / 768D', '14 CLASSES'], 'genius-ai-assistant': ['VOICE / TEXT', 'AI ROUTER', 'RESPONSE'], 'kastack-rag': ['MESSAGES', 'TF-IDF', 'RETRIEVAL'], 'gist-mentoring-system': ['3 ROLES', 'REST API', 'MySQL'], 'vera-ai-bot': ['CONTEXT', 'SCORING', 'SEND / SKIP'], 'loan-approval-prediction': ['8 FEATURES', 'CLASSIFIER', 'PREDICTION'], 'house-price-prediction': ['PROPERTY', 'REGRESSOR', 'ESTIMATE'], 'abkr-infra': ['10 PAGES', 'ENQUIRY', 'WHATSAPP'], 'cinephile-telugu': ['169 REVIEWS', 'PYTHON', 'STATIC HTML']}[p['slug']]
        nodes = ''
        for i, label in enumerate(labels):
            x = 18 + i * 202
            if i < 2:
                nodes += f'<path d="M{x+158} 105h42m-7-5 7 5-7 5" stroke="#607361" fill="none"/>'
            nodes += f'<rect x="{x}" y="62" width="158" height="86" rx="9" fill="#f7f8f4" stroke="#b5c1ad"/><text x="{x+16}" y="87" font-size="11" fill="#66775e">0{i+1}</text><text x="{x+79}" y="121" text-anchor="middle" font-size="12" fill="#284a35">{label}</text>'
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 230" width="600" height="230" font-family="Consolas,monospace">{nodes}<path d="M18 174h562" stroke="#77896d" stroke-opacity=".3"/><text x="18" y="199" font-size="9" fill="#52664d">INPUT → PROCESS → OUTPUT</text><text x="580" y="199" text-anchor="end" font-size="9" fill="#52664d">{p["number"]} / SYSTEM DESIGN</text></svg>'
    nodes = ''
    for i, label in enumerate(p['architecture']):
        y = 24 + i * 100
        if i < 3:
            nodes += f'<path d="M360 {y+70}v29m-5-7 5 7 5-7" stroke="#607361" fill="none" stroke-width="1.5"/>'
        nodes += f'<rect x="90" y="{y}" width="540" height="70" rx="8" fill="#f7f8f4" stroke="#b5c1ad"/><rect x="106" y="{y+16}" width="38" height="38" rx="6" fill="#e3ebdc"/><text x="125" y="{y+41}" text-anchor="middle" fill="#265e42" font-size="12">0{i+1}</text><text x="166" y="{y+42}" fill="#284a35" font-size="17">{escape(label)}</text>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 420" width="720" height="420" role="img" aria-labelledby="title desc" font-family="Consolas,monospace"><title id="title">{escape(p["short_title"])} architecture</title><desc id="desc">{escape(" → ".join(p["architecture"]))}</desc>{nodes}</svg>'

def evaluation():
    rows = [('ViT-Perceptron', [99.88, 99.88, 99.88, 99.88]), ('DenseNet121-Perceptron', [93.88, 94.65, 94.21, 93.83]), ('DenseNet121-NC', [86.53, 87.04, 86.91, 86.57]), ('DenseNet121-KNN-RNC', [79.24, 76.06, 79.90, 76.57])]
    table = ''.join('<tr><th scope="row">'+label+'</th>'+''.join(f'<td>{value:.2f}%</td>' for value in values)+'</tr>' for label, values in rows)
    chart = ''.join(f'<div class="chart-row"><span>{label}</span><span class="bar-track" aria-hidden="true"><span class="bar" style="width:{values[0]}%"></span></span><span>{values[0]:.2f}%</span></div>' for label, values in rows)
    return f'''<figure class="accuracy-chart" aria-describedby="chart-context"><figcaption>Reported academic accuracy comparison</figcaption>{chart}<div class="chart-note" id="chart-context">Bars use a 0–100% scale. Reported academic experimental values; not independently reproduced or field validated.</div></figure><div class="table-scroll" role="region" tabindex="0" aria-label="Detailed model evaluation results"><table class="results-table"><caption>Reported academic experimental results</caption><thead><tr><th scope="col">Model</th><th scope="col">Accuracy</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1-score</th></tr></thead><tbody>{table}</tbody></table></div>'''

def project_pages():
    for i, p in enumerate(PROJECTS):
        def sec(sid, title, body):
            return f'<section class="case-section" id="{sid}"><h2>{title}</h2>{body}</section>'
        def bullets(items):
            return '<ul>'+''.join(f'<li>{escape(item)}</li>' for item in items)+'</ul>'
        sections = [('overview', 'Overview'), ('problem', 'Problem & solution'), ('architecture', 'System architecture'), ('implementation', 'Core implementation'), ('technology', 'Technology stack')]
        body = sec('overview', 'Project overview', f'<p>{escape(p["overview"])}</p>')
        problem = f'<h3>Problem statement</h3><p>{escape(p["problem"])}</p><h3>Proposed solution</h3><p>{escape(p["solution"])}</p>'
        if p.get('objectives'):
            problem += '<h3>Objectives</h3>'+bullets(p['objectives'])
        body += sec('problem', 'The problem & the approach', problem)
        body += sec('architecture', 'System architecture', f'<figure class="architecture"><img src="../assets/images/projects/{p["slug"]}-architecture.svg" alt="{escape(" → ".join(p["architecture"]))}" width="720" height="420" loading="lazy"><figcaption>Conceptual architecture based on the documented project workflow. Original diagram; not an application screenshot.</figcaption></figure>')
        impl = ''.join(f'<h3>{escape(item["title"])}</h3><p>{escape(item["text"])}</p>' for item in p['implementation'])
        if p.get('endpoints'):
            impl += '<h3>Documented API surface</h3><div class="endpoints">'+''.join(f'<code>{escape(endpoint)}</code>' for endpoint in p['endpoints'])+'</div>'
        body += sec('implementation', 'Core implementation', impl)
        body += sec('technology', 'Technology stack', '<ul class="tags" aria-label="Project technology stack">'+''.join(f'<li>{escape(t)}</li>' for t in p['stack'])+'</ul>')
        if p.get('contributions'):
            sections.append(('contributions', 'Individual contributions'))
            body += sec('contributions', 'Individual contributions', bullets(p['contributions']))
        sections += [('results', 'Evaluation & results'), ('limitations', 'Limitations'), ('future', 'Future improvements'), ('screenshots', 'Screenshots'), ('source', 'Source code')]
        body += sec('results', 'Evaluation & results', f'<p>{escape(p["results"])}</p>'+(evaluation() if p['slug'] == 'vision-transformer' else ''))
        body += sec('limitations', 'Limitations & evidence', bullets(p['limitations']))
        body += sec('future', 'Future improvements', '<p>Potential next steps, not completed features:</p>'+bullets(p['future']))
        body += sec('screenshots', 'Screenshot gallery', '<div class="screenshots-note"><p>Real application screenshots have not been supplied. The architecture diagrams on this page describe the workflow until approved screenshots are available. No simulated application images are presented as evidence.</p></div>')
        body += sec('source', 'Explore the implementation', f'<div class="project-source"><p>Read the source in the project repository.</p>{external(GITHUB+"/"+p["repo"], icon("github")+"View on GitHub", "button")}</div>')
        nav = ''.join(f'<a href="#{sid}">{title}</a>' for sid, title in sections)
        role = escape(p.get('role', p.get('role_note', 'Contribution title pending confirmation')))
        metadata = f'<dl class="project-metadata"><div><dt>Context</dt><dd>{escape(p["context"])}</dd></div><div><dt>Role</dt><dd>{role}</dd></div><div><dt>{"Team" if p.get("team") else "Project category"}</dt><dd>{escape(p.get("team", p["categories"][0]))}</dd></div></dl>'
        related = [PROJECTS[(i+1) % len(PROJECTS)], PROJECTS[(i+2) % len(PROJECTS)]]
        project_label = f'<span class="eyebrow">Project {p["number"]} / {escape(p["eyebrow"])}</span>'
        if p.get('logo'):
            project_label = f'<div class="project-brand">{brand_logo(p["logo"], prefix="../", cls="project-brand-logo", lazy=False)}{project_label}</div>'
        content = f'''<div class="container page-hero project-hero">{crumbs(p['short_title'], True)}{project_label}<h1>{escape(p['title'])}</h1><p class="lead">{escape(p['description'])}</p><div class="actions">{external(GITHUB+'/'+p['repo'], icon('github')+'View repository', 'button')}<a class="button secondary" href="../projects.html">All projects{icon('arrow')}</a></div></div><div class="container">{metadata}<div class="case-layout"><nav class="case-nav" aria-label="On this page"><span>IN THIS CASE STUDY</span>{nav}</nav><article aria-label="{escape(p['short_title'])} case study">{body}</article></div></div><section class="section container">{section_head('Next', 'Keep exploring', 'Related engineering.')}<div class="related-projects">{''.join(project_card(r, '../') for r in related)}</div></section>'''
        schema = {'@context': 'https://schema.org', '@type': 'SoftwareSourceCode', 'name': p['title'], 'description': p['description'], 'codeRepository': GITHUB+'/'+p['repo'], 'programmingLanguage': [t for t in p['stack'] if t in ['Python', 'JavaScript', 'HTML', 'HTML5', 'CSS', 'CSS3', 'SQL']], 'about': p['categories']}
        # Do not attribute unconfirmed personal contributions in structured data.
        if p.get('role'):
            schema['contributor'] = {'@type': 'Person', 'name': NAME}
        page(f'projects/{p["slug"]}.html', p['title'], p['description'], content, 'Projects', schema, project=True)

def main():
    for folder in ['assets/images/profile', 'assets/images/projects', 'assets/images/certifications', 'assets/images/creative', 'assets/documents', 'assets/icons', 'templates']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    for p in PROJECTS:
        for variant in ['card', 'architecture']:
            (ROOT / f'assets/images/projects/{p["slug"]}-{variant}.svg').write_text(diagram(p, variant == 'card'), encoding='utf-8')
    homepage()
    main_pages()
    project_pages()
    subprocess.run([sys.executable, str(ROOT / 'scripts/configure-seo.py')], check=True)
    print('Generated 16 static HTML pages and 18 original SVG project diagrams.')

if __name__ == '__main__':
    main()
