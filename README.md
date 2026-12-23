# Kowshik Sai Chikolu — AI/ML Engineering Portfolio

A complete static portfolio presenting machine learning, deep learning, generative AI, data science and Python backend work. The site includes six main pages, nine project case studies and a custom 404 page. Engineering content leads; the creative platform appears as a compact supporting section.

## Preview

Open `index.html` directly in a browser. No installation, npm, framework, runtime backend or build is required. For a local HTTP preview, run from this folder:

```powershell
python -m http.server 8000 --bind 127.0.0.1
```

Then open <http://127.0.0.1:8000>. Use `Ctrl+C` to stop the server. Direct local-file previews work as well; browser storage behavior may vary for `file:` URLs.

## Structure

```text
index.html / about.html / experience.html / projects.html
certifications.html / contact.html / 404.html
projects/                  Nine self-contained project case studies
assets/css/                Variables, main layout, components, responsive, case-study styles
assets/js/                 Theme, navigation, project search and filtering
assets/images/profile/     Optional genuine profile photograph
assets/images/projects/    Original architecture SVGs; approved screenshots may be added
assets/images/certifications/  Approved redacted certificate assets
assets/images/creative/    Approved creative work
assets/documents/          Approved public resume
assets/icons/              SVG favicon
data/projects.json         Structured project authoring content
data/resume.json           Resume-backed contact, education and internship records
data/credentials.json      Certificate titles, dates, image sources and document groups
templates/                 Project authoring reference (not published)
scripts/                   Optional generation, validation, SEO, packaging and browser QA
.github/workflows/pages.yml  Manual GitHub Pages deployment workflow
site-config.json           Confirmed production URL and approved asset allowlist
CONTENT-CHECKLIST.md        Missing assets, unconfirmed details and publication requirements
TESTING.md                 Executed checks and limitations
```

The brief’s structure is preserved. Additional optional authoring/QA scripts, `site-config.json`, `TESTING.md` and `.nojekyll` support reproducible content updates, public-only packaging and deployment. `dist/` and `test-results/` are local ignored outputs.

## Technology and behavior

HTML5, CSS3, vanilla JavaScript, SVG and optional Python 3.11 standard-library utilities. Segoe UI / native system fallbacks keep typography local with no font, analytics, icon-library or API requests. There is no runtime dependency or fake contact/prediction form.

All important content is in the checked-in HTML. The design opens in light mode with white, soft mint, powder blue and pastel surfaces, including the hero diagram and primary skill panel. JavaScript progressively adds accessible navigation, an optional locally persisted theme toggle, and multi-category project filtering combined with case-insensitive title/description/technology search. The refreshed palette defaults to light regardless of OS settings or preferences saved by the previous design; explicit choices in the updated theme toggle still persist. Without JavaScript all project cards and mobile navigation remain accessible in light mode. Theme storage failures fall back to the current session.

## Updating content

Generated HTML is committed and can be edited directly. For repeatable updates, use the optional authoring source:

1. Edit projects in `data/projects.json`.
2. Edit resume-backed contact, education and internship records in `data/resume.json`, certificate records in `data/credentials.json`, and shared sections in `scripts/build-site.py`.
3. Run `python scripts/build-site.py` to regenerate static pages and original SVG diagrams. This overwrites manual HTML edits.
4. Run `python scripts/configure-seo.py` to apply the configured production URL (or remove stale canonical metadata if none is configured).
5. Run validation and prepare the public package.

The authoring generator is not needed to view or deploy the checked-in pages. Avoid changing generated HTML and authoring data independently: future generation would discard the direct edits.

## Adding a project

Copy an object in `data/projects.json`. Supply a unique `slug`, project titles, categories, description, achievement, actual stack, confirmed repository name, context, architecture steps, implementation notes, results, limitations and proposed future work. Include `role` and `contributions` only when confirmed. `featured` controls homepage prominence. Use `templates/project-template.html` as the content reference.

The current homepage intentionally features the specified five projects, and `diagram()` contains project-specific card labels. For a new project, add its three short labels there, add the slug to `PROJECT_SLUGS` in `scripts/validate-site.py`, and update the displayed nine-project counts and descriptions. The explicit slug list is a deployment safeguard. Keep primary homepage content engineering-focused.

## Certificates

Certificate content lives in `data/credentials.json`: eight supplied learning documents, four internship documents and six additional learning records whose documents remain pending. The six Gold foundation certificates are separate records. The Machine Learning specialization and its three courses stay grouped. The Embrizon training, project and internship certificates all support the same internship.

Only eleven certificate images are approved for public display. The unredacted IIDT image contains a student registration number and is deliberately excluded; its non-sensitive completion facts are included. Supply a properly redacted public copy before enabling an image link for it. Do not upload the original to a public repository or hosting package.

The optional importer copies approved JPEGs into `assets/images/certifications/`, removes EXIF/XMP, IPTC and comment metadata without recompression, and adds each exact public path to the deployment allowlist:

```powershell
python scripts/import-certificates.py --source-dir "PATH-TO-CERTIFICATE-FOLDER"
python scripts/build-site.py
python scripts/validate-site.py
python scripts/prepare-deployment.py
```

When adding a certificate, use a unique ID, exact title, issuer, date only when visible, source filename, reviewed public asset path and intrinsic dimensions. A record with `asset: null` is not copied. Add a credential URL only when supplied by the actual document; link availability does not establish issuer verification. The imported public copies retain the original pixels. No dates are inferred from identifiers, and no scores are inferred from the Gold badge. The Cisco-titled foundation courses are Wipro TalentNext/NASSCOM documents, not a claim of Cisco-issued professional certification.

Certificate images open at full size through ordinary links. Experience-page evidence uses native keyboard-accessible `<details>`, so both features work without JavaScript. `assets/css/certificates.css` styles these two pages. Originals in the supplied source directory remain unchanged.

Education facts in `data/resume.json` are also supported by the supplied provisional certificate, issued 23 July 2026 for the April 2026 examination. It corroborates the degree, university affiliation, First Class with Distinction, 8.38 CGPA and 80.83%. The original scan contains personal, family and academic identifiers and is not copied into the workspace or approved for deployment. Only non-sensitive academic facts are stored, with `education.provisional_certificate.public_asset` set to `null`. A public scan would require a separately reviewed redacted copy.

## Resume, profile and screenshots

The supplied resume and portrait are now included at:

- `assets/documents/Kowshik-Sai-Chikolu-Resume.pdf`
- `assets/images/profile/kowshik-sai.jpeg`

The portrait is the original 536×736 JPEG with EXIF/XMP, IPTC and comment metadata removed from the public copy; pixel data was not changed or recompressed. The PDF is copied without modification. Original files in Downloads remain untouched. The generator also supports `assets/images/profile/kowshik-sai.webp` if a reviewed WebP is supplied in the future.

To replace these assets, use real approved files and review their exact entries in `public_assets` in `site-config.json`. The generator renders resume links and the photo only when the files exist. Validation deliberately fails if linked optional files were not approved for packaging. Update intrinsic dimensions in `profile_image()` if the replacement photo has different dimensions. CSS displays the portrait without distortion on Home and About.

The optional standard-library importer copies a PDF, removes personal metadata from a JPEG copy without recompression, and updates the asset allowlist:

```powershell
python scripts/import-assets.py --resume "PATH-TO-RESUME.pdf" --photo "PATH-TO-PORTRAIT.jpeg"
python scripts/build-site.py
```

Check image orientation and content after replacement. Updating the files does not extract professional facts automatically: update `data/resume.json` and any related project/certification content from the new document, then regenerate and validate.

Add genuine, approved project screenshots with descriptive alt text, intrinsic width/height and `loading="lazy"` where appropriate. Add their paths to `public_assets`; insert the gallery markup into the project authoring source. Architecture images are original diagrams and are explicitly labeled; they are not screenshots. Keep conversation data, academic reports, student records and team details private.

The contact page includes the resume-backed email, phone and city-level location. Update these records in `data/resume.json` only from confirmed information, then regenerate. Header, hero, About, Experience and Contact resume links use the same public PDF.

## Validation

```powershell
python scripts/validate-site.py
node --check assets/js/theme.js
node --check assets/js/main.js
node --check assets/js/project-filter.js
python scripts/prepare-deployment.py
python scripts/validate-site.py --root dist --staged
```

Python checks internal links, fragments, titles/descriptions, navigation, duplicate IDs, asset references, dimensions/alt attributes, JSON-LD, SVG syntax, invalid paths, missing required files, public allowlist boundaries and common secret patterns. Optional missing resume/photo/domain items are informational, not broken links. This is not a comprehensive security scan or HTML conformance validator.

Optional automated browser checks require Playwright for development only:

```powershell
python -m pip install playwright
python scripts/browser-test.py --chrome "C:\Program Files\Google\Chrome\Application\chrome.exe"
```

Keep the local server running for browser tests. On systems without Chrome, use `python -m playwright install chromium` and omit `--chrome`. See `TESTING.md` for measured coverage.

## Production SEO

Unique titles, descriptions, Open Graph/Twitter metadata, Person / SoftwareSourceCode JSON-LD, breadcrumbs and semantic landmarks are already present. The 404 page is noindex. No production URL has been assumed.

After the real public URL is confirmed, set `production_url` in `site-config.json` and run:

```powershell
python scripts/configure-seo.py
python scripts/validate-site.py
python scripts/prepare-deployment.py
```

The URL must be HTTPS and include any repository subpath, without query or fragment. The SEO script adds canonical/`og:url` metadata, generates 15 absolute sitemap entries (excluding 404) and adds the sitemap URL to `robots.txt`. It does not invent a domain. Run it again after regenerating content. Clearing `production_url` and rerunning removes generated canonical metadata and the sitemap.

## GitHub Pages deployment

No push, repository creation or live deployment has been performed. Publication requires the owner’s explicit authorization.

Once authorized:

1. Review `CONTENT-CHECKLIST.md`, configure the real URL, and validate the final content.
2. Run `python scripts/prepare-deployment.py`. Review `dist/`; it contains only the explicit public allowlist, never authoring JSON/scripts, templates, test outputs, reports or private source material.
3. Commit the source and generated pages to the intended repository and push only when authorized. Review staged files for personal information; `.gitignore` is not a substitute for review.
4. In repository **Settings → Pages**, choose **GitHub Actions** as the source.
5. Manually run **Deploy portfolio to GitHub Pages** in the Actions tab. The workflow validates and uploads only `dist/` and uses the protected `github-pages` environment. It does not run on push.

The workflow follows the [GitHub Pages custom workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages). Review dependency versions and repository environment protection settings before enabling deployment.

For another static host, publish only the contents of `dist/`. Every page uses relative references and works under a repository subpath. After the production URL is configured, the SEO utility adds a small inline script to the 404 page that resolves navigation/styles from unknown nested routes using the confirmed deployment path. Without a configured URL the direct `404.html` page works, but nested missing-route recovery is not configured. Other hosts should be checked for their 404 serving behavior. A custom 404 visual is tested as a page; actual hosting response behavior requires deployment.
