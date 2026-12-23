# Validation record — 22 December 2026

## Provisional academic certificate

The supplied provisional certificate is used only to corroborate public academic facts: degree, Autonomous institution status, university affiliation, April 2026 examination, First Class with Distinction, 8.38 CGPA and 80.83%. Its issue date is 23 July 2026; it states Regular study and English instruction. Study start/duration continues to come from the resume.

The original scan remains outside the website assets and deployment package. Its government, student, certificate and family identifiers are not copied into public content or authoring records. Academic facts are document-backed statements, not a claim of independent issuer authentication.

Static and staged-package validation passed for all 16 pages and 59 public files. Home and About were checked at 360, 390, 768, 1024, 1440 and 1920 px: all 12 page/viewport checks passed with the correct education facts, light default and no horizontal overflow. Four focused axe scans at 390 and 1440 px found zero automated violations. The private scan is absent from assets, the allowlist and `dist/`; public HTML contains none of its identifier/family fields. Evidence: `test-results/education-certificate-report.json` and `education-certificate-facts.png`.

## Certificate integration

The supplied certificate images are now represented by eight learning records and four internship-support records. Eleven public JPEGs were imported without recompression; decoded pixels and dimensions match the originals and personal metadata is removed. The unredacted IIDT image is excluded because it contains a student registration number. Its non-sensitive completion details are displayed without reproducing the document.

Static and staged-package validation pass for **16 pages and 59 public files**. All eleven certificate images load. Six Gold records are distinct; Java Full Stack has no Gold claim. The three Embrizon documents support one internship, and the three Machine Learning courses remain within one specialization. Source documents without dates have no inferred year or score.

Chrome checked Home, Certifications and Experience at all six requested widths: **18 page/viewport checks** passed with no horizontal overflow or page errors. Tests covered section jump links, full-size certificate opening in a new tab, certificate counts, image decoding, the native internship disclosure using Enter/Space and certificate content with JavaScript disabled. Four focused axe scans of Certifications and Experience at 390 and 1440 px found zero automated violations. Scrolling and screenshot review confirmed real certificate rendering beyond the first viewport.

The Machine Learning credential URL was read from the certificate. An unauthenticated request returned HTTP 200 and redirected to its Coursera accomplishment URL. This confirms link availability, not award authenticity; independent issuer verification was not performed.

Evidence: `test-results/certificate-integration-report.json`, `certifications-390.png`, `certifications-1440.png`, `certificate-card-visible.png` and `internship-documents-390.png` / `-1440.png`. The checks below document earlier revisions unless explicitly updated.

## Resume and portrait integration

The supplied resume and genuine portrait are now included. The PDF matches the original byte for byte. The public JPEG has EXIF/XMP, IPTC and comment metadata removed, including embedded location metadata; decoded pixels match the original exactly and its orientation is unchanged. The source files were not modified.

Static and package validation passed for 16 pages and 47 public files. The full 141-check Chrome regression suite passed again at all six widths after the integration. An actual browser download produced the correct PDF. All three internship titles and nine responsibilities, the resume-backed email/telephone links, and portrait loading were checked.

Twelve focused axe scans covered Home, About, Experience, Certifications, Contact and the updated GENIUS case study at 390 and 1440 px, with zero automated violations. All pages retained the light default. Evidence is in `test-results/resume-integration-report.json`, `profile-resume-390.png`, `profile-resume-1440.png` and the refreshed `browser-report.json`.

This record describes the resume/portrait revision. Certificate documents were subsequently supplied and checked as described above; project screenshots remain unavailable. Academic results and internship responsibilities are sourced from the resume. Lighthouse was not rerun after the palette and asset revisions; its historical scores below should not be treated as measurements of the updated pages.

## Light palette revision

The latest design uses white, pale mint, powder blue and pastel surfaces. The hero diagram and leading skill card now have light backgrounds. Light mode is the default even when the OS prefers dark or the previous design saved a dark preference; explicit selections made with the current theme toggle still persist.

After the palette change, static validation, JavaScript syntax checking and public-package validation passed. Chrome checked all 16 pages at 390 and 1440 px with no page-level horizontal overflow. Computed colours confirmed the light page, hero, nodes and skill panel. Four focused axe scans covered the homepage and Vision Transformer case study at both widths, with zero automated violations. Default-light behavior, old preference migration and explicit theme persistence also passed.

Evidence: `test-results/light-palette-report.json`, `light-palette-390.png` and `light-palette-1440.png`. The full browser suite was subsequently rerun for the resume integration; the Lighthouse scores below document the original build.

## Static and package validation

`python scripts/validate-site.py` passes for all **16 public HTML pages** and **59 allowlisted public files**. Checked:

- Internal hyperlinks, fragment targets, stylesheet/script/image references and SVG XML.
- Exactly one h1 per page, unique titles/descriptions, social metadata, JSON-LD and main navigation.
- Duplicate IDs, missing assets, invalid/root-relative paths and references escaping the public root.
- Image alt attributes and intrinsic dimensions.
- Public allowlist boundaries and common secret patterns in HTML.

`node --check` passes for `theme.js`, `main.js` and `project-filter.js`.

`python scripts/prepare-deployment.py` validates the source, copies only the explicit public allowlist, then validates the fresh package with `--staged`. The package includes the supplied public resume, metadata-cleaned portrait and eleven public certificate copies. It excludes the unredacted IIDT image, scripts, authoring JSON, templates, configuration, documentation, private source material and test outputs. The production URL is the only remaining optional-configuration notice.

Isolated temporary-fixture tests confirmed rejection of duplicate IDs, missing titles, broken links, escaping paths, missing anchors, references to unapproved assets and extra files in a deployment package. SEO tests confirmed 15 sitemap entries, correct repository-subpath canonicals, invalid-URL rejection and removal of generated metadata when the configured URL is cleared. Test URLs and fixtures were never written into the website.

This validator is not a full HTML conformance or comprehensive security scanner.

## Chrome browser regression checks

**141 automated checks passed**, with no captured page errors or failed local HTTP resources. Local Chrome / Chromium **159** was driven through Playwright.

All 16 pages were loaded at each requested width: **360, 390, 768, 1024, 1440 and 1920 px**. Every page had a main heading and no page-level horizontal overflow. Scrollable comparison-table and case-study navigation regions remain deliberately scrollable.

Interaction checks covered:

- Skip-link keyboard activation and focus transfer to main content.
- Desktop page availability, navigation targets and all nine case-study links.
- Mobile menu opening/closing, `aria-expanded`, Escape focus restoration and navigation.
- Light/dark switching, persisted preference after reload and between pages.
- Light-mode default under dark OS settings. The palette revision deliberately replaces automatic OS theme selection with a light default.
- Every category filter, search across title/description/full technology stack, mixed-case search and combined category/query filtering.
- Empty-search state, safe text display for HTML-like queries, reset behavior and input focus.
- Resume availability handling and actual PDF download with content verification.
- All projects and usable mobile navigation with JavaScript disabled.
- Direct `file:` page viewing and local-file project filtering.

A separate isolated local server verified case studies under a repository subpath and an actual HTTP 404 fallback at an unknown nested route. With a configured production path, the 404 page loaded its styles and navigated correctly back to the subpath homepage. This simulation verifies routing assumptions; the real host still requires post-publication checking.

Screenshot capture makes lazy images eager before taking a full-page image, preventing screenshot-only blank previews below the viewport.

## Accessibility

For the original build, **64 axe-core 4.14.1 scans passed with zero automated violations**: all 16 pages in both light and dark themes at 390 and 1440 px. The audit included WCAG 2 A/AA, WCAG 2.1 A/AA, WCAG 2.2 AA tags and best-practice rules. The revised palette and asset integration have their focused checks recorded above.

Audit findings were fixed before the final scan: accessible names no longer override visible project-visual labels, the brand uses its native link text, and the projects/experience pages have complete heading hierarchy. Final mobile/desktop light/dark screenshots were captured and representative homepage/project-result layouts visually reviewed.

Automated scans do not establish WCAG conformance. Screen-reader testing, actual-device testing and manual review of all relevant criteria are still needed.

## Lighthouse

Measured with **Lighthouse 13.9.1**, local Chrome 159, default simulated mobile configuration, against `http://127.0.0.1:8000/index.html`:

| Category | Score |
| --- | ---: |
| Performance | 95 |
| Accessibility | 100 |
| Best Practices | 100 |
| SEO | 100 |

These are observed results from a local homepage run, not all-page scores or production guarantees. Cache/compression behavior depends on hosting. Scores can vary with environment and CPU activity. The follow-up run was performed after correcting the accessible-name findings from the first audit.

## External repository availability

All nine supplied GitHub repository links returned **HTTP 200** during unauthenticated requests. This verifies link availability at the time of testing; it does not independently verify repository content, project tests, live deployments, academic measurements or README benchmarks.

## Reports and reproduction

Local evidence is excluded from deployment and Git by `test-results/`:

- `browser-report.json` — regression counts and viewport coverage.
- `accessibility-report.json` — all final axe scan outcomes and manual-review items.
- `repository-links.json` — repository HTTP results.
- `lighthouse-home-final.report.html` / `.json` — measured homepage audit.
- `home-light-390-final.png`, `home-light-1440-final.png`, corresponding dark screenshots, and `vision-results.png`.

Run the static/package commands and optional browser commands documented in `README.md`. For the optional accessibility sweep, obtain a local `axe.min.js` from the established axe-core package, then run:

```powershell
python scripts/accessibility-test.py --axe "PATH-TO-axe.min.js" --chrome "C:\Program Files\Google\Chrome\Application\chrome.exe"
```

Lighthouse is also an optional development tool, not a website dependency:

```powershell
npx.cmd --yes lighthouse http://127.0.0.1:8000/index.html --chrome-path="C:\Program Files\Google\Chrome\Application\chrome.exe" --chrome-flags="--headless=new" --output=json --output=html --output-path=./test-results/lighthouse-home --quiet
```

## Not executed or not established

- Firefox, Safari, iOS/Android physical-device tests and screen-reader review.
- Actual GitHub Actions execution, push or live deployment; publication is not authorized.
- Production-domain canonical/sitemap validation against a real public URL, which is pending.
- Documents for the six additional learning records, a Prowork certificate and genuine project screenshots remain unavailable. The provisional academic certificate, supplied learning/internship documents, resume and portrait were checked as described above.
- Independent execution of the nine project repositories or reproduction of their reported metrics.

Missing factual records and publication requirements remain in `CONTENT-CHECKLIST.md`.
