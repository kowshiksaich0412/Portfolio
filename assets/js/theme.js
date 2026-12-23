(() => {
  'use strict';
  document.documentElement.classList.add('js');
  // The refreshed palette opens light, including for visitors with an older dark preference.
  const preferenceKey = 'portfolio-theme-v2';
  let preference = null;
  try { preference = localStorage.getItem(preferenceKey); } catch { /* Private browsing can restrict storage. */ }
  if (!['light', 'dark'].includes(preference)) preference = null;
  const apply = theme => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#141c18' : '#f8fafb');
    const button = document.querySelector('.theme-toggle');
    if (button) {
      button.setAttribute('aria-pressed', String(theme === 'dark'));
      button.setAttribute('aria-label', theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
      button.title = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
    }
  };
  apply(preference || 'light');
  document.addEventListener('DOMContentLoaded', () => {
    apply(document.documentElement.dataset.theme);
    document.querySelector('.theme-toggle')?.addEventListener('click', () => {
      preference = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem(preferenceKey, preference); } catch { /* The current theme still works. */ }
      apply(preference);
    });
  });
})();
