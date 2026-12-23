(() => {
  'use strict';
  const panel = document.querySelector('.filter-panel');
  const search = document.querySelector('#project-search');
  if (!panel || !search) return;
  panel.hidden = false;
  const cards = [...document.querySelectorAll('[data-project]')];
  const buttons = [...document.querySelectorAll('[data-filter]')];
  const status = document.querySelector('#results-status');
  const empty = document.querySelector('#empty-state');
  let category = 'All Projects';
  const update = () => {
    const query = search.value.toLocaleLowerCase().trim();
    let count = 0;
    cards.forEach(card => {
      const match = (category === 'All Projects' || JSON.parse(card.dataset.categories).includes(category)) && card.textContent.toLocaleLowerCase().includes(query);
      card.hidden = !match;
      if (match) count += 1;
    });
    status.textContent = `${count} ${count === 1 ? 'project' : 'projects'}${category !== 'All Projects' ? ` in ${category}` : ''}${query ? ` matching “${search.value.trim()}”` : ''}`;
    empty.hidden = count !== 0;
  };
  buttons.forEach(button => button.addEventListener('click', () => {
    category = button.dataset.filter;
    buttons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
    update();
  }));
  search.addEventListener('input', update);
  document.querySelector('#clear-filters')?.addEventListener('click', () => {
    category = 'All Projects'; search.value = '';
    buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.filter === category)));
    update(); search.focus();
  });
  update();
})();
