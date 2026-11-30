const cutoff = document.querySelector('#cutoff');
const value = document.querySelector('#cutoff-value');
const summary = document.querySelector('#cutoff-summary');
const scores = document.querySelectorAll('[data-score]');

function update() {
  const threshold = Number(cutoff.value);
  const counts = { joke: 0, ordinary: 0 };
  for (const cell of scores) {
    const above = Number(cell.dataset.score) > threshold;
    cell.classList.toggle('above', above);
    if (above) counts[cell.dataset.label] += 1;
  }
  value.textContent = threshold.toFixed(2);
  summary.textContent = `${counts.joke} of 5 jokes and ${counts.ordinary} of 5 ordinary lines cross the cutoff.`;
}

cutoff.addEventListener('input', update);
document.querySelector('#reset').addEventListener('click', () => {
  cutoff.value = cutoff.defaultValue;
  update();
});
update();

const tabList = document.querySelector('#tabs');
const tabs = [...tabList.querySelectorAll('a')];
const panels = tabs.map(tab => document.querySelector(tab.hash));
tabList.setAttribute('role', 'tablist');

function selectTab() {
  const current = tabs.findIndex(tab => tab.hash === location.hash);
  const selected = Math.max(0, current);
  tabs.forEach((tab, index) => {
    const active = index === selected;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    panels[index].hidden = !active;
  });
}

tabs.forEach((tab, index) => {
  tab.id = 'tab-' + panels[index].id;
  tab.setAttribute('role', 'tab');
  tab.setAttribute('aria-controls', panels[index].id);
  panels[index].setAttribute('role', 'tabpanel');
  panels[index].setAttribute('aria-labelledby', tab.id);
  panels[index].tabIndex = 0;
});
tabList.addEventListener('keydown', event => {
  const index = tabs.indexOf(event.target);
  if (index < 0) return;
  const neighbors = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 };
  if (!Object.hasOwn(neighbors, event.key)) return;
  event.preventDefault();
  const next = tabs[(neighbors[event.key] + tabs.length) % tabs.length];
  next.click();
  next.focus();
});
document.addEventListener('click', event => {
  const link = event.target.closest('a[href^="#"]');
  if (!link || !tabs.some(tab => tab.hash === link.hash) || event.defaultPrevented ||
      event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  if (location.hash !== link.hash) history.pushState(null, '', link.hash);
  selectTab();
  if (!tabs.includes(link)) {
    window.scrollTo(0, 0);
    panels.find(panel => '#' + panel.id === link.hash).focus({ preventScroll: true });
  }
});
window.addEventListener('popstate', selectTab);
window.addEventListener('hashchange', selectTab);
selectTab();
