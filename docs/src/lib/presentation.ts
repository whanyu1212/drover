/** Section hashes from the retired single-page spec, mapped to the slide that now covers them. */
const legacySlides: ReadonlyMap<string, string> = new Map([
  ['overview', 'idea'],
  ['status', 'progress'],
  ['invariants', 'boundary'],
  ['topology', 'system'],
  ['tiers-contract', 'boundary'],
  ['scheduler', 'system'],
  ['cadence', 'day'],
  ['lifecycle', 'day'],
  ['cockpit', 'deploy'],
  ['problem', 'boundary'],
]);

/** Progressive slide navigation: a deck on desktop, a reading flow on phones. */
export function setupPresentation(): void {
  const shell = document.querySelector<HTMLElement>('.deck-shell');
  if (!shell) return;

  const slides = Array.from(shell.querySelectorAll<HTMLElement>('.deck-slide'));
  const links = Array.from(
    shell.querySelectorAll<HTMLAnchorElement>('[data-slide-link]'),
  );
  const previous = shell.querySelector<HTMLButtonElement>(
    '[data-direction="previous"]',
  );
  const next = shell.querySelector<HTMLButtonElement>(
    '[data-direction="next"]',
  );
  const counter = shell.querySelector<HTMLElement>('.deck-counter');
  const currentLabel = shell.querySelector<HTMLElement>('.deck-current');
  const theme = shell.querySelector<HTMLButtonElement>('.deck-theme');
  const desktop = matchMedia('(min-width: 761px)');
  let current = 0;

  function render(index: number): void {
    current = Math.max(0, Math.min(slides.length - 1, index));
    slides.forEach((slide, position) =>
      slide.classList.toggle('is-current', position === current),
    );
    links.forEach((link, position) => {
      if (position === current) link.setAttribute('aria-current', 'step');
      else link.removeAttribute('aria-current');
    });
    if (previous) previous.disabled = current === 0;
    if (next) next.disabled = current === slides.length - 1;
    if (counter)
      counter.textContent = `${String(current + 1).padStart(2, '0')} / ${String(slides.length).padStart(2, '0')}`;
    if (currentLabel)
      currentLabel.textContent = links[current]?.dataset.label ?? '';
  }

  function navigate(index: number): void {
    const slide = slides[index];
    if (!slide) return;
    history.pushState(null, '', `#${slide.id}`);
    render(index);
    slide.focus({ preventScroll: true });
    if (desktop.matches) window.scrollTo({ top: 0, behavior: 'instant' });
    else slide.scrollIntoView({ block: 'start' });
  }

  function restoreHash(): void {
    const legacy = legacySlides.get(location.hash.slice(1));
    if (legacy) history.replaceState(null, '', `#${legacy}`);
    const index = slides.findIndex((slide) => `#${slide.id}` === location.hash);
    render(index < 0 ? 0 : index);
  }

  function setEdition(edition: 'paper' | 'night'): void {
    document.documentElement.dataset.edition = edition;
    if (theme) {
      theme.textContent = edition === 'paper' ? 'Night' : 'Paper';
      theme.setAttribute(
        'aria-label',
        `Switch to ${edition === 'paper' ? 'night' : 'paper'} edition`,
      );
      theme.setAttribute('aria-pressed', String(edition === 'night'));
    }
    try {
      localStorage.setItem('drover-docs-edition', edition);
    } catch {
      // The active theme still works when browser storage is unavailable.
    }
  }

  links.forEach((link, index) =>
    link.addEventListener('click', (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
        return;
      event.preventDefault();
      navigate(index);
    }),
  );
  previous?.addEventListener('click', () => navigate(current - 1));
  next?.addEventListener('click', () => navigate(current + 1));
  theme?.addEventListener('click', () =>
    setEdition(
      document.documentElement.dataset.edition === 'night' ? 'paper' : 'night',
    ),
  );
  document.addEventListener('keydown', (event) => {
    if (!desktop.matches || event.altKey || event.ctrlKey || event.metaKey)
      return;
    if (
      event.target instanceof HTMLElement &&
      (event.target.isContentEditable ||
        event.target.closest('input, textarea, select'))
    )
      return;
    const offset =
      event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
    if (!offset) return;
    event.preventDefault();
    navigate(current + offset);
  });
  window.addEventListener('hashchange', restoreHash);
  desktop.addEventListener('change', () => render(current));
  const observer = new IntersectionObserver(
    (entries) => {
      if (desktop.matches) return;
      const visible = entries.find((entry) => entry.isIntersecting);
      if (visible)
        render(slides.findIndex((slide) => slide === visible.target));
    },
    { rootMargin: '-10% 0px -60% 0px', threshold: 0 },
  );
  slides.forEach((slide) => observer.observe(slide));

  setEdition(
    document.documentElement.dataset.edition === 'night' ? 'night' : 'paper',
  );
  restoreHash();
  shell.classList.add('deck-ready');
}
