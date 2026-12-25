// The page of detections and rules (Issue #153). Its content is replaced every second, so which
// parts are open and where the keyboard focus was is kept here and put back after every swap.
const systems = document.getElementById('systems');
const open = new Set(); // data-key of the open parts
let pressed = false;
let focused = '';

// `toggle` does not bubble, so it is caught on the way down.
systems.addEventListener(
  'toggle',
  (event) => {
    const { key } = event.target.dataset;
    if (event.target.open) {
      open.add(key);
    } else {
      open.delete(key);
    }
  },
  true,
);

// A swap between press and release would take the summary away and lose the click.
systems.addEventListener('pointerdown', () => {
  pressed = true;
});
for (const name of ['pointerup', 'pointercancel', 'blur']) {
  window.addEventListener(name, () => {
    pressed = false;
  });
}

systems.addEventListener('htmx:beforeSwap', (event) => {
  if (pressed && event.detail.target === systems) {
    event.detail.shouldSwap = false;
  }
  focused = systems.contains(document.activeElement) ? document.activeElement.id : '';
});

systems.addEventListener('htmx:afterSwap', () => {
  for (const part of systems.querySelectorAll('details[data-key]')) {
    part.open = open.has(part.dataset.key);
  }
  if (focused !== '') {
    document.getElementById(focused)?.focus({ preventScroll: true });
  }
});
