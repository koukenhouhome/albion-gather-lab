// The live page (Issue #80). Its content is replaced every second, so what the user did to it (a
// state folded or unfolded, a region pointed at) is kept here and put back after every swap.
const live = document.getElementById('live');
const unfolded = new Map(); // state key -> whether the user wants it unfolded
let hot = []; // features pointed at
let fromBox = false; // on a region, which also lights the rows that read it
let pressed = false;
let focused = ''; // the id of the button with the keyboard focus when a swap began

// The obstacle map (Issue #178) is worked out only while this is ticked; the browser remembers it.
// Without storage (a private window) the box still works, it only forgets.
const terrain = document.getElementById('show-terrain');
try {
  terrain.checked = localStorage.getItem('live-terrain') === '1';
} catch {}
terrain.addEventListener('change', () => {
  try {
    localStorage.setItem('live-terrain', terrain.checked ? '1' : '0');
  } catch {}
});

function setFolded(body, folded) {
  body.classList.toggle('folded', folded);
}

function light() {
  for (const item of live.querySelectorAll('[data-features]')) {
    const features = item.dataset.features.split(' ');
    const lit = fromBox || item.matches('.region');
    item.classList.toggle('hot', lit && hot.some((name) => features.includes(name)));
  }
}

live.addEventListener('click', (event) => {
  const button = event.target.closest('.fold');
  if (button === null) {
    return;
  }
  const body = button.closest('tbody');
  const unfold = body.classList.contains('folded');
  unfolded.set(body.dataset.state, unfold);
  setFolded(body, !unfold);
  // The pressed button is hidden now; keep the keyboard where it was.
  document.getElementById(`${unfold ? 'close' : 'open'}-${body.dataset.state}`).focus();
});

// "Mark as misjudged" (Issue #79): the form that asks for the frame sits outside the polled area,
// where no swap can take it away while its request runs.
live.addEventListener('click', (event) => {
  const button = event.target.closest('.mark');
  if (button !== null) {
    const form = document.getElementById('flag-open');
    form.elements.frame.value = button.dataset.frame;
    form.requestSubmit();
  }
});

// The form opens above the live area; a mark from the timeline is pressed far below it.
document.getElementById('flag-panel').addEventListener('htmx:afterSwap', (event) => {
  const panel = event.currentTarget;
  panel.scrollIntoView({ block: 'nearest' });
  panel.querySelector('select')?.focus({ preventScroll: true });
});

live.addEventListener('mouseover', (event) => {
  const item = event.target.closest('[data-features]');
  hot = item === null || item.dataset.features === '' ? [] : item.dataset.features.split(' ');
  fromBox = item !== null && item.matches('.region');
  light();
});

live.addEventListener('mouseleave', () => {
  hot = [];
  light();
});

// A swap between press and release would take the button away and lose the click.
live.addEventListener('pointerdown', () => {
  pressed = true;
});
for (const name of ['pointerup', 'pointercancel', 'blur']) {
  window.addEventListener(name, () => {
    pressed = false;
  });
}
live.addEventListener('htmx:beforeSwap', (event) => {
  if (pressed && event.detail.target === live) {
    event.detail.shouldSwap = false;
  }
  focused = live.contains(document.activeElement) ? document.activeElement.id : '';
});

live.addEventListener('htmx:afterSwap', () => {
  for (const body of live.querySelectorAll('tbody[data-state]')) {
    const unfold = unfolded.get(body.dataset.state);
    if (unfold !== undefined) {
      setFolded(body, !unfold);
    }
  }
  if (focused !== '') {
    document.getElementById(focused)?.focus({ preventScroll: true });
  }
  light();
});
