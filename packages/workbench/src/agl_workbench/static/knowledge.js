// The knowledge base (Issue #155): a <details data-remember="..."> stays as the user left it, also
// after the page is loaded again. The browser keeps it; without storage it simply starts folded.
for (const box of document.querySelectorAll('details[data-remember]')) {
  const key = `agl.open.${box.dataset.remember}`;
  try {
    box.open = localStorage.getItem(key) === '1';
  } catch {
    continue;
  }
  box.addEventListener('toggle', () => {
    try {
      localStorage.setItem(key, box.open ? '1' : '0');
    } catch {
      // The storage is full or closed to us: the box still opens and closes.
    }
  });
}
