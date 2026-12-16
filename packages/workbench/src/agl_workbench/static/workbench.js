// Show when the lamps are stale: a stopped workbench must not look like a healthy one.
const offline = document.getElementById('offline');
const lamps = document.getElementById('status');

document.body.addEventListener('htmx:afterRequest', (event) => {
  const failed = !event.detail.successful;
  offline.hidden = !failed;
  lamps.classList.toggle('stale', failed);
});
