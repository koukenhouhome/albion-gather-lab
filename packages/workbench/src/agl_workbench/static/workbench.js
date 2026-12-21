// Show when the polled panel is stale: a stopped workbench must not look like a healthy one.
// Both pages poll into #status: the lamps on /, the state tree on /live (Issue #67).
const offline = document.getElementById('offline');
const lamps = document.getElementById('status');

document.body.addEventListener('htmx:afterRequest', (event) => {
  const failed = !event.detail.successful;
  offline.hidden = !failed;
  lamps.classList.toggle('stale', failed);
});
