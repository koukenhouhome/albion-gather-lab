// A stopped workbench must not look like a healthy one. Every polled area (class "poll": the
// safety strip on every page, the lamps on /, the state tree on /live) dims on its own when its
// request fails; the banner shows while any of them is stale (Issue #77). Any other request that
// fails (the stop button above all) shows the banner too, so a stop that did not get through never
// looks like one that did; the next successful poll hides it again.
const offline = document.getElementById('offline');
const stale = new Set();

document.body.addEventListener('htmx:afterRequest', (event) => {
  const failed = !event.detail.successful;
  const area = event.detail.elt.closest('.poll');
  if (area === null) {
    if (failed) {
      offline.hidden = false;
    }
    return;
  }
  area.classList.toggle('stale', failed);
  if (failed) {
    stale.add(area.id);
  } else {
    stale.delete(area.id);
  }
  offline.hidden = stale.size === 0;
});
