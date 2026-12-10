/* Publication thumbnails that move.
   Each paper registers a function in assets/js/pub-anim/<id>.js:
     PubAnim.register('<id>', function (host, ctx) { ... return { start, stop } });
   `host` is an empty element sized by CSS (16:10). `ctx.color(name)` reads a theme colour
   (text, text-2, muted, line, bg, bg-2, surface-2, red) and `ctx.onTheme(fn)` runs fn when the theme changes.
   An animation only runs while it is on screen, and shows a still frame when the reader prefers reduced motion. */
(function () {
  'use strict';
  var fns = {};
  window.PubAnim = { register: function (id, fn) { fns[id] = fn; } };

  var root = document.documentElement;
  var themeFns = [];
  new MutationObserver(function () { themeFns.forEach(function (f) { f(); }); })
    .observe(root, { attributes: true, attributeFilter: ['data-theme'] });
  var ctx = {
    color: function (name) { return getComputedStyle(root).getPropertyValue('--' + name).trim(); },
    onTheme: function (fn) { themeFns.push(fn); },
    reduced: window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches
  };

  function mount() {
    document.querySelectorAll('.pub-anim[data-anim]').forEach(function (host) {
      var fn = fns[host.getAttribute('data-anim')];
      if (!fn || host.dataset.mounted) return;
      var still = host.innerHTML;
      host.innerHTML = '';
      var anim;
      try { anim = fn(host, ctx) || {}; } catch (e) { host.innerHTML = still; return; }
      host.dataset.mounted = '1';
      if (!anim.start) return;
      if (ctx.reduced) { anim.start(); if (anim.stop) anim.stop(); return; }
      new IntersectionObserver(function (es) {
        es.forEach(function (e) { e.isIntersecting ? anim.start() : anim.stop && anim.stop(); });
      }).observe(host);
    });
  }
  if (document.readyState === 'complete') mount();
  else window.addEventListener('load', mount);
})();
