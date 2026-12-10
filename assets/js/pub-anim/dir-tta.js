/* Research direction 02, test-time adaptation under distribution shift (concept figure).
   Unlabeled test samples stream in with growing corruption. A frozen source model's accuracy falls;
   a model that updates on the stream (pulse per sample) recovers. Click switches the corruption. */
(function () {
  'use strict';
  PubAnim.register('dir-tta', function (host, ctx) {
    var W = 230, H = 144, NS = 7, ND = 18, PERIOD = 7;
    var KINDS = ['noise', 'dropout', 'occlusion'];
    function rng(seed) {
      return function () {
        seed |= 0; seed = seed + 0x6D2B79F5 | 0;
        var t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
      };
    }
    // Each sample: a small ring-shaped 2D point set, with its own jitter and drop order.
    var samples = [];
    for (var s = 0; s < NS; s++) {
      var r = rng(41 + s * 131), d = [];
      for (var i = 0; i < ND; i++) {
        var a = i / ND * 6.283 + r() * 0.2, rad = 5.5 + (i % 3 === 0 ? -2.5 : 0);
        d.push({ x: Math.cos(a) * rad, y: Math.sin(a) * rad * 0.8, nx: r() * 2 - 1, ny: r() * 2 - 1, keep: r() });
      }
      samples.push(d);
    }

    var cv = document.createElement('canvas'), g = cv.getContext('2d');
    var hint = document.createElement('span'); hint.className = 'pub-anim-hint';
    host.appendChild(cv); host.appendChild(hint);
    var col = {}, font = 'monospace';
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'bg-2'].forEach(function (k) { col[k] = ctx.color(k) || '#888'; });
      col.acc = ctx.color('st-tta') || ctx.color('red') || '#e3173e';
      font = ctx.color('font-mono') || 'monospace';
    }
    function size() {
      var w = host.clientWidth || W, dpr = window.devicePixelRatio || 1;
      cv.width = Math.round(w * dpr); cv.height = Math.round(w * H / W * dpr);
      g.setTransform(cv.width / W, 0, 0, cv.width / W, 0, 0);
    }
    theme(); size();
    ctx.onTheme(function () { theme(); draw(); });
    if (window.ResizeObserver) new ResizeObserver(function () { size(); draw(); }).observe(host);

    function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
    function ramp(t, a, b) { var x = clamp((t - a) / (b - a)); return x * x * (3 - 2 * x); }
    function label(txt, x, y, color, align, weight) {
      g.font = (weight || '500') + ' 9px ' + font; g.fillStyle = color; g.textAlign = align || 'left'; g.textBaseline = 'alphabetic';
      g.fillText(txt, x, y);
    }

    var kind = 0;
    // Accuracy along the stream (x in 0..1): source falls with severity; adapted dips, then recovers.
    var DROP = [0.55, 0.5, 0.45];
    function accSrc(x) { return 0.9 - DROP[kind] * Math.pow(x, 1.3); }
    function accAda(x) { return 0.9 - DROP[kind] * Math.pow(x, 1.3) * (1 - 0.85 * ramp(x, 0.2, 0.85)); }

    var PX = 10, PW = 122, PT = 50, PB = 118;
    function py(a) { return PB - (a - 0.2) / 0.8 * (PB - PT); }
    function sampleGlyph(d, x0, y0, sev, alpha) {
      g.globalAlpha = alpha; g.fillStyle = col.text;
      for (var i = 0; i < d.length; i++) {
        var p = d[i], x = p.x, y = p.y;
        if (kind === 0) { x += p.nx * sev * 4; y += p.ny * sev * 4; }
        else if (kind === 1 && p.keep < sev * 0.75) continue;
        else if (kind === 2 && p.x > 6 - sev * 11) continue;
        g.beginPath(); g.arc(x0 + x, y0 + y, 0.95, 0, 6.283); g.fill();
      }
      if (kind === 2 && sev > 0.05) {   // occluder edge
        g.globalAlpha = alpha * 0.6; g.fillStyle = col.muted; g.fillRect(x0 + 6.5 - sev * 11, y0 - 7, 1, 14);
      }
      g.globalAlpha = 1;
    }
    function curve(f, upto, color, w, dash) {
      g.strokeStyle = color; g.lineWidth = w; g.setLineDash(dash || []); g.beginPath();
      for (var k = 0; k <= 60; k++) {
        var x = k / 60 * upto; if (k === 0) g.moveTo(PX, py(f(0))); else g.lineTo(PX + x * PW, py(f(x)));
      }
      g.stroke(); g.setLineDash([]);
    }

    var t = 0, last = 0, raf = 0;
    function draw() {
      g.clearRect(0, 0, W, H);
      var prog = 0.08 + 0.92 * ramp(t, 0, 5.4), cur = PX + prog * PW;
      // Stream: samples appear at the cursor, each more corrupted than the last.
      var pulse = 0;
      for (var s = 0; s < NS; s++) {
        var at = (s + 0.5) / NS, sev = s / (NS - 1);
        var arrive = clamp((prog - at + 0.06) / 0.06);
        if (arrive <= 0) continue;
        sampleGlyph(samples[s], PX + at * PW, 32 - (1 - arrive) * 6, sev, arrive);
        pulse = Math.max(pulse, clamp(1 - (prog - at) / 0.07) * (prog >= at ? 1 : 0));
      }
      // Axes.
      g.fillStyle = col.line; g.fillRect(PX, PB, PW, 0.8); g.fillRect(PX, PT - 4, 0.8, PB - PT + 4);
      label('acc', PX + 3, PT - 2, col.muted);
      // Curves up to the cursor.
      curve(accSrc, prog, col.muted, 1.2, [3, 2]);
      curve(accAda, prog, col.acc, 1.5);
      // Cursor.
      g.globalAlpha = 0.5; g.fillStyle = col.line; g.fillRect(cur, 22, 0.8, PB - 22); g.globalAlpha = 1;
      // Model chips + labels at the curve tips.
      var ys = py(accSrc(prog)), ya = py(accAda(prog)), CX = cur + 7;
      if (Math.abs(ys - ya) < 11) { var mid = (ys + ya) / 2, up = ya <= ys; ya = mid + (up ? -5.5 : 5.5); ys = mid + (up ? 5.5 : -5.5); }
      g.fillStyle = col.muted; g.fillRect(CX, ys - 3.5, 7, 7);
      label('source', CX + 13, ys + 3, col['text-2']);
      g.fillStyle = col.acc; g.fillRect(CX, ya - 3.5, 7, 7);
      if (pulse > 0) {   // update pulse on the adapting model
        g.globalAlpha = pulse; g.strokeStyle = col.acc; g.lineWidth = 1;
        var R = 4.5 + (1 - pulse) * 2.5; g.strokeRect(CX + 3.5 - R, ya - R, R * 2, R * 2); g.globalAlpha = 1;
      }
      label('adapted', CX + 13, ya + 3, col.acc, 'left', '600');
      // Corruption + severity.
      var sevNow = Math.min(NS - 1, Math.floor(prog * NS));
      label(KINDS[kind], 6, 12, col['text-2']);
      label('sev ' + (sevNow + 1), 6 + KINDS[kind].length * 5.6 + 6, 12, col.muted);
    }
    function frame(now) {
      var dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      t += dt;
      if (t >= PERIOD) t = 0;
      draw();
      raf = requestAnimationFrame(frame);
    }
    function setHint() { hint.textContent = 'click: ' + KINDS[(kind + 1) % 3]; }
    host.style.cursor = 'pointer';
    host.addEventListener('click', function () { kind = (kind + 1) % 3; t = 0; setHint(); draw(); });
    setHint();
    if (ctx.reduced) t = 6;
    draw();
    return {
      start: function () { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
