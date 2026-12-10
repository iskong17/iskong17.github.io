/* APC (CVPR 2026 Findings): an adversarial attack shifts the points of a cloud (x -> x');
   APC predicts one counter-perturbation C per point and adds it, x~' = x' + C, pulling the cloud
   back toward the clean shape. Loop: clean -> attack -> APC (red C vectors) -> purified.
   Hover pauses the rotation; click draws a new attack. */
(function () {
  'use strict';
  PubAnim.register('apc', function (host, ctx) {
    var NS = 'http://www.w3.org/2000/svg', W = 230, H = 144, N = 260, LOOP = 7.2;

    function rng(seed) {
      return function () {
        seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
        var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }
    function el(tag, attrs, parent) {
      var e = document.createElementNS(NS, tag);
      for (var k in attrs) e.setAttribute(k, attrs[k]);
      if (parent) parent.appendChild(e);
      return e;
    }

    // Clean airplane: fuselage along x, swept wings in the x-z plane, tailplane and fin.
    var R = rng(17), clean = [];
    for (var i = 0; i < N; i++) {
      var u = R(), p;
      if (u < 0.4) {                       // fuselage
        var t = R() * 2 - 1, a = R() * 6.283, r = 0.13 * (1 - Math.pow(Math.abs(t), 6) * 0.8);
        p = [t * 1.0, Math.cos(a) * r, Math.sin(a) * r];
      } else if (u < 0.78) {                // main wings
        var s = R() * 2 - 1, c = R();
        p = [0.12 - Math.abs(s) * 0.42 - c * (0.38 - Math.abs(s) * 0.2), -0.02, s * 0.95];
      } else if (u < 0.92) {                // tailplane
        var s2 = R() * 2 - 1, c2 = R();
        p = [-0.72 - Math.abs(s2) * 0.14 - c2 * 0.16, 0.02, s2 * 0.34];
      } else {                              // fin
        var h = R(), c3 = R();
        p = [-0.7 - h * 0.18 - c3 * (0.22 - h * 0.1), 0.1 + h * 0.32, 0];
      }
      clean.push(p);
    }

    // Attack: each point is shifted (a KNN/shifting-style perturbation, exaggerated to be visible).
    var adv = [], hit = [];
    function newAttack(seed) {
      var Ra = rng(seed);
      adv = []; hit = [];
      for (var i = 0; i < N; i++) {
        var big = Ra() < 0.4, m = big ? 0.1 + Ra() * 0.14 : 0.025;
        var dx = Ra() * 2 - 1, dy = Ra() * 2 - 1, dz = Ra() * 2 - 1;
        var l = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
        adv.push([clean[i][0] + dx / l * m, clean[i][1] + dy / l * m, clean[i][2] + dz / l * m]);
        hit.push(big);
      }
    }
    newAttack(5);

    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, 'aria-hidden': 'true' }, host);
    var vecs = el('path', { 'stroke-width': 0.7, 'stroke-linecap': 'round', fill: 'none' }, svg);
    var dots = [];
    for (var j = 0; j < N; j++) dots.push(el('circle', { r: 1.25 }, svg));
    var stages = ['clean', 'attack', 'APC'], labels = [], arrows = [];
    var lx = 8;
    stages.forEach(function (s, k) {
      var tx = el('text', { x: lx, y: 14, 'font-size': 9.5 }, svg);
      tx.textContent = s; labels.push(tx);
      lx += s.length * 5.8 + 4;
      if (k < 2) { var ar = el('text', { x: lx, y: 14, 'font-size': 9.5 }, svg); ar.textContent = '\u2192'; arrows.push(ar); lx += 12; }
    });
    var eq = el('text', { x: 8, y: H - 6, 'font-size': 9.5 }, svg);
    var hint = document.createElement('span');
    hint.className = 'pub-anim-hint'; hint.textContent = 'click: new attack';
    host.appendChild(hint);

    var col = {};
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'red'].forEach(function (n) { col[n] = ctx.color(n); });
      svg.style.fontFamily = 'var(--font-mono)';
      vecs.setAttribute('stroke', col.red);
      arrows.forEach(function (a) { a.setAttribute('fill', col.muted); });
      eq.setAttribute('fill', col['text-2']);
      draw(lastT);
    }

    function ease(x) { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); }
    var yaw = 2.9, rot = 0, lastT = 0.3, seed = 5;

    function draw(t) {
      lastT = t;
      var ph = t % LOOP;
      // phases: 0-1.0 clean, 1.0-1.9 attack moves in, 1.9-2.7 hold x', 2.7-3.3 C appears,
      // 3.3-5.0 points follow C back, 5.0-7.2 purified hold.
      var kAtk = ease((ph - 1.0) / 0.9), kVec = ease((ph - 2.7) / 0.6), kFix = ease((ph - 3.3) / 1.7);
      var stage = ph < 1.0 ? 0 : ph < 2.7 ? 1 : 2;
      var vecAlpha = kVec * (1 - ease((ph - 4.6) / 0.4));
      var cy = Math.cos(yaw), sy = Math.sin(yaw), tilt = -0.55, ct = Math.cos(tilt), st = Math.sin(tilt);
      function proj(q) {
        var x = q[0] * cy - q[2] * sy, z = q[0] * sy + q[2] * cy, y = q[1];
        var y2 = y * ct - z * st, z2 = y * st + z * ct;
        var f = 3 / (3 + z2), s = 62 * f;
        return [W / 2 + x * s, H / 2 + 1 - y2 * s, z2];
      }
      var d = '';
      for (var i = 0; i < N; i++) {
        var c = clean[i], a = adv[i];
        // x' = x + attack; x~' = x' + C with C = (x - x') scaled by how far APC has been applied.
        var w = kAtk * (1 - kFix * 0.94);
        var q = [c[0] + (a[0] - c[0]) * w, c[1] + (a[1] - c[1]) * w, c[2] + (a[2] - c[2]) * w];
        var P = proj(q), dot = dots[i];
        dot.setAttribute('cx', P[0].toFixed(1));
        dot.setAttribute('cy', P[1].toFixed(1));
        var red = hit[i] && vecAlpha > 0.05;
        dot.setAttribute('fill', red ? col.red : (P[2] > 0 ? col.muted : col['text-2']));
        if (hit[i] && vecAlpha > 0.01) {
          var T = proj([c[0] + (a[0] - c[0]) * 0.06, c[1] + (a[1] - c[1]) * 0.06, c[2] + (a[2] - c[2]) * 0.06]);
          d += 'M' + P[0].toFixed(1) + ' ' + P[1].toFixed(1) + 'L' + T[0].toFixed(1) + ' ' + T[1].toFixed(1);
        }
      }
      vecs.setAttribute('d', d);
      vecs.setAttribute('opacity', (vecAlpha * 0.85).toFixed(2));
      labels.forEach(function (lb, k) {
        lb.setAttribute('fill', k === stage ? (k === 2 ? col.red : col.text) : col.muted);
        lb.setAttribute('font-weight', k === stage ? 600 : 400);
      });
      eq.textContent = stage === 0 ? 'x' : stage === 1 ? "x\u2032 = x + \u03b4" : "x\u0303\u2032 = x\u2032 + C";
    }

    var raf = 0, tAcc = 0.3, prev = 0, hover = false;
    function frame(now) {
      var dt = Math.min(0.05, (now - prev) / 1000); prev = now;
      tAcc += dt;
      if (!hover) { rot += dt * 0.7; yaw = 2.9 + 0.6 * Math.sin(rot); }
      draw(tAcc);
      raf = requestAnimationFrame(frame);
    }
    host.addEventListener('mouseenter', function () { hover = true; });
    host.addEventListener('mouseleave', function () { hover = false; });
    host.addEventListener('click', function () {
      seed = (seed * 7 + 13) % 997; newAttack(seed);
      tAcc = 1.1; draw(tAcc);
    });
    ctx.onTheme(theme);
    theme();
    // First still (reduced motion): the APC step, attacked cloud with red counter-perturbations.
    draw(3.5);

    return {
      start: function () {
        if (raf) return;
        prev = performance.now(); raf = requestAnimationFrame(frame);
      },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
