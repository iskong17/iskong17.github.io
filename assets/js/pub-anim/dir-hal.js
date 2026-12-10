/* Research direction 03, hallucination in audio-visual LLMs (concept figure).
   A scene (dog + car) and an audio clip (barking). The model answers word by word; one word is in neither
   the scene nor the audio and is struck out. Attention is then re-weighted from the text prior toward the
   visual/audio evidence and the answer is regenerated without it. Click asks a new question. */
(function () {
  'use strict';
  PubAnim.register('dir-hal', function (host, ctx) {
    var W = 230, H = 144, PERIOD = 8.5, STEP = 0.2;
    var QS = [
      { q: 'Q: what is here?', a0: 'a dog, a cat and a car', bad: 'cat', a1: 'a dog and a car' },
      { q: 'Q: what do you hear?', a0: 'a horn and a dog barking', bad: 'horn', a1: 'a dog barking' },
      { q: 'Q: who is by the car?', a0: 'a man with his dog', bad: 'man', a1: 'only a dog' }
    ];

    var cv = document.createElement('canvas'), g = cv.getContext('2d');
    var hint = document.createElement('span'); hint.className = 'pub-anim-hint';
    host.appendChild(cv); host.appendChild(hint);
    var col = {}, font = 'monospace';
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'bg-2'].forEach(function (k) { col[k] = ctx.color(k) || '#888'; });
      col.acc = ctx.color('st-hal') || ctx.color('red') || '#e3173e';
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
    function setFont(weight) { g.font = (weight || '500') + ' 9px ' + font; g.textBaseline = 'alphabetic'; g.textAlign = 'left'; }
    function label(txt, x, y, color, align, weight) {
      setFont(weight); g.fillStyle = color; g.textAlign = align || 'left'; g.fillText(txt, x, y);
    }

    // Left: the scene (dog + car on the ground) and the audio clip (three barks).
    function scene(hl) {
      g.lineWidth = 1; g.strokeStyle = col.line; g.strokeRect(6.5, 18.5, 92, 58);
      if (hl > 0) { g.globalAlpha = hl; g.strokeStyle = col.acc; g.strokeRect(6.5, 18.5, 92, 58); g.globalAlpha = 1; }
      g.fillStyle = col.line; g.fillRect(10, 67, 85, 0.8);
      g.fillStyle = col['text-2']; g.strokeStyle = col['text-2']; g.lineWidth = 1.6;
      g.beginPath(); g.ellipse(27, 57, 9, 4.2, 0, 0, 6.283); g.fill();                 // dog body
      g.beginPath(); g.arc(37.5, 51, 3.8, 0, 6.283); g.fill();                           // head
      g.beginPath(); g.moveTo(40, 51); g.lineTo(44.5, 52.5); g.lineTo(40.5, 53.5); g.fill(); // snout
      g.beginPath(); g.moveTo(35, 48.5); g.lineTo(34, 53.5); g.lineTo(36.6, 50); g.fill();   // ear
      g.beginPath();
      [20, 24, 30, 34].forEach(function (x) { g.moveTo(x, 59); g.lineTo(x, 67); });       // legs
      g.moveTo(18.5, 56); g.quadraticCurveTo(14, 53, 14.5, 49);                         // tail
      g.stroke();
      g.fillStyle = col.text;
      g.beginPath(); g.moveTo(54, 63); g.lineTo(54, 55); g.lineTo(62, 54); g.lineTo(67, 46.5); g.lineTo(82, 46.5);
      g.lineTo(87, 54); g.lineTo(93, 55.5); g.lineTo(93, 63); g.closePath(); g.fill();     // car
      g.fillStyle = col['bg-2'];
      g.fillRect(68, 48.5, 6, 5); g.fillRect(76, 48.5, 6, 5);                            // windows
      [61, 85].forEach(function (x) {
        g.fillStyle = col.text; g.beginPath(); g.arc(x, 63.5, 3.6, 0, 6.283); g.fill();
        g.fillStyle = col['bg-2']; g.beginPath(); g.arc(x, 63.5, 1.3, 0, 6.283); g.fill();
      });
    }
    function audio(hl) {
      var cy = 95;
      for (var x = 8; x <= 96; x += 2) {
        var u = (x - 8) / 88, env = 0;
        [0.15, 0.48, 0.8].forEach(function (c) { env += Math.exp(-Math.pow((u - c) / 0.06, 2)); });
        var a = 1 + env * 9 * (0.6 + 0.4 * Math.abs(Math.sin(x * 1.7)));
        g.fillStyle = col['text-2']; g.fillRect(x, cy - a, 1.2, a * 2);
        if (hl > 0) { g.globalAlpha = hl; g.fillStyle = col.acc; g.fillRect(x, cy - a, 1.2, a * 2); g.globalAlpha = 1; }
      }
    }
    // Word-wrapped answer; returns the y after the last line.
    function answer(words, shown, x0, y0, alpha, bad, badA) {
      setFont(); var x = x0, y = y0, sp = g.measureText(' ').width;
      for (var i = 0; i < words.length && i < shown; i++) {
        var w = words[i], ww = g.measureText(w).width, isBad = w.replace(/[^a-z]/g, '') === bad;
        if (x + ww > 224) { x = x0; y += 11; }
        g.globalAlpha = alpha;
        if (isBad && badA > 0) {
          g.globalAlpha = 1; g.fillStyle = col.acc; g.fillText(w, x, y);
          g.fillRect(x - 1, y - 3.4, (ww + 2) * badA, 1.1);
        } else { g.fillStyle = col.text; g.fillText(w, x, y); }
        x += ww + sp;
      }
      g.globalAlpha = 1;
      return y;
    }

    var qi = 0, t = 0, last = 0, raf = 0;
    function draw() {
      g.clearRect(0, 0, W, H);
      var Q = QS[qi], w0 = Q.a0.split(' '), w1 = Q.a1.split(' ');
      var t0 = 0.3, fl = t0 + w0.length * STEP + 0.3, rw0 = fl + 0.7, t1 = rw0 + 1.1;
      var shown0 = Math.floor((t - t0) / STEP) + 1, flag = ramp(t, fl, fl + 0.35);
      var rw = ramp(t, rw0, rw0 + 0.8), hl = rw * (1 - ramp(t, t1 + 1.2, t1 + 2));
      var shown1 = t < t1 ? 0 : Math.floor((t - t1) / STEP) + 1;
      scene(hl); audio(hl);
      label(Q.q, 6, 12, col['text-2']);
      // Answer, then the flagged word, then the regenerated answer below.
      var yEnd = answer(w0, shown0, 108, 30, shown1 > 0 ? 0.45 : 1, Q.bad, flag);
      if (flag > 0.5) label('\u2717 not seen or heard', 108, yEnd + 11, col.acc);
      if (shown1 > 0) {
        label('\u21bb', 108, yEnd + 26, col.acc, 'left', '600');
        answer(w1, shown1, 118, yEnd + 26, 1, '', 0);
      }
      // Attention: text prior -> visual + audio evidence.
      var before = [0.3, 0.15, 0.55], after = [0.5, 0.38, 0.12], names = ['vis', 'aud', 'txt'];
      label('attn', 108, 89, col.muted);
      for (var i = 0; i < 3; i++) {
        var y = 98 + i * 9.5, v = before[i] + (after[i] - before[i]) * rw, ev = i < 2;
        label(names[i], 108, y, col['text-2']);
        g.fillStyle = col.line; g.fillRect(132, y - 5.5, 60, 5);
        g.fillStyle = ev ? col.text : col.muted; g.fillRect(132, y - 5.5, 60 * v, 5);
        if (ev && rw > 0) { g.globalAlpha = rw; g.fillStyle = col.acc; g.fillRect(132, y - 5.5, 60 * v, 5); g.globalAlpha = 1; }
      }
    }
    function frame(now) {
      var dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      t += dt;
      if (t >= PERIOD) t = 0;
      draw();
      raf = requestAnimationFrame(frame);
    }
    hint.textContent = 'click: new question';
    host.style.cursor = 'pointer';
    host.addEventListener('click', function () { qi = (qi + 1) % QS.length; t = 0; draw(); });
    if (ctx.reduced) t = 7.5;
    draw();
    return {
      start: function () { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
