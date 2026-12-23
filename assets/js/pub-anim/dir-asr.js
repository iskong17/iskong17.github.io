/* Research direction 04, test-time adaptation for automatic speech recognition (concept figure).
   An utterance streams in under an acoustic shift. A frozen source recognizer keeps mishearing words;
   a recognizer that adapts on the unlabeled stream (pulse per word) gets the rest right.
   Click switches the shift. */
(function () {
  'use strict';
  PubAnim.register('dir-asr', function (host, ctx) {
    var W = 230, H = 144, PERIOD = 8.5;
    var REF = ['turn', 'left', 'at', 'the', 'next', 'light'];
    var KINDS = [
      { name: 'street noise', src: ['turn', 'lift', 'at', 'a', 'next', 'night'], ada: ['turn', 'lift', 'at', 'the', 'next', 'light'] },
      { name: 'accent', src: ['term', 'left', 'add', 'the', 'neck', 'light'], ada: ['term', 'left', 'at', 'the', 'next', 'light'] },
      { name: 'reverb', src: ['turn', 'left', 'at', 'then', 'ex', 'light'], ada: ['turn', 'left', 'at', 'then', 'next', 'light'] }
    ];
    function rng(seed) {
      return function () {
        seed |= 0; seed = seed + 0x6D2B79F5 | 0;
        var t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
      };
    }

    // Waveform: NB bars; each word is a segment with a smooth envelope, short gaps between words.
    var WX = 10, WW = 210, WY = 40, NB = 70, BW = WW / NB;
    var SEG = [], len = [4, 4, 2, 3, 4, 5], tot = 0, GAP = 1.4;
    for (var i = 0; i < len.length; i++) tot += len[i] + GAP;
    var acc0 = GAP / 2;
    for (i = 0; i < len.length; i++) { SEG.push([acc0 / tot, (acc0 + len[i]) / tot]); acc0 += len[i] + GAP; }
    var r = rng(907), CLEAN = [], NOISE = [], TEX = [];
    for (var b = 0; b < NB; b++) {
      var x = (b + 0.5) / NB, env = 0;
      for (i = 0; i < SEG.length; i++) {
        var a = SEG[i][0], e = SEG[i][1];
        if (x >= a && x <= e) env = Math.sin((x - a) / (e - a) * Math.PI) * (0.65 + 0.35 * Math.sin(i * 2.1 + 1));
      }
      CLEAN.push(env * (0.55 + 0.45 * r()));
      NOISE.push(0.12 + 0.2 * r());
      TEX.push(r());
    }
    // Observed amplitude of bar b under shift k.
    function amp(b, k) {
      var c = CLEAN[b];
      if (k === 0) return Math.min(1, c * 0.85 + NOISE[b]);
      if (k === 1) return c * (TEX[b] < 0.5 ? 0.55 : 1.05);
      var tail = 0;   // reverb: each bar leaks into the next few
      for (var j = 1; j <= 5 && b - j >= 0; j++) tail = Math.max(tail, CLEAN[b - j] * Math.pow(0.62, j));
      return Math.min(1, Math.max(c * 0.8, tail));
    }

    var cv = document.createElement('canvas'), g = cv.getContext('2d');
    var hint = document.createElement('span'); hint.className = 'pub-anim-hint';
    host.appendChild(cv); host.appendChild(hint);
    var col = {}, font = 'monospace';
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'bg-2'].forEach(function (k) { col[k] = ctx.color(k) || '#888'; });
      col.acc = ctx.color('st-asr') || ctx.color('red') || '#db2777';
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
    function wer(hyp) { var n = 0; for (var i = 0; i < REF.length; i++) if (hyp[i] !== REF[i]) n++; return Math.round(n / REF.length * 100); }

    // One transcript line: words appear as the cursor passes them; misrecognized words are muted and underlined.
    var TX = 64;
    function line(words, n, y, good, fresh) {
      var x = TX;
      g.font = '500 9px ' + font;
      for (var i = 0; i < n; i++) {
        var w = words[i], ok = w === REF[i], wpx = g.measureText(w).width;
        var a = i === n - 1 ? fresh : 1;
        g.globalAlpha = a;
        label(w, x, y, ok ? good : col.muted, 'left', ok && good === col.acc ? '600' : '500');
        if (!ok) {   // misrecognized: dotted underline
          g.fillStyle = col.muted;
          for (var d = 0; d < wpx; d += 2) g.fillRect(x + d, y + 2.5, 1.1, 0.9);
        }
        g.globalAlpha = 1;
        x += wpx + 5.4;
      }
    }

    var kind = 0, t = 0, last = 0, raf = 0;
    function draw() {
      var K = KINDS[kind];
      g.clearRect(0, 0, W, H);
      var prog = ramp(t, 0.3, 6), cur = WX + prog * WW;
      // Header.
      label(K.name, 6, 12, col['text-2']);
      label('unlabeled speech', W - 6, 12, col.muted, 'right');
      // Waveform, drawn up to the cursor; ahead of it, a faint preview.
      for (var b = 0; b < NB; b++) {
        var x = WX + b * BW, h = Math.max(0.8, amp(b, kind) * 17), seen = x + BW / 2 <= cur;
        g.globalAlpha = seen ? 0.85 : 0.18;
        g.fillStyle = seen ? col['text-2'] : col.muted;
        g.fillRect(x + 0.4, WY - h, BW - 0.9, h * 2);
      }
      g.globalAlpha = 1;
      if (prog > 0 && prog < 1) { g.fillStyle = col.acc; g.globalAlpha = 0.7; g.fillRect(cur, WY - 20, 1, 40); g.globalAlpha = 1; }
      // Words decoded so far: a word is emitted once the cursor passes its end.
      var n = 0, fresh = 1;
      for (var i = 0; i < SEG.length; i++) if (prog >= SEG[i][1]) { n = i + 1; fresh = clamp((prog - SEG[i][1]) / 0.03); }
      var pulse = n > 0 ? clamp(1 - (prog - SEG[n - 1][1]) / 0.06) : 0;
      // Rows.
      var Y1 = 86, Y2 = 118;
      g.fillStyle = col.line; g.fillRect(6, 70, W - 12, 0.8);
      g.fillStyle = col.muted; g.fillRect(8, Y1 - 6.5, 7, 7);
      label('source', 19, Y1, col['text-2']);
      g.fillStyle = col.acc; g.fillRect(8, Y2 - 6.5, 7, 7);
      if (pulse > 0 && prog < 1) {
        g.globalAlpha = pulse; g.strokeStyle = col.acc; g.lineWidth = 1;
        var R = 4.5 + (1 - pulse) * 2.5; g.strokeRect(11.5 - R, Y2 - 3 - R, R * 2, R * 2); g.globalAlpha = 1;
      }
      label('adapted', 19, Y2, col.acc, 'left', '600');
      line(K.src, n, Y1, col.text, fresh);
      line(K.ada, n, Y2, col.acc, fresh);
      // WER once the utterance is done.
      var done = ramp(t, 6.2, 6.7);
      if (done > 0) {
        g.globalAlpha = done;
        label('WER ' + wer(K.src) + '%', TX, Y1 + 12, col.muted);
        label('WER ' + wer(K.ada) + '%', TX, Y2 + 12, col.acc, 'left', '600');
        g.globalAlpha = 1;
      }
    }
    function frame(now) {
      var dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      t += dt;
      if (t >= PERIOD) t = 0;
      draw();
      raf = requestAnimationFrame(frame);
    }
    function setHint() { hint.textContent = 'click: ' + KINDS[(kind + 1) % KINDS.length].name; }
    host.style.cursor = 'pointer';
    host.addEventListener('click', function () { kind = (kind + 1) % KINDS.length; t = 0; setHint(); draw(); });
    setHint();
    if (ctx.reduced) t = 7;
    draw();
    return {
      start: function () { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
