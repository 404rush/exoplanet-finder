// Runs the trained networks in the browser. Mirrors exofinder/model.py.
{
  // Half precision numbers are unpacked by hand, since not every browser has Float16Array.
  const unpack = (text) => {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    const half = new Uint16Array(bytes.buffer), out = new Float32Array(half.length);
    for (let i = 0; i < half.length; i++) {
      const h = half[i], sign = h >> 15 ? -1 : 1, power = (h >> 10) & 31, rest = h & 1023;
      out[i] = sign * (power ? 2 ** (power - 15) * (1 + rest / 1024) : 2 ** -14 * (rest / 1024));
    }
    return out;
  };

  const { shapes, count, weights, cutoff } = globalThis.MODEL;
  const all = unpack(weights);
  let at = 0;
  const take = (n) => all.subarray(at, (at += n));
  const nets = Array.from({ length: count }, () =>
    Object.fromEntries(Object.entries(shapes).map(([name, layers]) => [
      name, layers.map((shape) => ({ shape, w: take(shape.reduce((a, b) => a * b)), b: take(shape[0]) })),
    ])));

  // One convolution followed by ReLU. x holds `channels` rows of `length` numbers.
  const conv = (x, length, { shape: [out, channels, kernel], w, b }) => {
    const y = new Float32Array(out * length), pad = kernel >> 1;
    for (let o = 0; o < out; o++) {
      const row = o * length;
      y.fill(b[o], row, row + length);
      for (let c = 0; c < channels; c++) for (let k = 0; k < kernel; k++) {
        const weight = w[(o * channels + c) * kernel + k], shift = k - pad, from = c * length + shift;
        const end = Math.min(length, length - shift);
        for (let i = Math.max(0, -shift); i < end; i++) y[row + i] += weight * x[from + i];
      }
      for (let i = row; i < row + length; i++) if (y[i] < 0) y[i] = 0;
    }
    return y;
  };

  const pool = (x, channels, length) => {
    const half = length >> 1, y = new Float32Array(channels * half);
    for (let c = 0; c < channels; c++) for (let i = 0; i < half; i++)
      y[c * half + i] = Math.max(x[c * length + 2 * i], x[c * length + 2 * i + 1]);
    return y;
  };

  const branch = (x, layers) => {
    let length = x.length / layers[0].shape[1];
    for (let i = 0; i < layers.length; i += 2) {
      x = conv(conv(x, length, layers[i]), length, layers[i + 1]);
      x = pool(x, layers[i + 1].shape[0], length);
      length >>= 1;
    }
    return x;
  };

  const decide = (x, layers) => {
    layers.forEach(({ shape: [out, size], w, b }, n) => {
      const y = new Float32Array(out);
      for (let o = 0; o < out; o++) {
        let sum = b[o];
        for (let i = 0; i < size; i++) sum += w[o * size + i] * x[i];
        y[o] = n < layers.length - 1 && sum < 0 ? 0 : sum;
      }
      x = y;
    });
    return x[0];
  };

  const median = (v) => {
    const s = Float64Array.from(v).sort(), m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };

  // The same preparation as prepare() in exofinder/dataset.py. A clue that is missing gets the
  // value that says nothing.
  const LENGTH = 101;
  const prepare = (views) => {
    const { whole, zoom, odd = zoom, even = zoom, second, shift, distance = 0, certainty = 0 } = views;
    const fall = (v) => { const d = median(v) - Math.min(...v); return d > 0 ? d : 1; };
    const over = (v, by) => { const mid = median(v); return Array.from(v, (x) => (x - mid) / by); };
    const depth = fall(zoom), c = LENGTH >> 1, none = new Array(LENGTH).fill(0);
    const top = shift ? Math.max(...shift.map(Math.abs)) || 1 : 1;
    const rows = [over(zoom, depth), over(odd, depth), over(even, depth),
      second ? over(second, depth).map((x) => Math.max(-5, Math.min(5, x))) : none, shift ? shift.map((x) => x / top) : none];
    const ppm = Math.min(1e6, Math.max(1, (median(zoom) - median(zoom.slice(c - 4, c + 5))) * 1e6));
    const facts = [(Math.log10(ppm) - 3) / 1.5, Math.log10(Math.min(100, Math.max(0.1, distance))),
      Math.log10(1 + Math.min(1000, Math.max(0, certainty)))];
    return { whole: Float32Array.from(over(whole, fall(whole))), zoom: Float32Array.from(rows.slice(0, ROWS).flat()),
      facts: facts.slice(0, FACTS), ppm };
  };

  const ROWS = shapes.zoom[0][1], FACTS = shapes.decide[0][1] - 2 * 32 * 12;
  const score = (views) => {
    const p = prepare(views);
    const each = nets.map((net) => {
      const a = branch(p.whole, net.whole), b = branch(p.zoom, net.zoom);
      const x = new Float32Array(a.length + b.length + FACTS);
      x.set(a); x.set(b, a.length); x.set(p.facts, a.length + b.length);
      return 1 / (1 + Math.exp(-decide(x, net.decide)));
    });
    return each.reduce((a, b) => a + b, 0) / each.length;
  };

  globalThis.NET = { score, prepare, median, cutoff, rich: ROWS > 1 };
}

// ﹏𓊝﹏
