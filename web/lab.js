// A small physics model for the star lab: what Kepler would record as a companion crosses a star.
{
  const EARTH = 1 / 109.1;          // Earth's radius in units of the Sun's
  const READ = 0.0204;              // Kepler adds up light for 29.4 minutes per point, in days
  const YEARS = 1400;               // days of data over the mission

  // Share of a disc of radius r covered by a disc of radius R whose centre is d away.
  const covered = (d, r, R) => {
    if (d >= r + R) return 0;
    if (d <= Math.abs(R - r)) return R >= r ? 1 : (R / r) ** 2;
    const a = Math.acos((d * d + r * r - R * R) / (2 * d * r)), b = Math.acos((d * d + R * R - r * r) / (2 * d * R));
    const area = r * r * a + R * R * b - 0.5 * Math.sqrt((-d + r + R) * (d + r - R) * (d - r + R) * (d + r + R));
    return area / (Math.PI * r * r);
  };

  // A star is brighter in the middle than at its edge, so it is treated as stacked rings.
  const RINGS = 40, u1 = 0.4, u2 = 0.26;
  const glow = (r) => { const m = Math.sqrt(1 - r * r); return 1 - u1 * (1 - m) - u2 * (1 - m) ** 2; };
  const steps = Array.from({ length: RINGS }, (_, i) => {
    const r = (i + 1) / RINGS, middle = (i + 0.5) / RINGS;
    return { r, drop: glow(middle) - (i + 1 < RINGS ? glow((i + 1.5) / RINGS) : 0) };
  });
  const total = steps.reduce((s, { r, drop }) => s + drop * r * r, 0);
  const hidden = (d, size) => steps.reduce((s, { r, drop }) => s + drop * r * r * covered(d, r, size), 0) / total;

  // earths: companion size, height: how far from the star's middle it crosses (0 to 1.2),
  // shine: its light compared with the star's, days: length of one orbit.
  const scene = ({ earths, height, shine, days }) => {
    const size = earths * EARTH, far = Math.max(1.3 + size, 4.21 * days ** (2 / 3)); // Kepler's third law
    const reach = Math.sqrt(Math.max(0, (1 + size) ** 2 - height ** 2));
    const lasts = (days / Math.PI) * Math.asin(Math.min(1, reach / far));
    const place = (phase) => { // phase in orbits, 0 when the companion is in front
      const turn = 2 * Math.PI * phase;
      return { x: far * Math.sin(turn), y: height * Math.cos(turn), front: Math.cos(turn) > 0 };
    };
    const light = (phase) => {
      const { x, y, front } = place(phase), d = Math.hypot(x, y);
      const lost = front ? hidden(d, size) : shine * covered(d, size, 1);
      return 1 - lost / (1 + shine);
    };
    return { size, far, days, lasts: Math.max(lasts, 0.02), place, light, misses: reach === 0 };
  };

  // Repeatable noise, so a slider moves the curve and nothing else jumps about.
  const noise = (seed) => {
    let s = seed;
    const next = () => { s = (s * 1664525 + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
    return () => Math.sqrt(-2 * Math.log(next())) * Math.cos(2 * Math.PI * next());
  };

  // The same repair as fill_dip() in Python: a dip narrower than a step of the whole-orbit view
  // is lost by the median, so it is put back from the zoom.
  const fillDip = (whole, zoom, days, lasts, half) => {
    const step = days / whole.length, fine = 20, slices = zoom.length * fine, width = (2 * half) / slices;
    if (lasts >= 2 * step) return whole;
    const sums = {};
    for (let i = 0; i < slices; i++) {
      const at = Math.floor((-half + (i + 0.5) * width + days / 2) / step);
      (sums[at] ??= []).push(zoom[Math.floor(i / fine)]);
    }
    const out = whole.slice();
    for (const [at, v] of Object.entries(sums)) {
      const share = Math.min(1, (v.length * width) / step);
      out[at] = share * (v.reduce((a, b) => a + b, 0) / v.length) + (1 - share) * whole[at];
    }
    return out;
  };

  const SHARE = 0.02;      // light given by the star next door, when the dip happens there
  const WOBBLE = 4e-6;     // position noise in arcseconds for each ppm of brightness noise

  // Everything the network reads, binned by median as in exofinder/lightcurve.py. away is the
  // distance in arcseconds to the star where the dip happens, or 0 for the target itself.
  const views = (input) => {
    const s = scene(input), { days, lasts } = s, away = input.away || 0, share = away ? SHARE : 1;
    const lost = (phase) => share * (1 - s.light(phase));
    const make = (value, noiseLevel, from, half, bins, seed, turns = 1) => {
      const rand = noise(seed), wide = (2 * half) / bins;
      const points = Math.max(1, (YEARS / days / turns) * (wide / READ));
      const spread = (1.25 * noiseLevel) / Math.sqrt(points);
      const samples = 9, blur = 5;
      return Array.from({ length: bins }, (_, i) => {
        const inside = Array.from({ length: samples }, (_, j) => {
          const t = from - half + (i + (j + 0.5) / samples) * wide;
          let sum = 0;
          for (let k = 0; k < blur; k++) sum += value((t + ((k + 0.5) / blur - 0.5) * READ) / days);
          return sum / blur;
        }).sort((a, b) => a - b);
        return inside[samples >> 1] + spread * rand();
      });
    };
    const zoomHalf = Math.min(2.5 * lasts, days / 2), grain = input.grain * 1e-6, fall = (p) => -lost(p);
    const move = (p) => { const d = lost(p); return (away * d) / (1 - d); };
    const whole = make(fall, grain, 0, days / 2, 201, 11), zoom = make(fall, grain, 0, zoomHalf, 101, 29);
    const deepest = lost(0), reads = Math.max(1, (YEARS / days) * ((0.8 * lasts) / READ));
    const error = (1.25 * input.grain * WOBBLE) / Math.sqrt(reads), size = Math.hypot(move(0), 1.2 * error);
    return {
      whole: fillDip(whole, zoom, days, lasts, zoomHalf), zoom,
      odd: make(fall, grain, 0, zoomHalf, 101, 31, 2), even: make(fall, grain, 0, zoomHalf, 101, 37, 2),
      second: make(fall, grain, days / 2, zoomHalf, 101, 41),
      shift: make(move, input.grain * WOBBLE, 0, zoomHalf, 101, 43),
      distance: deepest > 0 ? (size * (1 - deepest)) / deepest : 0, certainty: size / error,
      zoomHalf, scene: s, share, away,
    };
  };

  globalThis.LAB = { scene, views, fillDip };
}
// ﹏𓊝﹏
