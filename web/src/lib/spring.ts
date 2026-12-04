/** The one spring every animated number and needle uses: critically damped, no overshoot. */
export const SPRING = { omega: 14 };

export interface Spring { value: number; velocity: number; target: number }

export function step(s: Spring, dt: number, omega = SPRING.omega): Spring {
  const x = s.value - s.target;
  const e = Math.exp(-omega * dt);
  const c = s.velocity + omega * x;
  return { target: s.target, value: s.target + (x + c * dt) * e, velocity: (s.velocity - omega * c * dt) * e };
}

export const settled = (s: Spring, eps = 1e-3): boolean => Math.abs(s.value - s.target) < eps && Math.abs(s.velocity) < eps;

/** Drives `onValue` toward `to`; returns a cancel function. */
export function animate(from: number, to: number, onValue: (v: number) => void, velocity = 0): () => void {
  let s: Spring = { value: from, velocity, target: to };
  let last = performance.now();
  let raf = 0;
  const tick = (now: number) => {
    s = step(s, Math.min((now - last) / 1000, 0.05));
    last = now;
    if (settled(s)) return onValue(to);
    onValue(s.value);
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(raf);
}
