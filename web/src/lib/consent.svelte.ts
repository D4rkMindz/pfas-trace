// Google Analytics 4 loads only after the visitor accepts the consent bar. No VITE_GA_ID (dev, tests): nothing loads.
const ID: string | undefined = import.meta.env.VITE_GA_ID;
const KEY = 'consent';
type State = 'unknown' | 'granted' | 'denied';

function stored(): State {
  try {
    const s = localStorage.getItem(KEY);
    if (s === 'granted' || s === 'denied') return s;
  } catch { /* blocked storage: ask */ }
  return 'unknown';
}

export const consent = $state({ state: (ID ? stored() : 'denied') as State });

function persist(s: State) {
  consent.state = s;
  try { localStorage.setItem(KEY, s); } catch { /* blocked storage: ask again next visit */ }
}

function start() {
  const w = window as unknown as { dataLayer?: unknown[] };
  if (!ID || w.dataLayer) return;
  w.dataLayer = [];
  // gtag.js reads the `arguments` object, not an array.
  function gtag(..._: unknown[]) { w.dataLayer!.push(arguments); }
  gtag('js', new Date());
  gtag('config', ID);
  const s = document.createElement('script');
  s.async = true;
  s.src = `https://www.googletagmanager.com/gtag/js?id=${ID}`;
  document.head.append(s);
}

export const grant = () => { persist('granted'); start(); };
export const deny = () => persist('denied');
/** Privacy page: forget the choice and reload, so a running gtag.js stops and the bar asks again. */
export function reset() {
  try { localStorage.removeItem(KEY); } catch { /* nothing stored */ }
  location.reload();
}

if (consent.state === 'granted') start();
