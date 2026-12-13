import { expect, test } from 'vitest';
import { messages, nextMessage } from './spinner';

test('never repeats the previous message', () => {
  let m = messages()[0]!;
  for (let i = 0; i < 200; i++) { const n = nextMessage(m); expect(n).not.toBe(m); m = n; }
});
