import { mergeConfig } from 'vite';
import base from '../../vite.config';

// Preview with /api on the fixture API. /tiles is not served: the map keeps its background and the dots.
export default mergeConfig(base, { preview: { proxy: { '/api': 'http://127.0.0.1:8765' } } });
