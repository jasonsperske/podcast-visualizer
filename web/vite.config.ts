import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';
import { libraryPlugin } from './server/library.ts';

/** The analyzer's library: episodes, edits, voice profiles. */
const LIBRARY = path.resolve(import.meta.dirname, process.env.PODVIZ_LIBRARY ?? '../library');

export default defineConfig(({ mode }) => ({
  plugins: [react(), ...(mode === 'lib' ? [] : [libraryPlugin(LIBRARY)])],
  build:
    mode === 'lib'
      ? {
          lib: { entry: 'src/lib/index.ts', formats: ['es'], fileName: 'podcast-visualizer' },
          rollupOptions: { external: ['react', 'react-dom', 'react/jsx-runtime'] },
          outDir: 'dist',
          copyPublicDir: false,
        }
      : { outDir: 'dist-demo' },
  test: { environment: 'jsdom' },
}));
