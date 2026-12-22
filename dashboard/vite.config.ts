import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * The FastAPI gateway mounts the built assets at /dashboard/, so `base` has to
 * match or the hashed asset URLs resolve against the API root.
 *
 * In dev, /api is proxied to the gateway on :8000 so `npm run dev` talks to the
 * real service with no CORS configuration on the Python side.
 */
export default defineConfig({
  base: '/dashboard/',
  plugins: [react()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    chunkSizeWarningLimit: 700,
  },
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
});
