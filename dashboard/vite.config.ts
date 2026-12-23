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
        // 127.0.0.1, never 'localhost'. Node 18+ resolves localhost to ::1 first,
        // uvicorn binds IPv4, and every proxied call dies with ECONNREFUSED ::1:8000 —
        // which surfaces as a 500 from the dev server and sends the dashboard into
        // demo mode, so it looks like the API is broken rather than unreachable.
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
});
