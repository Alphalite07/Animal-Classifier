import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Dual-target Vite config:
//   - `npm run build`       -> web/dist       (FastAPI full-stack bundle, base "/")
//   - `npm run build:pages` -> web/dist-pages (GitHub Pages static demo, base "./", VITE_DEMO_MODE="static")
export default defineConfig(({ mode }) => {
  const isStaticPages = mode === 'pages' || process.env.VITE_DEMO_MODE === 'static'
  return {
    plugins: [react()],
    base: isStaticPages ? './' : '/',
    define: {
      'import.meta.env.VITE_DEMO_MODE': JSON.stringify(isStaticPages ? 'static' : 'server'),
    },
    build: {
      outDir: isStaticPages ? 'dist-pages' : 'dist',
      emptyOutDir: true,
    },
    server: {
      // dev only: proxy API calls to FastAPI so `npm run dev` works standalone
      proxy: { '/api': 'http://localhost:8000', '/health': 'http://localhost:8000' },
    },
  }
})
