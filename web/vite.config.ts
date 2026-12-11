import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // dev only: proxy API calls to FastAPI so `npm run dev` works standalone
    proxy: { "/api": "http://localhost:8000", "/health": "http://localhost:8000" },
  },
})
