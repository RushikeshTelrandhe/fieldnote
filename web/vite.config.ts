import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Dev: the FastAPI server (uvicorn fieldnote.app:app --port 8000) owns /api and /file.
export default defineConfig({
  plugins: [react()],
  server: {
    host: true, // reachable from a phone on the same network
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/file': 'http://127.0.0.1:8000',
    },
  },
})
