import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// NovaCart never holds a key. The browser calls /api/... on this dev server, and the proxy below
// adds the chat key as it forwards the request. CHAT_API_KEY is read here, in Node, and is not
// exposed to the client: only names starting with VITE_ reach the bundle, and this one does not.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const key = env.CHAT_API_KEY || ''

  return {
    plugins: [react(), tailwindcss()],
    server: {
      port: 5174,
      proxy: {
        '/api': {
          target: env.SHIELD_API_URL || 'http://localhost:8000',
          changeOrigin: true,
          configure: (proxy) => {
            proxy.on('proxyReq', (proxyReq) => {
              if (key) proxyReq.setHeader('X-API-Key', key)
            })
            if (!key) {
              console.warn('[novacart] CHAT_API_KEY is not set: the Shield API will answer 401.')
            }
          },
        },
      },
    },
  }
})
