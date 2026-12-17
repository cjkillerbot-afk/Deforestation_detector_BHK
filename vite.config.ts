import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import http from 'http';
import path from 'path';
import type {IncomingMessage, ServerResponse} from 'http';
import {defineConfig, type Plugin} from 'vite';

function createFastApiBridgePlugin(): Plugin {
  const targetHost = '127.0.0.1';
  const targetPort = Number(process.env.FASTAPI_PORT || '8000');

  return {
    name: 'fastapi-bridge-proxy',
    configureServer(server) {
      server.middlewares.use('/api', (req: IncomingMessage, res: ServerResponse, next) => {
        const reqUrl = `/api${req.url || ''}`;
        const chunks: Buffer[] = [];
        req.on('data', (chunk: Buffer) => chunks.push(chunk));
        req.on('end', () => {
          const bodyBuffer = Buffer.concat(chunks);
          const headers = {...req.headers, host: `${targetHost}:${targetPort}`};

          const proxyReq = http.request(
            {
              hostname: targetHost,
              port: targetPort,
              path: reqUrl,
              method: req.method || 'GET',
              headers,
              timeout: 4000,
            },
            (proxyRes) => {
              const statusCode = proxyRes.statusCode || 502;
              const contentType = String(proxyRes.headers['content-type'] || '');

              // In AI Studio sandboxes port 8000 may host the internal control-plane daemon (401).
              // Detect non-FastAPI 401/404 responses on /api/health so the UI smoothly enters sandbox mode
              // without noisy 401 console errors.
              if (reqUrl === '/api/health' && (statusCode === 401 || statusCode === 404)) {
                proxyRes.resume();
                res.statusCode = 200;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({status: 'offline', bridge_available: false}));
                return;
              }

              if (statusCode === 401 && contentType.includes('application/json')) {
                const errChunks: Buffer[] = [];
                proxyRes.on('data', (c: Buffer) => errChunks.push(c));
                proxyRes.on('end', () => {
                  const text = Buffer.concat(errChunks).toString('utf8');
                  if (text.includes('Missing Authorization header')) {
                    res.statusCode = 200;
                    res.setHeader('Content-Type', 'application/json');
                    res.end(JSON.stringify({bridge_available: false}));
                    return;
                  }
                  res.statusCode = statusCode;
                  for (const [k, v] of Object.entries(proxyRes.headers)) {
                    if (v !== undefined) res.setHeader(k, v);
                  }
                  res.end(text);
                });
                return;
              }

              res.statusCode = statusCode;
              for (const [k, v] of Object.entries(proxyRes.headers)) {
                if (v !== undefined) {
                  res.setHeader(k, v);
                }
              }
              proxyRes.pipe(res);
            },
          );

          proxyReq.on('error', () => {
            if (reqUrl === '/api/health') {
              res.statusCode = 200;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({status: 'offline', bridge_available: false}));
              return;
            }
            if (!res.headersSent) {
              res.statusCode = 200;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({bridge_available: false}));
            }
          });

          proxyReq.on('timeout', () => {
            proxyReq.destroy();
          });

          if (bodyBuffer.length > 0) {
            proxyReq.write(bodyBuffer);
          }
          proxyReq.end();
        });

        req.on('error', () => next());
      });
    },
  };
}

export default defineConfig(() => {
  const rootDir = import.meta.dirname;
  return {
    plugins: [
      react(),
      tailwindcss(),
      createFastApiBridgePlugin(),
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(rootDir, 'dist');
          const srcAssets = path.resolve(rootDir, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(rootDir, '.'),
      },
    },
    server: {
      hmr: process.env.DISABLE_HMR !== 'true',
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
