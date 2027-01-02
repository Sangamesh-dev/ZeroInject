// A static server for the feasibility test: the page, the runtime and the converted weights.
// Nothing is uploaded and nothing leaves the machine; this exists so a real browser can fetch files.
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve, sep } from "node:path";

const ROOT = resolve(new URL("..", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"));
const REPO = resolve(ROOT, "..");
const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript",
  ".json": "application/json", ".wasm": "application/wasm", ".onnx": "application/octet-stream",
  ".mjs.map": "application/json", ".data": "application/octet-stream",
  ".woff2": "font/woff2", ".css": "text/css", ".svg": "image/svg+xml", ".txt": "text/plain",
  // The icons and the preview card. Without this they went out as application/octet-stream, which
  // browsers sniff their way past but a link crawler does not.
  ".png": "image/png" };

// Where each URL prefix is allowed to read from. Anything outside these is refused.
const ROUTES = [
  // The public demo, served exactly as GitHub Pages would: its own folder, nothing above it.
  ["/demo/", join(ROOT, "site")],
  ["/site/", join(ROOT, "site")],
  ["/model/", join(REPO, "data", "browser")],
  ["/ort/", join(ROOT, "node_modules", "onnxruntime-web", "dist")],
  ["/tf/", join(ROOT, "node_modules", "@huggingface", "transformers", "dist")],
  ["/src/", join(ROOT, "src")],
  ["/fixtures/", join(ROOT, "tests", "fixtures")],
  ["/", join(ROOT, "public")],
];

createServer((request, response) => {
  const url = new URL(request.url, "http://127.0.0.1:8123");
  if (url.pathname === "/health") return response.writeHead(200).end("ok");

  const route = ROUTES.find(([prefix]) => url.pathname.startsWith(prefix));
  // normalize("") is ".", which resolves to the directory itself, so an empty tail is index.html.
  const asked = decodeURIComponent(url.pathname.slice(route[0].length));
  const tail = asked === "" ? "index.html" : normalize(asked);
  if (tail.startsWith("..") || tail.includes(`..${sep}`)) return response.writeHead(403).end("no");
  const file = join(route[1], tail);
  if (!file.startsWith(route[1]) || !existsSync(file) || statSync(file).isDirectory()) {
    return response.writeHead(404).end("not found");
  }
  response.writeHead(200, {
    "content-type": TYPES[extname(file)] ?? "application/octet-stream",
    "content-length": statSync(file).size,
    // Cross-origin isolation, so ONNX Runtime Web may use WebAssembly threads. The docs say
    // multi-threading needs crossOriginIsolated mode:
    // https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-embedder-policy": "require-corp",
    // frame-ancestors only works as a real header; a browser ignores it in a meta tag and logs an
    // error. The page's own meta policy therefore leaves it out and it is sent from here.
    "content-security-policy": "frame-ancestors 'none'",
  });
  createReadStream(file).pipe(response);
}).listen(8123, "127.0.0.1");
