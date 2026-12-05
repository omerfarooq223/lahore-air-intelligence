/**
 * Injects Vercel environment variables into frontend/env.js at build time.
 * Supports BACKEND_API_URL, RENDER_URL, API_URL, and NEXT_PUBLIC_API_URL.
 */
const fs = require("fs");
const path = require("path");

const backendUrl = (
  process.env.BACKEND_API_URL ||
  process.env.RENDER_URL ||
  process.env.API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  ""
).trim().replace(/\/+$/, "");

const targetPath = path.join(__dirname, "env.js");

const content = `// Auto-generated during Vercel build from environment variables
window.BACKEND_API_URL = "${backendUrl}";
`;

fs.writeFileSync(targetPath, content, "utf8");
console.log(`[inject_env] BACKEND_API_URL configured: "${backendUrl || "(empty - runtime fallback active)"}"`);
