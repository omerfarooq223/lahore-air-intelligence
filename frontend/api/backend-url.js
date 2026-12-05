/**
 * Vercel Serverless Function: GET /api/backend-url
 * Returns the backend API URL from Vercel's environment variables.
 */
module.exports = (req, res) => {
  const backendUrl = (
    process.env.BACKEND_API_URL ||
    process.env.RENDER_URL ||
    process.env.API_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    ""
  ).trim().replace(/\/+$/, "");

  res.setHeader("Cache-Control", "public, s-maxage=120, stale-while-revalidate=300");
  res.setHeader("Content-Type", "application/json");
  return res.status(200).json({ backendUrl });
};
