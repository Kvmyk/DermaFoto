import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone",
  allowedDevOrigins: ["dermafoto.tojest.dev"],
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: "http://dermavision-backend:8000/:path*",
      },
    ];
  },
};

export default nextConfig;
