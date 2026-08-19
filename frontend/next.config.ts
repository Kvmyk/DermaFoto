import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  allowedDevOrigins: ["dermafoto.tojest.dev"],
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: "http://backend:8000/:path*",
      },
    ];
  },
};

export default nextConfig;
