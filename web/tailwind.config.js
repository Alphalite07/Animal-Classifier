/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        carbon: "#09090B",
        surface: "#111114",
        hairline: "#1E1E22",
        ink: "#F4F4F5",
        secondary: "#71717A",
        muted: "#52525B",
        signal: "#E5E7EB",
        amber: "#F59E0B",
      },
      fontFamily: {
        sans: ["Inter", "-apple-system", "sans-serif"],
        mono: ["IBM Plex Mono", "ui-monospace", "monospace"],
      },
      maxWidth: { workbench: "1180px" },
    },
  },
  plugins: [],
};
