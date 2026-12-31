/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        obsidian: '#050811',
        panel: '#0b1120',
        panel2: '#111a2e',
      },
    },
  },
  plugins: [],
}
