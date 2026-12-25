/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        luxury: {
          forest: '#06110C',
          forestSoft: '#0B1D15',
          charcoal: '#171717',
          charcoalLight: '#222222',
          crimson: '#A31C1B',
          crimsonHover: '#BE2322',
          crimsonGlow: '#D13837',
          gray: '#B0B0B0',
          emerald: '#1E8E5A',
        },
      },
      fontFamily: {
        display: ['"Cormorant Garamond"', 'Georgia', 'serif'],
        sans: ['"Inter"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      boxShadow: {
        luxury: '0 20px 50px -15px rgba(0, 0, 0, 0.75)',
        crimson: '0 10px 35px -10px rgba(163, 28, 27, 0.55)',
      },
    },
  },
  plugins: [],
}
