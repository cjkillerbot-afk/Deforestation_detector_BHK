/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        void: '#0B1120',
        surface: '#111827',
        'surface-elevated': '#151F32',
        hairline: '#1E293B',
        emerald: {
          500: '#10B981',
        },
        amber: {
          500: '#F59E0B',
        },
        crimson: {
          500: '#EF4444',
        },
        electric: {
          500: '#3B82F6',
        },
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
    },
  },
  plugins: [],
};
