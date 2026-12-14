import { defineConfig } from 'vite'

export default defineConfig({
  build: {
    lib: {
      entry: 'src/main.ts',
      name: 'ColonyReplay',
      formats: ['iife'],
      fileName: () => 'viewer.js',
    },
    target: 'es2022',
    minify: true,
    sourcemap: false,
  },
})
