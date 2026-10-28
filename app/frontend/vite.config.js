import {defineConfig} from 'vite';
export default defineConfig({
  esbuild:{jsx:'automatic'},
  // Rollup's tree-shaking analysis stalls this small local testing app.
  // Keep minification; accepting a slightly larger bundle makes builds reliable.
  build:{rollupOptions:{treeshake:false}},
});
