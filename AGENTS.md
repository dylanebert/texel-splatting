# texel-splatting

Reference implementation for the paper in `projects/paper/` of the kex harness (arXiv 2603.14587), and the demo site at dylanebert.com/texel-splatting, deployed by `.github/workflows/pages.yml`.

- `bun dev`: run the demo locally at `localhost:3000`
- `bun run build`: build the demo into `site/demo/` for deployment
- `bun run check`: type-check `src/` and `demo/`

Pre-land check: `bun run check && bun run build`.
