# Repository Guidelines

## Project Structure & Module Organization

This is a Quartz v5 site publishing the notes in `content/` to GitHub Pages. Notes are organized by subject (`content/Mathematics/`, `content/Computer Science/`, and so on); shared images live in `content/assets/`. `content/.obsidian/` is a tracked vault configuration, apart from device-specific files excluded by `.gitignore`.

`quartz.config.yaml` controls the site, plugins, theme, and layout. Quartz's TypeScript/Preact engine is in `quartz/`, with site-specific SCSS in `quartz/styles/custom.scss`. The local sidebar plugin is in `plugins/sidebar-toggle/` (its checked-in `dist/` files are what the site loads). `scripts/subset-fonts.sh` rebuilds the self-hosted fonts in `quartz/static/fonts/`. `docs/` contains upstream Quartz documentation, and `public/` is generated output.

## Build, Test, and Development Commands

Use Node 22.22 or newer and npm 10.9.2 or newer.

- `npm ci` installs the locked dependencies.
- `npx quartz build --serve` builds the site locally and starts a preview server.
- `npm test` runs the test suite with `tsx` and Node's test runner.
- `npm run check` checks TypeScript and Prettier formatting; `npm run format` applies Prettier.
- `npm run docs` previews the documentation in `docs/`.
- `scripts/subset-fonts.sh` regenerates local font subsets after adding Chinese text. It requires `python3`, `fontTools`, `brotli`, and the source fonts described in the script.

## Coding Style & Naming Conventions

Prettier enforces two-space indentation, a 100-column width, double quotes, no semicolons, and trailing commas. TypeScript is strict and rejects unused locals and parameters. Name TypeScript tests `*.test.ts` beside the code under test. Preserve human-readable note and asset names, including spaces; use existing subject folders for new notes. Quartz resolves relative Markdown links and image embeds against those names.

## Testing Guidelines

Behavior changes to Quartz belong in colocated `node:test` tests using `node:assert`; run them with `npm test`. No coverage threshold is configured. For content, check the rendered preview and broken links or images. Run `npm run check` before submitting code changes.

## Commit & Pull Request Guidelines

Use Conventional Commit prefixes seen in project history, such as `feat(sidebar-toggle): ...`, `fix: ...`, `style: ...`, or `ci: ...`. Automated vault imports use `Quartz sync: ...`; leave those commits to the sync process.

PR descriptions should explain the change and its validation, note linked issues where applicable, and include screenshots for visible layout changes. Quartz behavior changes should include a changeset via `npx changeset`; content edits generally do not need one.
