# Light glow theme: implementation plan

**Goal:** Restyle `app/static/index.html` to the light glow-card theme.
**Spec:** `docs/superpowers/specs/2026-12-10-light-glow-theme-design.md`
**Execution:** native, single task (one self-contained HTML file; no backend changes, so the existing pytest suite stays the regression check).

## Task 1: Restyle index.html
- [ ] Replace the `<style>` block: light palette, `.glow` card shell (`--x`/`--y`/`--rgb`, `@property --glow-a`), accents amber/indigo/cyan, emerald for cited, motion keyframes, reduced-motion overrides.
- [ ] Update markup: three `.glow` cards (aside amber, main indigo, sources cyan), card headers with uppercase eyebrows, stat tiles, status pill, scope pill, sources empty state.
- [ ] JS: one delegated `pointermove` handler driving the glow; `countTo(el, n)` for stats; staggered `--i` on doc rows and source cards; streaming caret; busy/scope pills. All existing chat, upload, delete and citation logic unchanged.
- [ ] Verify: `pytest` passes; run `python run.py --llm extractive`, upload a doc, ask a question, click a citation, check glow, animations and the 1100px / 700px breakpoints in the browser; no console errors.

## Review focus
- Streaming answers must not jump or flicker while the caret is appended.
- Glow must not block clicks (pseudo-elements are `pointer-events: none`).
- Long file names and long source passages still truncate/scroll.
- `prefers-reduced-motion` shows a static UI.
- Server unreachable shows a red status instead of "Online".
