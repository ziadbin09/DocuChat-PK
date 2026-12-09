# DocuChat light "glow card" theme: design

## Intent
Restyle the DocuChat dashboard to look like the referenced bento "glow card" component (rounded cards, cursor-following glow border, spotlight and grid, per-card accent colours, small uppercase labels, live pulse dots, slide-in motion), but in a **light** palette, with richer animations. Same features, new look.

## Goals
- Every panel (documents, chat, sources) is a floating rounded card on a soft light background, with the cursor glow border, inner spotlight and masked grid from the reference.
- One accent per card: amber (documents), indigo (chat), cyan (sources); emerald for cited/success states; fuchsia for small highlights.
- Better motion: messages and source cards slide in (staggered), streaming answer shows a blinking caret, stats count up, chips and doc rows lift with a coloured shadow on hover, citation click flashes the source card with its accent glow, upload box glows while dragging.
- Footer info becomes small stat tiles (documents, chunks indexed, search mode, model) with a pulsing "live" dot.

## Non-goals / anti-goals
- No React, Tailwind, shadcn or build step; no backend changes.
- No dark mode (light only, per request).
- Animations must never get in the way: honour `prefers-reduced-motion`, keep text readable, no layout jumps while streaming.

## Approaches
- **A. Restyle the existing `app/static/index.html` with CSS + ~a few dozen lines of vanilla JS for the glow (chosen).** One file, no tooling, keeps all chat/streaming/citation logic.
- B. Rebuild the frontend in React + TS + Tailwind + shadcn. Rejected: adds Node, a build stage and a full rewrite of working logic just for a theme.

## Decisions (builder's calls, stated)
- Palette: page `#f4f6fb`, card `#ffffff`, border `rgba(15,23,42,.08)`, text slate-900/600/400, glow strength tuned for light backgrounds.
- Glow uses CSS custom properties (`--x`, `--y`) set from one delegated `pointermove` listener, so no per-card listeners.
- Layout stays three columns with gaps between cards (bento feel); existing breakpoints kept.
- Font stays the system UI stack; numbers use tabular figures.
