# Design System — Archival Gallery Aesthetic

Single home for Placard's locked visual tokens, zero-clutter layout structure, and 4:5 PNG export geometry, derived from [placard-mockup.html](reference/placard-mockup.html) with all taglines and secondary labels removed.

## Locked Design Tokens

| Token | Value | Role |
|---|---|---|
| `--bg` | `#F6F4EF` | Warm museum plaster canvas |
| `--surface` | `#FCFBF8` | Archival paper cards, mats, placards |
| `--border` | `#E5E0D8` | `1px` hairline frames and dividers |
| `--text-primary` | `#1C1B19` | Deep charcoal ink |
| `--text-secondary` | `#6E6A63` | Warm slate metadata & details |
| `--accent` | `#9E4735` | Muted terracotta highlight |
| `--accent-hover` | `#83392A` | Primary CTA hover state |
| `--font-serif` | `'Instrument Serif', Georgia, serif` | Display titles, italic artwork titles |
| `--font-mono` | `'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace` | Metadata, labels, controls |
| `--radius-frame` | `2px` | Mats, placards, sample frames |
| `--radius-btn` | `4px` | Buttons, mode switch, filter pills |

## Core Views & Interactions

1. **Top Bar:** Wordmark (`PLACARD`) + `Gallery` modal trigger (saved count pill) + `About` modal trigger (with offline status & PWA install trigger).
2. **Landing View:**
   - Gallery frame with top-right `Photo` / `Vibe` switcher toggling between the drag-and-drop photo frame and the mood search form + 4 preset chips (`moody rainy night`, `warm amber still life`, `quiet marble portrait`, `ceremonial etched steel`).
   - 4-card **Sample Strip** displaying the 4 real editorial photographs ([samples-manifest.json](samples-manifest.json)) with single serif titles only (`Tabby Cat`, `Rainy Window`, `Morning Espresso`, `Portrait Study`).
3. **Scanning View:** Determinate progress bar (`0–100%`) during first-time ONNX weight loading, gliding cleanly during scan, with one concise status line.
4. **Diptych Reveal View:**
   - **Left column:** User photograph (uncropped `object-fit: contain`, clickable `Focus Area` cropper + `Reset Crop`), quoted vibe prompt, or 2×2 collection mosaic + interactive 5-swatch Color Harmony bar (click any swatch to copy hex) + **Multimodal Vector Steering** bar (`input` + `50%` blend strength slider) in photo/walk modes.
   - **Right column:** Matched artwork (`4:5` matted frame rendered uncropped via `object-fit: contain`) + **Museum Wall Placard** (`Title`, `XX%`, save heart button, `Artist, Date`, `Medium · Culture`, `Department · Museum No. ID`, `<Museum Link> ->`).
   - **Action bar:** `Download Placard`, `Walk the Gallery`, `Copy Link`, `New Photo`.
   - **Curator's Filter & Runners-Up:** Pills (`All`, `Paintings`, `Sculpture`, `Photography`, `Ancient`, `Armor & Objects`) + museum & era selectors + horizontal scrollable filmstrip (`matches[1..8]`) with thumbnail, italic title, and `%` score.
5. **My Gallery & Crop Modals:**
   - **Focus Area Modal:** Pointer/touch drag-and-resize region selector with `Free`, `1:1`, `4:5`, and `Full Image` presets.
   - **My Gallery / Shared Collection Modal:** IndexedDB-persisted saved works with `Walk from Collection` centroid search, multi-card `Export Contact Sheet` PNG, and `?collection=` share links.

## 4:5 PNG Placard Export Spec

- Canvas dimensions: `1200 x 1500` px (`4:5`), `#F6F4EF` plaster ground, `1px` `#E5E0D8` outer border.
- Waits for `document.fonts.ready` before drawing serif/mono typography.
- Fetches the matched Met artwork via `/api/img?url=...` with `crossOrigin = "anonymous"` so the Canvas never taints.
- Renders source & matched images uncropped using `contain` geometry inside `500 x 620` matted frames (and supports multi-card archival contact sheet PNG exports from My Gallery).
