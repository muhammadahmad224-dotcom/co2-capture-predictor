# Design reference — CO₂ Capture Capacity Predictor

This note records the visual system used by `app.py`: the tokens, geometry,
motion and accessibility rules that keep the hosted build and the local build
consistent. It is a reference for future edits, not an end-user guide.

## 1. Design direction

The interface uses a glossy, Apple-style **liquid glass** language:

- soft light fields behind a near-white or near-black canvas;
- translucent panels with 24–34 px backdrop blur and saturated glass;
- hairline borders, specular highlights and long, low-opacity shadows;
- rounded, tactile controls with generous spacing;
- one blue accent for actions and live values, with colour reserved for status.

Charts follow the same palette. Pipeline PNGs stay light and are framed on a
light paper surface in both themes, because they are generated artefacts rather
than interface surfaces.

## 2. Typography

```css
font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display",
             "SF Pro Text", "Segoe UI", Roboto, "Helvetica Neue",
             "Epilogue", Arial, sans-serif;
```

- **Display and body:** the same platform stack. macOS resolves to SF Pro,
  Windows to Segoe UI, and Linux falls back to the bundled Epilogue WOFF2
  files, then Arial.
- **Display weight:** 700, tracking −0.045 em, line-height 1.01.
- **Section headings:** 650 weight, tracking −0.03 em.
- **Body:** 400–550 weight, line-height 1.6.
- **Numerals:** tabular figures on metric values and the capacity tape so live
  predictions do not shift horizontally.
- **Labels:** 0.72 rem, medium weight, sentence case. Uppercase tracking is
  reserved for small eyebrows and section kickers.

Epilogue is bundled in `static/fonts/` and is only used when no platform font
matches. No network request is needed.

## 3. Colour tokens

`app.py` defines the palette in `LIGHT_THEME` and `DARK_THEME`, converts each
key to a CSS custom property in `build_css()`, and switches the whole interface
by replacing the token block. Widget overrides live in `WIDGET_CSS`; dim-room
refinements live in `DARK_CSS`.

### Core surfaces and text

| Token | Light | Dark | Use |
|---|---|---|---|
| `bg` | `#F5F5F7` | `#0A0A0C` | canvas |
| `card` | `#FBFBFD` | `#1C1C1E` | raised surfaces, menus |
| `ink` | `#1D1D1F` | `#F5F5F7` | primary text |
| `ink_soft` | `#424245` | `#D1D1D6` | body copy |
| `muted` | `#6E6E73` | `#A1A1A6` | captions, secondary labels |
| `primary` | `#0066CC` | `#2997FF` | actions, links, live marker |
| `primary_hover` | `#0071E3` | `#4AA9FF` | pointer hover |
| `accent_ink` | `#0057B8` | `#4AA9FF` | accent text on tinted surfaces |
| `on_primary` | `#F5F5F7` | `#0A0A0C` | text on the primary button gradient |
| `success` | `#1F7A33` | `#30D158` | favourable state |
| `warning` | `#9A4E00` | `#FF9F0A` | caution state |
| `error` | `#C40012` | `#FF453A` | error state |
| `grid` | `#D2D2D7` | `#3A3A3C` | chart rules and separators |

### Primary button gradient

The primary CTA is a vertical gradient. Its stops are tokens so the label keeps
its contrast on the lightest stop, not only the base colour.

| Token | Light | Dark | Use |
|---|---|---|---|
| `cta_top` | `#0868CC` | `#3AA3FF` | gradient start |
| `cta_bottom` | `#005FBF` | `#2997FF` | gradient end |
| `cta_top_hover` | `#0A5FB8` | `#55B0FF` | hover gradient start |
| `cta_bottom_hover` | `#0057B3` | `#4AA9FF` | hover gradient end |

### Glass and light fields

| Token | Light | Dark |
|---|---|---|
| `glass` | white gradient at 90% → 64% | white gradient at 11% → 4% |
| `glass_border` | `rgba(255,255,255,.88)` | `rgba(255,255,255,.14)` |
| `glass_shadow` | `0 28px 70px -34px rgba(0,0,0,.30)` | `0 28px 70px -34px rgba(0,0,0,.85)` |
| `sheen` | `inset 0 1px 0 rgba(255,255,255,.95)` | `inset 0 1px 0 rgba(255,255,255,.14)` |
| `glow_1` | blue 20% | blue 30% |
| `glow_2` | violet 15% | violet 24% |
| `glow_3` | rose 10% | rose 16% |

The canvas is a fixed three-field radial gradient over `bg`. Glass panels use
`backdrop-filter: blur(...) saturate(...)` plus a one-pixel inset highlight.

## 4. Geometry

| Element | Radius | Notes |
|---|---|---|
| Hero panel | 34 px | 26 px below 640 px |
| Metric strip | 26 px | 22 px below 640 px |
| Guide / result | 26 / 32 px | result 26 px below 640 px |
| Tabs, buttons | 980 px | pill geometry |
| Inputs, selects | 14 px | 3 px focus ring |
| Expanders, upload | 20 px | glass surface |
| Images | 22 px | light paper frame |
| Chart blocks | 26 px | bordered container |

Spacing follows a 4 px scale. Main content is capped at 1200 px; side padding is
1 rem on small screens, 2 rem on desktop. Sections use 2–2.2 rem vertical
rhythm. Dividers are one-pixel `rule` lines, never heavy borders.

## 5. Interaction states

- **Hover:** buttons brighten to `card`, border moves to `clay`, shadow lifts;
  tabs reveal a faint surface; links move to `primary_hover`.
- **Active:** buttons scale to 0.985 for tactile feedback.
- **Focus-visible:** 2 px `accent` ring at 72% opacity with a 3 px offset;
  inputs and selects also receive a 3 px soft accent halo.
- **Disabled:** Streamlit's native opacity is left intact so state remains
  obvious.
- **Scrollbars:** thin, rounded, 18% ink thumb with a transparent track;
  hover raises the thumb to 30%.

Focus rings are never removed. Motion is decorative only.

## 6. Motion

- Hero, metric strip, tabs, guide and result rise 12 px and fade in over
  0.58–0.62 s with `cubic-bezier(.22,.61,.36,1)`.
- Staggering is 50–140 ms.
- The capacity marker breathes on a 3.6 s loop.
- Button transitions run at 250–300 ms. Tab pills change their background
  instantly and animate only colour and shadow, so the light base palette never
  shows through as a pale flash during a switch.
- `prefers-reduced-motion: reduce` collapses animation and transition durations
  to 0.001 ms and disables smooth scrolling.

## 7. Responsive rules

| Breakpoint | Behaviour |
|---|---|
| ≤ 1000 px | hero stacks, metric strip becomes two columns, guide becomes two columns, content columns stack |
| ≤ 640 px | hero type drops to 2.25 rem, metrics become one column, guide becomes one column, result padding tightens, tabs become a horizontal scroller |

The tab bar switches from a wrapped pill group to a single scrollable row on
phones, so the navigation never breaks into a tall block. The capacity tape
keeps its labels inside the track with edge alignment.

## 8. Accessibility

Every text pair was checked against WCAG 2.1 contrast:

| Pair | Ratio | Result |
|---|---|---|
| Light ink on canvas | 15.46:1 | AAA |
| Light muted on canvas | 4.66:1 | AA |
| Light blue on canvas | 5.11:1 | AA |
| Light accent text on tinted surface | 5.50:1 | AA |
| Light canvas on blue | 5.11:1 | AA |
| Light CTA label, lightest stop | 4.99:1 | AA |
| Light CTA label, hover stops | 5.77:1 | AA |
| Light success on canvas | 4.96:1 | AA |
| Dark ink on canvas | 18.17:1 | AAA |
| Dark muted on canvas | 7.69:1 | AAA |
| Dark blue on canvas | 6.56:1 | AA |
| Dark accent text on canvas | 7.92:1 | AAA |
| Dark CTA label, lightest stop | 6.56:1 | AA |
| Dark CTA label, hover stops | 7.92:1 | AAA |
| Dark success on canvas | 9.78:1 | AAA |
| Light chart text on chart paper | 4.99:1 | AA |
| Dark chart text on chart paper | 6.70:1 | AA |
| Dark active segment text on `seg_active` | 4.70:1 | AA |

Additional rules:

- State is never carried by colour alone; labels and copy name the state.
- Focus is always visible and follows the accent colour.
- Reduced motion is respected.
- Decorative glows and noise are `pointer-events: none`.
- Charts use solid grid colours (not CSS `rgba()` strings) because matplotlib
  validates colour values before rendering.
- Streamlit widgets keep a light base theme underneath the selected palette, so
  dark-mode overrides for tab labels, selects, sliders, expanders and primary
  buttons use high-specificity selectors with `!important`. Check these after any
  Streamlit upgrade.
- Number and text inputs carry the palette through the whole BaseWeb subtree:
  `input`, `[data-baseweb="base-input"]`, the `[data-baseweb="input"]` wrapper and
  the `stNumberInputContainer` rows all use `var(--input-bg)`. The stock grey
  `.st-*` class would otherwise leave a near-white field under light text.
- Input and BaseWeb wrapper transitions are disabled (`transition: none`) so a
  theme switch cannot freeze a stale dark or light field colour.
- Placeholders use `var(--muted)` at full opacity; widget labels use `var(--ink)`;
  tooltip, sidebar-collapse and heading-anchor icons use `var(--muted)` /
  `var(--accent-ink)` instead of inheriting Streamlit's near-black icon colour.
- Toast, status, spinner and exception surfaces use `var(--card)` / `var(--ink)`
  so transient feedback stays legible in both themes.
- The audit composites only solid ancestor backgrounds. Decorative gradient
  glows are excluded so they do not create false positives; primary CTA labels
  are instead checked separately against both gradient stops.

## 9. Theming architecture

```text
LIGHT_THEME / DARK_THEME  →  build_css(theme_name)
                          →  CSS_TEMPLATE tokens + WIDGET_CSS (+ DARK_CSS)
                          →  st.session_state["theme"]
apply_matplotlib_theme()  →  chart colours and module-level constants
```

Streamlit does not repaint on a runtime theme config change, so the app injects
the full stylesheet for the selected tokens on each run. The switch lives under
**Appearance** in the sidebar and persists for the session. Starting a new
session returns to light mode.

When adding a token:

1. add it to both theme dictionaries;
2. reference it with `var(--token-name)` in the stylesheet;
3. confirm matplotlib never receives a CSS-only value such as `rgba(...)`;
4. re-run the contrast check and AppTest.

## 10. 3D visuals

The visuals live in the **3D visuals (optional)** tab and reuses the same token block as the
rest of the app. Its extra tokens are already part of `LIGHT_THEME` /
`DARK_THEME`:

| Token | Light | Dark | Use |
|---|---|---|---|
| `track_border` | `rgba(0,0,0,.08)` | `rgba(255,255,255,.14)` | segmented-control outline |
| `seg_active` | `#FBFBFD` | `#3A3A3C` | active segment fill |

### Surfaces

- `.studio-chip-row` — a wrapping row of small glass chips. Each chip uses
  `var(--card)`, `var(--glass-border)` and `var(--sheen)`; the label is
  `var(--muted)` at 0.59 rem uppercase, the value `var(--ink)` at 0.86 rem.
- `.studio-title` — 1.14 rem / 700 in `var(--ink)`; one per view.
- `.studio-sub` — 0.82 rem body copy in `var(--ink-soft)`, capped at 62 rem.
- `.studio-minihead` — inline section label; any trailing `<span>` is
  `var(--muted)` and 450 weight.
- `.studio-callout` — an accent-tinted note with a 3 px `var(--accent)` left
  rule. It carries the “screening estimate” and “control demonstration” copy.
- `.studio-footnote` — the closing disclaimer, `var(--muted)`, separated by a
  `var(--rule)` top border.
- `[data-testid="stPlotlyChart"]` — 18 px glass frame using `var(--card)`,
  `var(--glass-border)` and the standard sheen/shadow pair.

### Segmented control

Streamlit 1.50 renders `st.segmented_control` as `button[kind="segmented_control"]`
with the selected option carrying `kind="segmented_controlActive"`. Style by
`kind`, not by `aria-pressed` or `data-testid`: the buttons expose neither, and
the wrapper is `[data-testid="stButtonGroup"]`. Active text uses
`var(--accent-ink)` so it stays readable on the `seg_active` fill (light
`#0057B8` on `#FBFBFD`; dark `#4AA9FF` on `#3A3A3C`, both AA).

### Plotly

- Pass `theme=None` to `st.plotly_chart`; the figure layout carries explicit
  `paper_bgcolor`, `plot_bgcolor`, font, grid and scene colours from
  `viz3d.palette(theme_name)`.
- Every chart key includes both the data token and the theme name
  (`..._{token}_{theme_name}`). Streamlit keys an element by its key, so this
  forces a fresh chart when the theme changes; without it the old palette stays
  on screen until another rerun.
- The modebar is restyled through `.js-plotly-plot .plotly .modebar-btn path`:
  `var(--muted)` at rest, `var(--accent)` on hover/active. The logo and
  cloud-export button are removed in `PLOTLY_CONFIG`.
- Plotly is bundled with Streamlit 1.50. No chart asset leaves the machine; the
  offline audit expects zero external requests.
- Scene axes use the same `muted` / grid pair as the 2D charts. Light chart text
  is `#6E6E73` on `#FBFBFD` (≈4.99:1); dark chart text is `#A1A1A6` on
  `#1C1C1E` (≈6.7:1).

After a theme toggle, allow one to three seconds for the replacement chart to
mount before auditing fills; the rerun and the Plotly render are asynchronous.

## 11. File ownership

- `app.py` — interface, tokens, charts, copy.
- `app_local.py` — local entry point with the Backend tab.
- `viz3d.py` — 3D figures, PCA map and screening simulations.
- `.streamlit/config.toml` — light defaults, upload size, static serving.
- `static/fonts/` — offline fallback font only.
- `outputs/plots/` — pipeline-generated PNGs, not design assets.
- `docs/SIMULATION.md` — equations, assumptions and references for the studio.

The design is self-contained: no CDN, no remote font, no runtime internet
dependency.
