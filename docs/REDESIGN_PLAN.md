# ClaimSense AI — Frontend Redesign Plan & Architecture Document

## 1. Executive Summary & Tech Stack Audit

### Target Project (Active)
- **Framework:** Django 6.1.1, Python 3.13.7
- **Database & ORM:** SQLite (`db.sqlite3`) with custom `core.models.User` (email-based auth), `VehicleImage`, `DamageInsight`, `ClaimEstimate`, `ChatConversation`, `ChatMessage`
- **AI Pipeline:** YOLOv8 (`models/weights/best.pt`) with custom classes (`dent`, `scratch`, `crack`, `glass_shatter`, `lamp_broken`, `tire_flat`), OpenCV image annotation, and Google Gemini API failover pool
- **Templating:** Django templates with template inheritance (`base.html`), vanilla CSS and JS
- **Frontend Assets:**
  - `static/css/theme.css` — CSS custom properties (tokens) for light/dark mode
  - `static/css/components.css` — Reusable UI component library
  - `static/css/style.css` — Page-specific layout rules
  - `static/vendor/lucide/lucide.min.js` — Locally vendored Lucide icon set (no external CDN dependency)

### Design Source (Uni-Store) Reference
- **Design Language:** Modern card-based UI, clean grid structures, soft shadows, rounded borders (`var(--radius-lg)`), badges with status tints, accessible split-screen authentication, and responsive mobile-first navigation.
- **Adaptation Strategy:** Recreated the look-and-feel using semantic Django templates, pure CSS custom properties, and vanilla JS without introducing npm, Node.js, Tailwind build steps, or client-side SPA frameworks.

---

## 2. Color Palette & Token System

ClaimSense AI uses a dedicated CSS variable architecture defined in `static/css/theme.css`, supporting automatic OS color-scheme preference and instant manual theme toggling via `data-theme="light|dark"`.

### Light Mode (Default)
| Token | Hex Value | Role |
|---|---|---|
| `--color-bg` | `#FFFFFF` | Primary viewport background |
| `--color-bg-secondary` | `#F8FAFC` | Surface / card background |
| `--color-heading` | `#0B1F3A` | Deep navy heading text |
| `--color-text` | `#1E293B` | Slate dark body copy |
| `--color-text-secondary` | `#475569` | Secondary / subtext |
| `--color-primary` | `#2563EB` | Royal blue brand primary |
| `--color-primary-dark` | `#1D4ED8` | Primary hover state |
| `--color-primary-light` | `#EFF6FF` | Primary subtle tint / chips |
| `--color-border` | `#E2E8F0` | Subtle divider and card border |
| `--color-severity-minor` | `#16A34A` | Minor damage indicator (Green) |
| `--color-severity-moderate` | `#D97706` | Moderate damage indicator (Amber) |
| `--color-severity-severe` | `#DC2626` | Severe damage indicator (Red) |

### Dark Mode
| Token | Hex Value | Role |
|---|---|---|
| `--color-bg` | `#0B1120` | Dark slate background |
| `--color-bg-secondary` | `#1E293B` | Elevated card surfaces |
| `--color-heading` | `#F8FAFC` | Crisp off-white headings |
| `--color-text` | `#E2E8F0` | Light text copy |
| `--color-primary` | `#3B82F6` | Accessible royal blue in dark |
| `--color-border` | `#334155` | Border dividers in dark |
| `--color-severity-minor` | `#4ADE80` | High-contrast green |
| `--color-severity-moderate` | `#FBBF24` | High-contrast amber |
| `--color-severity-severe` | `#F87171` | High-contrast red |

---

## 3. Page Architecture & Design Mapping

1. **Global Base (`templates/base.html`):**
   - Anti-FOUC inline theme script in `<head>`
   - Top navigation bar with logo, links, dynamic auth actions, and theme switch (Sun/Moon)
   - Mobile hamburger menu drawer
   - Reusable flash alerts with SVG icons
   - Floating AI Chat Assistant widget for logged-in users

2. **Landing Page (`templates/landing.html`):**
   - Served at `/`
   - Hero headline: *"Smarter Vehicle Damage Assessment. Faster Insurance Claims."*
   - Two CTAs: *"Start Vehicle Assessment"* (leads to upload/dashboard) and *"Explore How It Works"*
   - Interactive 4-step workflow, features grid, severity level preview, owner & insurer value props, and FAQ

3. **Authentication (`templates/login.html` & `templates/register.html`):**
   - Split-screen layout: left branding/stats showcase + right clean form
   - Password reveal/hide toggle
   - Google Sign-In button integration
   - Server error validation banner + client-side form validation

4. **Dashboard (`templates/dashboard.html`):**
   - Real metric stat cards: Total Scans, Average Cost, High Severity Count
   - Dual-mode input: Drag-and-drop file upload zone + Live Camera access
   - Dynamic AI detection preview: Bounding box image, confidence badges, severity indicators, itemized cost estimate, repair recommendation
   - Past assessment audit table with severity badges (color + icon + text) and direct PDF/estimator actions
   - Preserves all legacy JS hooks (`uploadForm`, `imageInput`, `dropZone`, `cameraVideo`, `captureBtn`, etc.)

5. **Claim Estimator & ROI Tool (`templates/claim_estimator.html`):**
   - Interactive calculation panel: vehicle type selector, damaged part, severity rating, OEM vs aftermarket, tier rate slider
   - Live recalculation connecting to `core:calculate_claim_api`
   - Market benchmark gauge and repair plan recommendations

---

## 4. Minimal Backend Additions (Flagged)

Only necessary, non-breaking backend extensions were added:
1. `core:register`: Implemented `register_view` in `core/views.py` and connected route in `core/urls.py` using Django's custom `User` model.
2. `core:index`: Modified `views.landing` to render `landing.html` (instead of redirecting straight to login).
3. Chat API URLs: Added `/api/chat/`, `/api/chat/history/`, `/api/chat/clear/` to `core/urls.py` hooking into existing backend chat handlers.

