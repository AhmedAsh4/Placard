# Collection Schema — Multi-Museum Open Access & Sharded Binary Bundle

Single home for dataset curation constraints, Curator department taxonomy, and the Cloudflare Pages lazy-loaded sharded data bundle (`web/public/data/`).

## Dataset Constraints ($0 Static Pages Tier)

- **Sources:**
  - The Met Open Access CSV (`metmuseum/openaccess` on GitHub), bare IDs (e.g., `"43782"`).
  - Art Institute of Chicago API (`api.artic.edu/api/v1/artworks/search`), `aic:{id}`.
  - Cleveland Museum of Art Open Access API (`openaccess-api.clevelandart.org`), `cma:{id}`.
  - National Gallery of Art Open Data CSVs (`NationalGalleryOfArt/opendata`), `nga:{id}`.
- **License filter:** Strictly `Is Public Domain` / CC0 / `openaccess == 1`.
- **Sharded capacity target:** **~16,000 artworks** packed into per-row `int4` shards (`4 + 256 = 260` bytes/work; e.g., Met `~2.2 MB`, AIC/CMA/NGA `~0.65 MB` each — well under Cloudflare Pages' 25 MiB per-file limit).
- **Anti-bloat rule:** Sample balanced counts across Curator categories; exclude coins, medals, tokens, sherds, fragments, and placeholder `"Images Restricted"` notices; strip non-English pipe-separated title prefixes (`clean_title`).

## Curator's 5 Department Buckets

| UI Filter Bucket | Typical Museum Departments / Classifications |
|---|---|
| `Paintings` | European/American/Asian Paintings, Drawings & Prints, Watercolors |
| `Sculpture` | European/Medieval/Modern/Ancient Sculpture, Statues, Busts, Reliefs |
| `Photography` | Photographs, Daguerreotypes, Gelatin Silver Prints |
| `Ancient` | Egyptian, Greek and Roman, Ancient Near Eastern, Mediterranean Antiquities |
| `Armor & Objects` | Arms and Armor, Islamic Decorative Objects, Ceramics, Metalwork, Textiles, Musical Instruments |

## Static Asset Bundle (`web/public/data/` -> `dist/data/`)

| File | Format | Purpose |
|---|---|---|
| `manifest.json` | JSON `DataManifest` (`v: 1`) | Unified 512d mean vector, `int4-row` format spec, and per-museum shard offsets/sizes (~6 KB) |
| `embeddings-{slug}.bin` | Packed per-row `int4` `[float32[N], uint8[N, 256]]` | Lazy-loaded per-museum quantized embeddings (`260 bytes/work`) |
| `metadata-{slug}.json` | JSON compact `v: 3` columnar table | `{ v: 3, museum, museumName, imgPrefix, imgSuffix?, urlPrefix, urlSuffix?, depts, eras, rows }` |
| `samples.json` | JSON `SamplesBundle` | `{ samples: [...], vibePresets: {...}, vibePresetVectors: {...} }` with `queryVectorB64` for 0ms samples & presets |

## Artwork Metadata Record Schema (`metadata-{slug}.json` decoded item)

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | Bare Met `Object ID` or namespaced `aic:{id}` / `cma:{id}` / `nga:{id}` |
| `museum` | `string` | Museum slug (`"met"`, `"aic"`, `"cma"`, `"nga"`) |
| `museumName` | `string` | Full museum attribution |
| `title` | `string` | English artwork title |
| `artist` | `string` | Artist display name or `"Unknown Artisan"` |
| `date` | `string` | Object date display string (e.g. `"1878"`, `"ca. 490 BCE"`) |
| `medium` | `string` | Medium / technique description |
| `culture` | `string` | Culture, origin, or nationality |
| `department` | `string` | Exact match to one of the 5 Curator buckets |
| `era` | `string` | Coarse era bucket (`"Antiquity"`, `"Medieval & Renaissance"`, `"17th-18th c."`, `"19th-20th c."`, `"Undated"`) |
| `image` | `string` | Official museum CDN/IIIF thumbnail URL |
| `url` | `string` | Official museum collection page |
| `aspectRatio` | `number` | `width / height` rounded to 3 decimals |
| `palette` | `string[]` | Exactly 5 uppercase `#RRGGBB` hex colors sorted dark-to-light |
