# Coverage files

## wikipedia_football_infobox_pages_2026-12-10.csv
This file lists every English Wikipedia page that embeds a gridiron football infobox (gridiron football biography, NFL player, AFL biography, gridiron person, college player), 54,993 pages in all, sorted by live byte size. It was pulled via the API on 2026-12-09/10 for the longest-wiki-nfl-2026 video.

- `in_corpus` marks whether the title is in `data/raw/wikipedia/pages/` (title match), 5,944 pages.
- Coverage gap: the stratified pull holds only 32 of the 50 largest of these pages, 56 of the top 100 and 242 of the top 500. Tom Brady, Aaron Hernandez, Colin Kaepernick, Antonio Brown, Tim Tebow, Johnny Manziel, Pat Tillman and Byron White are missing.
- This is not an NFL-only list. It includes college-only players, CFL players and wrestlers (Dwayne Johnson, Brock Lesnar). Filter by category before using it as "NFL players".
- Method and proof: `sports_analytics_tiktok/src/videos/longest-wiki-nfl-2026/research/verification.md`.
