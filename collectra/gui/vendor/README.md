These pinned third-party assets are bundled so the GUI can run without network access.
See manifest.json for package versions, upstream archive URLs, licenses, and included files.
Each package's license is kept in its directory; OpenSeadragon is in ../openseadragon.

Local changes:
- Bootswatch's Google Fonts import is replaced with a comment. index.html loads
  the bundled Source Sans Pro stylesheet instead (400, 600, and 700 weights).
- Source Sans Pro's stylesheet combines its three normal Latin font faces.
- Only assets used by the GUI and their license files are included.

EasyMDE is configured with autoDownloadFontAwesome: false and spellChecker: false
so it does not fetch additional dependencies at runtime.

Bootstrap's `scss/` folder is bundled unmodified so that a pipeline's
`theme: FILENAME.scss` can be compiled at load time (see collectra/gui/scss_theme.py).

Leaflet and Leaflet.markercluster draw the Geolocation map (displays/geolocation.js).
The map's tiles come from the tile server chosen on the map, not from here.
natural-earth/land-110m.js is Natural Earth's 1:110m land GeoJSON with its
coordinates rounded to 0.01 degrees, set as window.COLLECTRA_WORLD: the map's
outline when no tiles can load (offline).
