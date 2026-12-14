// The map viewer for a Geolocation artefact: every page's point for the same
// artefact as a muted dot, the open page's as an accent pin, and the selected
// geolocation's fields in words beside the map.

const GEO_ATTRIBUTION_OSM = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

function tilePresets(custom) {
    const presets = [
        {
            key: 'osm', name: 'OpenStreetMap', maxZoom: 19,
            url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
            attribution: GEO_ATTRIBUTION_OSM,
        },
        {
            key: 'topo', name: 'OpenTopoMap (terrain)', maxZoom: 17,
            url: 'https://tile.opentopomap.org/{z}/{x}/{y}.png',
            attribution: `Map data: ${GEO_ATTRIBUTION_OSM}, SRTM | Map style: &copy; <a href="https://opentopomap.org">OpenTopoMap</a> (CC-BY-SA)`,
        },
        {
            key: 'carto', name: 'CARTO light', maxZoom: 19,
            url: 'https://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png',
            attribution: `${GEO_ATTRIBUTION_OSM} &copy; <a href="https://carto.com/attributions">CARTO</a>`,
        },
    ];
    if (custom && custom.url) {
        presets.unshift({
            key: 'custom', name: 'Your tile server', maxZoom: 19,
            url: custom.url, attribution: custom.attribution || '',
        });
    }
    return presets;
}

function chosenPreset(presets, stored) {
    return presets.find((preset) => preset.key === stored) || presets[0];
}

function isCurrent(point, view) {
    return point.path === view.page && point.id === view.target_id;
}

function pinStyle(current, accent, point = {}) {
    if (point.coordinate_review_status === 'needs_review') {
        return {radius: current ? 9 : 6, color: '#9a3412', weight: 2,
            fillColor: '#f59e0b', fillOpacity: 0.35, dashArray: '3 3'};
    }
    return current
        ? {radius: 9, color: '#fff', weight: 2, fillColor: accent, fillOpacity: 1}
        : {radius: 5, color: '#333', weight: 1, fillColor: '#8a9ba8', fillOpacity: 0.75};
}

function pointLabel(point) {
    const lines = [point.verbatim ? `${point.page}: ${point.verbatim}` : point.page];
    if (point.coordinate_review_status) lines.push(point.coordinate_review_status.replaceAll('_', ' '));
    if (point.coordinate_review_reason) lines.push(point.coordinate_review_reason);
    if (point.interpretation) lines.push(`Possible ${point.interpretation}; not a confirmed position`);
    if (point.method) lines.push(point.method);
    return lines.join(' · ');
}

// Review candidates are shown separately, never as a confirmed single pin.
function mapPoints(points) {
    return points.flatMap((point) => point.coordinate_review_status === 'needs_review'
        && point.coordinate_candidates?.length
        ? point.coordinate_candidates.map((candidate) => ({...point, ...candidate})) : [point]);
}

function tooltipText(point) {
    // Leaflet interprets string tooltips as HTML. Use a text node for label data.
    return geoText('span', '', pointLabel(point));
}

// What the map does when it opens: 'fit' every pin the first time (or
// 'centre' on a lone one); after that 'restore' the last zoom and place for
// this artefact, or 'pan' to the current pin if it is off that view.
function viewPlan({saved, inSaved, count}) {
    if (!saved) return count > 1 ? 'fit' : 'centre';
    return inSaved ? 'restore' : 'pan';
}

function coverageText(pages, total) {
    const noun = total === 1 ? 'page' : 'pages';
    const verb = pages === 1 && total === 1 ? 'has' : 'have';
    return `${pages} of ${total} ${noun} ${verb} a location`;
}

function isOffline(errors, loads) {
    return loads === 0 && errors > 3;
}

// The Map tab shows one Geolocation artefact at a time: the one chosen
// before if the pipeline still has it, or else its first.
function chosenLabel(labels, stored) {
    if (!labels.length) return null;
    return labels.includes(stored) ? stored : labels[0];
}

function labelChoices(labels, humanize = (label) => label) {
    return labels.length > 1 ? labels.map((label) => ({value: label, text: humanize(label)})) : [];
}

// 'fit' every pin when the tab has new points; after that, when another page
// opens, 'pan' to its pins if they are off the map, or else 'stay'.
function tabPlan({fresh, current, inView}) {
    if (fresh) return 'fit';
    return current.length && !inView ? 'pan' : 'stay';
}

const geoSavedViews = new Map();
const GEO_TILES_KEY = 'collectra.mapTiles';

function geoAccent() {
    const value = getComputedStyle(document.documentElement).getPropertyValue('--app-primary').trim();
    return value || '#F09226';
}

function geoText(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
}

// Tiles, with a switcher and the choice remembered; with no internet, the
// bundled world outline under the pins instead.
function geoBaseLayers(map, tiles, onOffline) {
    const presets = tilePresets(tiles);
    let stored = null;
    try { stored = localStorage.getItem(GEO_TILES_KEY); } catch (error) { /* storage off */ }
    const layers = {};
    for (const preset of presets) {
        layers[preset.name] = L.tileLayer(preset.url, {maxZoom: preset.maxZoom, attribution: preset.attribution});
    }
    layers[chosenPreset(presets, stored).name].addTo(map);
    L.control.layers(layers, {}, {position: 'topright'}).addTo(map);
    map.on('baselayerchange', (event) => {
        const preset = presets.find((p) => p.name === event.name);
        try { if (preset) localStorage.setItem(GEO_TILES_KEY, preset.key); } catch (error) { /* storage off */ }
    });
    let errors = 0;
    let loads = 0;
    let outline = null;
    for (const layer of Object.values(layers)) {
        layer.on('tileload', () => { loads += 1; });
        layer.on('tileerror', () => {
            errors += 1;
            if (!outline && isOffline(errors, loads) && window.COLLECTRA_WORLD) {
                outline = L.geoJSON(window.COLLECTRA_WORLD, {
                    style: {color: '#777', weight: 1, fillColor: '#3a3a3a', fillOpacity: 0.6},
                    interactive: false,
                }).addTo(map);
                outline.bringToBack();
                onOffline();
            }
        });
    }
}

function geoClusters() {
    return typeof L.markerClusterGroup === 'function'
        ? L.markerClusterGroup({showCoverageOnHover: false, maxClusterRadius: 40})
        : L.layerGroup();
}

async function renderGeolocationArtefact(controller, view) {
    controller.clearPageArtefact();
    const abort = controller._customDisplayAbort = new AbortController();
    const host = controller.el.contentDiv;
    if (controller.el.placeholder) controller.el.placeholder.style.display = 'none';
    if (controller.el.textDisplay) controller.el.textDisplay.style.display = 'none';
    host.style.display = 'block';

    const root = geoText('div', 'geo-view');
    const mapElement = geoText('div', 'geo-map');
    const panel = geoText('div', 'geo-panel');
    panel.append(geoText('div', 'geo-panel-title', view.label));
    const fields = geoText('div', 'geo-fields');
    for (const line of view.lines || []) fields.append(geoText('div', 'geo-field', line));
    panel.append(fields);
    const coverage = geoText('div', 'geo-coverage', 'Loading the other pages…');
    panel.append(coverage);
    root.append(mapElement, panel);
    host.replaceChildren(root);

    if (typeof L === 'undefined') {
        coverage.textContent = 'The map could not load.';
        return;
    }

    const map = L.map(mapElement, {worldCopyJump: true, zoomControl: true, maxZoom: 19});
    controller._customDisplayDispose = () => {
        geoSavedViews.set(view.label, {center: map.getCenter(), zoom: map.getZoom()});
        map.remove();
    };

    const here = [view.latitude, view.longitude];
    map.setView(here, 6);

    let data = {points: [], total: 0, pages: 0, tiles: null};
    try {
        data = await window.pywebview.api.get_geolocations(view.label);
    } catch (error) {
        console.error('Could not read the other pages\' geolocations:', error);
    }
    if (abort.signal.aborted) return;
    if (!data || !data.success) data = {points: [], total: 0, pages: 0, tiles: null};

    geoBaseLayers(map, data.tiles, () => { coverage.textContent += ' · offline: showing an outline map'; });

    // The other pages, clustered and muted.
    const accent = geoAccent();
    const others = geoClusters();
    const open = (point) => {
        if (typeof window.collectraOpenPage === 'function') window.collectraOpenPage(point.index, view.label);
    };
    for (const point of mapPoints(data.points)) {
        if (isCurrent(point, view)) continue;
        const marker = L.circleMarker([point.latitude, point.longitude], pinStyle(false, accent, point));
        marker.bindTooltip(tooltipText(point));
        marker.on('click', () => open(point));
        others.addLayer(marker);
    }
    others.addTo(map);

    // The selected geolocation, on top, with its uncertainty.
    if (view.uncertainty_m && view.coordinate_review_status !== 'needs_review') {
        L.circle(here, {radius: view.uncertainty_m, color: accent, weight: 1, fillOpacity: 0.12, interactive: false}).addTo(map);
    }
    const selected = mapPoints([{...view, page: view.label}]);
    for (const point of selected) {
        const pin = L.circleMarker([point.latitude, point.longitude], pinStyle(true, accent, point)).addTo(map);
        pin.bindTooltip(tooltipText(point));
        pin.bringToFront();
    }

    const saved = geoSavedViews.get(view.label) || null;
    const inSaved = saved ? map.setView(saved.center, saved.zoom, {animate: false}).getBounds().contains(here) : false;
    const plan = viewPlan({saved, inSaved, count: data.points.length});
    if (plan === 'fit') {
        const bounds = L.latLngBounds(mapPoints(data.points).map((p) => [p.latitude, p.longitude]));
        bounds.extend(here);
        map.fitBounds(bounds, {padding: [24, 24], maxZoom: 10});
    } else if (plan === 'centre') {
        if (selected.length > 1) map.fitBounds(L.latLngBounds(selected.map(p => [p.latitude, p.longitude])), {padding: [24, 24], maxZoom: 10});
        else map.setView(here, 8);
    } else if (plan === 'pan') {
        map.panTo(here);
    }

    coverage.textContent = data.total ? coverageText(data.pages, data.total) : '';
    // The map may have been laid out while hidden; let it measure again.
    setTimeout(() => { if (!abort.signal.aborted) map.invalidateSize(); }, 0);
}


// The Map tab: every page's pin for the chosen Geolocation artefact, the open
// page's in the accent colour. Clicking a pin opens its page.
function createMapTab({rootEl, api, humanize = (label) => label, openPage, currentIndex = -1}) {
    const LABEL_KEY = 'collectra.mapTabLabel';
    rootEl.replaceChildren();
    const bar = geoText('div', 'map-tab-bar');
    const select = geoText('select', 'map-tab-select');
    select.setAttribute('aria-label', 'Geolocation to show');
    const status = geoText('span', 'map-tab-status', 'Loading…');
    bar.append(select, status);
    const mapElement = geoText('div', 'map-tab-map');
    rootEl.append(bar, mapElement);

    let current = currentIndex;
    let label = null;
    let points = [];
    let map = null;
    let pins = null;
    let highlight = null;
    let request = null;
    let offline = '';
    let based = false;
    const accent = typeof document !== 'undefined' ? geoAccent() : '#F09226';

    const drawCurrent = () => {
        if (!map) return [];
        if (highlight) highlight.remove();
        highlight = L.layerGroup().addTo(map);
        const here = points.filter((point) => point.index === current);
        for (const point of here) {
            const pin = L.circleMarker([point.latitude, point.longitude], pinStyle(true, accent, point));
            pin.bindTooltip(tooltipText(point));
            pin.on('click', () => openPage(point.index, label));
            highlight.addLayer(pin);
        }
        return here.map((point) => [point.latitude, point.longitude]);
    };

    const place = (fresh) => {
        const here = drawCurrent();
        const inView = here.length > 0 && here.every((latlng) => map.getBounds().contains(latlng));
        const plan = tabPlan({fresh, current: here, inView});
        if (plan === 'fit' && points.length) {
            const bounds = L.latLngBounds(points.map((p) => [p.latitude, p.longitude]));
            if (points.length === 1) map.setView(bounds.getCenter(), 8);
            else map.fitBounds(bounds, {padding: [24, 24], maxZoom: 10});
        } else if (plan === 'pan') {
            map.panTo(here[0]);
        }
    };

    async function load() {
        const ask = request = {};
        let data;
        try {
            data = await api.get_geolocations(label);
        } catch (error) {
            data = {success: false, error: error.message};
        }
        if (ask !== request || !map) return;
        if (!data || !data.success) {
            status.textContent = 'Could not read the pages\' locations.';
            return;
        }
        if (!based) {
            based = true;
            geoBaseLayers(map, data.tiles, () => {
                offline = ' · offline: showing an outline map';
                status.textContent += offline;
            });
        }
        points = mapPoints(data.points);
        pins.clearLayers();
        for (const point of points) {
            const marker = L.circleMarker([point.latitude, point.longitude], pinStyle(false, accent, point));
            marker.bindTooltip(tooltipText(point));
            marker.on('click', () => openPage(point.index, label));
            pins.addLayer(marker);
        }
        status.textContent = coverageText(data.pages, data.total) + ` · ${data.points.filter(p => p.coordinate_review_status === 'needs_review').length} need coordinate review · dashed amber = possible position` + offline;
        place(true);
    }

    async function start() {
        let found;
        try {
            found = await api.get_geolocation_labels();
        } catch (error) {
            found = {success: false};
        }
        const labels = found && found.success ? found.labels : [];
        let stored = null;
        try { stored = localStorage.getItem(LABEL_KEY); } catch (error) { /* storage off */ }
        label = chosenLabel(labels, stored);
        if (!label) {
            status.textContent = 'This pipeline makes no geolocations.';
            return;
        }
        const choices = labelChoices(labels, humanize);
        select.style.display = choices.length ? '' : 'none';
        for (const choice of choices) {
            const option = geoText('option', '', choice.text);
            option.value = choice.value;
            select.append(option);
        }
        select.value = label;
        select.addEventListener('change', () => {
            label = select.value;
            try { localStorage.setItem(LABEL_KEY, label); } catch (error) { /* storage off */ }
            load();
        });
        if (typeof L === 'undefined') {
            status.textContent = 'The map could not load.';
            return;
        }
        map = L.map(mapElement, {worldCopyJump: true, maxZoom: 19}).setView([0, 0], 2);
        pins = geoClusters().addTo(map);
        await load();
    }

    const started = start();
    return {
        started,
        // Shows another page as the open one.
        setCurrent(index) {
            current = index;
            if (map && points.length) place(false);
        },
        // Reads the pages again, after a run or an edit.
        refresh() {
            if (map) {
                map.invalidateSize();
                if (label) load();
            }
        },
        destroy() {
            request = null;
            if (map) { map.remove(); map = null; }
        },
    };
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        mapPoints, tilePresets, chosenPreset, isCurrent, pinStyle, pointLabel, viewPlan, coverageText, isOffline,
        chosenLabel, labelChoices, tabPlan, renderGeolocationArtefact, createMapTab,
    };
} else {
    registerArtefactRenderer('geolocation', renderGeolocationArtefact);
}
