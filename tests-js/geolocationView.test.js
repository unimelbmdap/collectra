const fs = require('node:fs');
const {
    tilePresets, chosenPreset, pinStyle, isCurrent, viewPlan, coverageText, isOffline, pointLabel,
    chosenLabel, labelChoices, tabPlan,
} = require('../collectra/gui/displays/geolocation.js');

const html = fs.readFileSync(require.resolve('../collectra/gui/index.html'), 'utf8');

describe('tilePresets (where the map\'s tiles come from)', () => {
    it('offers OpenStreetMap first, then OpenTopoMap and CARTO, each with its attribution', () => {
        const presets = tilePresets(null);
        expect(presets.map((p) => p.key)).toEqual(['osm', 'topo', 'carto']);
        for (const preset of presets) {
            expect(preset.url).toMatch(/^https:\/\/.*\{z\}\/\{x\}\/\{y\}/);
            expect(preset.attribution).toMatch(/OpenStreetMap/);
            expect(preset.maxZoom).toBeGreaterThan(10);
        }
    });

    it('puts a tile server of one\'s own first', () => {
        const presets = tilePresets({ url: 'https://tiles.example.org/{z}/{x}/{y}.png', attribution: '© Museum' });
        expect(presets[0]).toMatchObject({ key: 'custom', url: 'https://tiles.example.org/{z}/{x}/{y}.png', attribution: '© Museum' });
        expect(presets).toHaveLength(4);
    });
});

describe('chosenPreset', () => {
    it('is the one chosen before, or else the first', () => {
        const presets = tilePresets(null);
        expect(chosenPreset(presets, 'topo').key).toBe('topo');
        expect(chosenPreset(presets, 'gone').key).toBe('osm');
        expect(chosenPreset(presets, null).key).toBe('osm');
    });
});

describe('pins', () => {
    const view = { page: '/p/a.hespi', target_id: 'place' };

    it('marks the selected geolocation of the open page as current', () => {
        expect(isCurrent({ path: '/p/a.hespi', id: 'place' }, view)).toBe(true);
        expect(isCurrent({ path: '/p/a.hespi', id: 'place-2' }, view)).toBe(false);
        expect(isCurrent({ path: '/p/b.hespi', id: 'place' }, view)).toBe(false);
    });

    it('draws the current one larger, in the accent colour, and the others muted', () => {
        const current = pinStyle(true, '#f09226');
        const other = pinStyle(false, '#f09226');
        expect(current.fillColor).toBe('#f09226');
        expect(other.fillColor).not.toBe('#f09226');
        expect(current.radius).toBeGreaterThan(other.radius);
    });

    it('labels a pin with only its file and coordinates on separate lines', () => {
        expect(pointLabel({page: 'a.hespi', latitude: -37.8, longitude: 144.9,
            verbatim: 'label text', coordinate_review_reason: 'review reason'}))
            .toBe('a.hespi\n37.8° S, 144.9° E');
        expect(pointLabel({page: 'b.hespi', latitude: 0, longitude: -11.1666666667}))
            .toBe('b.hespi\n0° N, 11.166667° W');
    });
});

describe('viewPlan (where the map looks)', () => {
    it('fits every pin the first time, or centres on a lone one', () => {
        expect(viewPlan({ saved: null, inSaved: false, count: 12 })).toBe('fit');
        expect(viewPlan({ saved: null, inSaved: false, count: 1 })).toBe('centre');
    });

    it('then keeps its zoom and place, panning only when the pin is off the map', () => {
        const saved = { center: [0, 0], zoom: 5 };
        expect(viewPlan({ saved, inSaved: true, count: 12 })).toBe('restore');
        expect(viewPlan({ saved, inSaved: false, count: 12 })).toBe('pan');
    });
});

describe('coverageText', () => {
    it('says how many pages have a location', () => {
        expect(coverageText(412, 600)).toBe('412 of 600 pages have a location');
        expect(coverageText(1, 1)).toBe('1 of 1 page has a location');
        expect(coverageText(0, 3)).toBe('0 of 3 pages have a location');
    });
});

describe('isOffline (when to draw the outline instead of tiles)', () => {
    it('is when tiles keep failing and none has loaded', () => {
        expect(isOffline(4, 0)).toBe(true);
        expect(isOffline(3, 0)).toBe(false);
        expect(isOffline(10, 1)).toBe(false);
    });
});

describe('the map in the page', () => {
    it('loads Leaflet, its clusters and the world outline from vendor, not the internet', () => {
        expect(html).toContain('<link rel="stylesheet" href="vendor/leaflet/dist/leaflet.css">');
        expect(html).toContain('<script src="vendor/leaflet/dist/leaflet.js"></script>');
        expect(html).toContain('<link rel="stylesheet" href="vendor/leaflet.markercluster/dist/MarkerCluster.css">');
        expect(html).toContain('<script src="vendor/leaflet.markercluster/dist/leaflet.markercluster.js"></script>');
        expect(html).toContain('<script src="vendor/natural-earth/land-110m.js"></script>');
    });

    it('has the geolocation renderer after the dispatcher, and a way to open a page from a pin', () => {
        expect(html.indexOf('<script src="displays/geolocation.js"></script>'))
            .toBeGreaterThan(html.indexOf('<script src="artefactDisplay.js"></script>'));
        expect(html).toMatch(/window\.collectraOpenPage = async \(index, label\) =>/);
        expect(html).toMatch(/\.geo-view \{/);
    });
});

describe('the Map tab', () => {
    it('shows the Geolocation chosen before, or else the first in the pipeline', () => {
        expect(chosenLabel(['place', 'collected_at'], 'collected_at')).toBe('collected_at');
        expect(chosenLabel(['place', 'collected_at'], 'gone')).toBe('place');
        expect(chosenLabel([], 'place')).toBe(null);
    });

    it('offers a choice only when the pipeline has more than one', () => {
        expect(labelChoices(['place'])).toEqual([]);
        expect(labelChoices(['place', 'collected_at'], (l) => l.toUpperCase()))
            .toEqual([{ value: 'place', text: 'PLACE' }, { value: 'collected_at', text: 'COLLECTED_AT' }]);
    });

    it('fits every pin when it has new points, and only pans to the open page after that', () => {
        expect(tabPlan({ fresh: true, current: [] })).toBe('fit');
        expect(tabPlan({ fresh: true, current: [[1, 2]] })).toBe('fit');
        expect(tabPlan({ fresh: false, current: [[1, 2]], inView: false })).toBe('pan');
        expect(tabPlan({ fresh: false, current: [[1, 2]], inView: true })).toBe('stay');
        expect(tabPlan({ fresh: false, current: [] })).toBe('stay');
    });

    it('has a toolbar button and opens like the Table and Chat tabs', () => {
        expect(html).toMatch(/id="mapToolbarBtn" onclick="openMapTab\(\)"/);
        expect(html).toMatch(/function openMapTab\(\)/);
        expect(html).toMatch(/openMapKindTab\(\)/);
        expect(html).toMatch(/createMapTab\(/);
        expect(html).toMatch(/\.map-tab-content \{/);
    });
});

describe('coordinate review', () => {
    const {mapPoints} = require('../collectra/gui/displays/geolocation.js');
    it('shows both alternatives as provisional and retains their provenance', () => {
        const point = {page: 'sheet', coordinate_review_status: 'needs_review',
            coordinate_review_reason: 'Ambiguous notation', coordinate_candidates: [
                {latitude: 0.5, longitude: 11.1, interpretation: 'decimal degrees'},
                {latitude: 50/60, longitude: 11+10/60, interpretation: 'degrees and minutes'}]};
        const points = mapPoints([point]);
        expect(points).toHaveLength(2);
        expect(points[0].coordinate_review_status).toBe('needs_review');
        expect(points[1].coordinate_review_reason).toBe('Ambiguous notation');
        expect(pinStyle(false, '#fff', points[0]).dashArray).toBe('3 3');
    });
});
