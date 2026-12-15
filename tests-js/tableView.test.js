const { Tab, Panel } = require('../collectra/gui/panelSystem.js');
const { serializeArrangement, restorePanelTabs } = require('../collectra/gui/arrangement.js');
const {
    tableColumnDefs, tableHeader, compareNumbers, tableRowIndex, createTableView, cellEditorFor, parseClipboard, formatClipboard, rangeBounds, pasteTargets,
    findTableMatches,
} = require('../collectra/gui/tableView.js');

globalThis.window = { addEventListener() {}, removeEventListener() {} };
const gridEl = () => ({ addEventListener() {}, removeEventListener() {}, querySelectorAll: () => [] });

describe('tableColumnDefs', () => {
    it('pins the file name and makes one text column per artefact label', () => {
        const defs = tableColumnDefs(['title', 'body.text'], (label) => label.toUpperCase());

        expect(defs.map((d) => d.field)).toEqual(['name', 'title', 'body.text']);
        expect(defs[0]).toMatchObject({ headerName: 'File', pinned: 'left' });
        expect(defs[2]).toMatchObject({ headerName: 'BODY.TEXT' });
    });

    describe('cells that hold text but cannot be edited', () => {
        const severalTexts = { __locked: { title: { kind: 'several', count: 2 } }, title: 'a | b' };
        const cutText = { __locked: { title: { kind: 'cut' } }, title: 'xxxx…' };
        const params = (data) => ({ data, value: data && data.title, colDef: { field: 'title' } });
        const title = () => tableColumnDefs(['title'], (label) => label.toUpperCase())[1];

        it('are marked, and only those', () => {
            const rule = title().cellClassRules['table-cell-locked'];

            expect(rule(params(severalTexts))).toBe(true);
            expect(rule(params(cutText))).toBe(true);
            expect(rule(params({ title: 'free', __editable: ['title'] }))).toBe(false);
            expect(rule(params({ name: 'blank page' }))).toBe(false);
            expect(rule({ data: undefined, colDef: { field: 'title' } })).toBe(false);
        });

        it('say why in the tooltip, and where to edit', () => {
            const tip = title().tooltipValueGetter;

            expect(tip(params(severalTexts))).toBe('This cell holds 2 texts. Edit them on the TITLE tab.');
            expect(tip(params(cutText))).toBe('This text is too long to edit here. Edit it on the TITLE tab.');
        });

        it('keep the text as the tooltip for any other cell', () => {
            const tip = title().tooltipValueGetter;

            expect(tip(params({ title: 'plain', __editable: ['title'] }))).toBe('plain');
            expect(tip(params({ name: 'blank page' }))).toBeUndefined();
        });
    });

    it('adds match classes that follow the context', () => {
        const defs = tableColumnDefs(['title'], (label) => label, { isMatch: () => true, isCurrentMatch: () => false });

        expect(defs[1].cellClassRules['table-cell-match']({})).toBe(true);
        expect(defs[1].cellClassRules['table-cell-match-current']({})).toBe(false);
    });
});

describe('columns of numbers, such as a geolocation\'s', () => {
    const parts = {
        'place:latitude': { label: 'place', column: 'latitude', numeric: true },
        'place:longitude': { label: 'place', column: 'longitude', numeric: true },
    };
    const humanize = (label) => label[0].toUpperCase() + label.slice(1);
    const defs = () => tableColumnDefs(['title', 'place:latitude', 'place:longitude'], humanize, {}, parts);

    it('are headed by the artefact and the column', () => {
        expect(tableHeader('place:latitude', parts, humanize)).toBe('Place latitude');
        expect(tableHeader('title', parts, humanize)).toBe('Title');
        expect(defs().map((d) => d.headerName)).toEqual(['File', 'Title', 'Place latitude', 'Place longitude']);
        expect(defs().map((d) => d.field)).toEqual(['name', 'title', 'place:latitude', 'place:longitude']);
    });

    it('are right-aligned and sorted as numbers, with what is not a number last', () => {
        const latitude = defs()[2];
        expect(latitude.type).toBe('rightAligned');
        expect(latitude.comparator).toBe(compareNumbers);
        expect(defs()[1].type).toBeUndefined();
        const sorted = ['10', '-37.8', '', '1 | 3', '2.5'].sort(compareNumbers);
        expect(sorted).toEqual(['-37.8', '2.5', '10', '1 | 3', '']);
    });

    it('mark a saved value that is wrong, and say what is wrong', () => {
        const latitude = defs()[2];
        const data = { 'place:latitude': '137.8', __editable: ['place:latitude'], __problems: { 'place:latitude': 'Latitude must be between −90 and 90' } };
        const params = { data, value: '137.8', colDef: { field: 'place:latitude' } };
        expect(latitude.cellClassRules['table-cell-problem'](params)).toBe(true);
        expect(latitude.cellClassRules['table-cell-problem']({ data: { __problems: {} } })).toBe(false);
        expect(latitude.cellClassRules['table-cell-problem']({ data: undefined })).toBe(false);
        expect(latitude.tooltipValueGetter(params)).toBe('Latitude must be between −90 and 90. Type a new value to put it right.');
    });
});

describe('findTableMatches', () => {
    const rows = [
        { index: 0, name: 'a', title: 'Ranunculus', note: 'x' },
        { index: 1, name: 'b', title: 'x', note: 'RANUNCULUS sp.' },
    ];

    it('finds a case-insensitive substring in text columns, row by row then column by column', () => {
        expect(findTableMatches(rows, ['title', 'note'], 'ranun')).toEqual([
            { index: 0, label: 'title' },
            { index: 1, label: 'note' },
        ]);
    });

    it('ignores the File column', () => {
        expect(findTableMatches([{ index: 0, name: 'ranunculus.jpg', title: 'x' }], ['title'], 'ranun')).toEqual([]);
    });

    it('skips null, undefined and non-string cells without throwing', () => {
        const odd = [{ index: 0, a: null }, { index: 1, a: undefined }, { index: 2, a: 42 }, { index: 3 }];
        expect(findTableMatches(odd, ['a'], '4')).toEqual([]);
    });

    it('treats regex characters literally', () => {
        const one = [{ index: 0, a: 'a(b.c' }];
        expect(findTableMatches(one, ['a'], '(')).toHaveLength(1);
        expect(findTableMatches(one, ['a'], 'b.c')).toHaveLength(1);
        expect(findTableMatches(one, ['a'], 'a.c')).toEqual([]);
    });

    it('returns nothing for an empty or whitespace query', () => {
        expect(findTableMatches(rows, ['title'], '')).toEqual([]);
        expect(findTableMatches(rows, ['title'], '   ')).toEqual([]);
    });

    it('trims the query', () => {
        const one = [{ index: 0, a: 'Ranunculus ? NDM 148.' }];
        expect(findTableMatches(one, ['a'], '  ndm ')).toEqual([{ index: 0, label: 'a' }]);
    });

    it('finds columns whose label contains a dot', () => {
        expect(findTableMatches([{ index: 3, 'body.text': 'hello' }], ['body.text'], 'ell')).toEqual([{ index: 3, label: 'body.text' }]);
    });
});

describe('tableRowIndex', () => {
    it('is the index when that page has a row, else null', () => {
        const rows = [{ index: 0 }, { index: 2 }];
        expect(tableRowIndex(rows, 2)).toBe(2);
        expect(tableRowIndex(rows, 1)).toBeNull();
        expect(tableRowIndex(rows, -1)).toBeNull();
    });
});

// A stand-in for AG Grid that keeps rows and their selection. Like the real
// grid it reports a selection later, when flush() is called.
function fakeGridLib() {
    const lib = { options: null, nodes: [], pending: [], flush: () => lib.pending.splice(0).forEach((fn) => fn()) };
    lib.createGrid = (el, options) => {
        lib.options = options;
        const api = {
            setGridOption: (name, value) => {
                options[name] = value;
                if (name === 'rowData') {
                    lib.nodes = value.map((data, position) => {
                        const node = {
                            data, selected: false, rowIndex: position, isSelected: () => node.selected,
                            setData: (newData) => { node.data = newData; },
                        };
                        node.setSelected = (flag) => {
                            node.selected = flag;
                            lib.pending.push(() => options.onRowSelected({ node, data }));
                        };
                        return node;
                    });
                }
            },
            forEachNode: (fn) => lib.nodes.forEach(fn),
            getAllDisplayedColumns: () => (options.columnDefs || []).map((def) => ({ getColId: () => def.field })),
            getDisplayedRowCount: () => lib.nodes.length,
            refreshCells: jest_fn(),
            ensureNodeVisible: jest_fn(),
            ensureIndexVisible: jest_fn(),
            ensureColumnVisible: jest_fn(),
            getDisplayedRowAtIndex: (i) => lib.nodes[i],
            destroy: jest_fn(),
        };
        lib.api = api;
        return api;
    };
    lib.themeQuartz = { withParams: (params) => ({ params }) };
    return lib;
}
function jest_fn() {
    const fn = (...args) => { fn.calls.push(args); };
    fn.calls = [];
    return fn;
}

describe('createTableView', () => {
    const data = { columns: ['title'], rows: [{ index: 0, name: 'a', title: 'A' }, { index: 1, name: 'b', title: 'B' }] };

    it('selects the current page without telling the page to load it', () => {
        const lib = fakeGridLib();
        const onSelect = jest_fn();
        const view = createTableView({ gridEl: gridEl(), agGridLib: lib, onSelect });

        view.setData(data, 1);
        lib.flush();

        expect(lib.nodes.map((n) => n.selected)).toEqual([false, true]);
        expect(onSelect.calls).toEqual([]);
        expect(lib.api.ensureNodeVisible.calls.length).toBe(1);
    });

    it('moves the selection with the page and reports a row the user picks', () => {
        const lib = fakeGridLib();
        const onSelect = jest_fn();
        const view = createTableView({ gridEl: gridEl(), agGridLib: lib, onSelect });
        view.setData(data, 0);

        lib.flush();
        view.setCurrent(1);
        lib.flush();
        expect(lib.nodes.map((n) => n.selected)).toEqual([false, true]);
        expect(onSelect.calls).toEqual([]);

        lib.nodes[0].setSelected(true); // the user clicks the first row
        lib.flush();
        expect(onSelect.calls).toEqual([[0]]);
    });

    it('selects no row when the current page is not in the table', () => {
        const lib = fakeGridLib();
        const view = createTableView({ gridEl: gridEl(), agGridLib: lib, onSelect: jest_fn() });

        view.setData(data, -1);

        expect(lib.nodes.map((n) => n.selected)).toEqual([false, false]);
    });

    it('selects the row the focus moves to', () => {
        vi.useFakeTimers();
        const lib = fakeGridLib();
        const onSelect = jest_fn();
        const view = createTableView({ gridEl: gridEl(), agGridLib: lib, onSelect, focusDelayMs: 10 });
        view.setData(data, 0);

        lib.flush();
        lib.options.onCellFocused({ rowIndex: 1 });
        vi.advanceTimersByTime(20);
        lib.flush();

        expect(lib.nodes[1].selected).toBe(true);
        expect(onSelect.calls).toEqual([[1]]);
        vi.useRealTimers();
    });
});

// A cell element as the grid draws it: its column, and the index of the row around it.
function cellElement(row, colId) {
    const classes = new Set();
    return {
        classes,
        classList: { toggle: (name, on) => (on ? classes.add(name) : classes.delete(name)) },
        getAttribute: (name) => (name === 'col-id' ? colId : null),
        closest: () => ({ getAttribute: () => String(row) }),
    };
}

describe('the selected range', () => {
    const data = { columns: ['title'], rows: [{ index: 0, name: 'a', title: 'A' }, { index: 1, name: 'b', title: 'B' }] };
    const shown = () => [[0, 'name'], [0, 'title'], [1, 'name'], [1, 'title']].map(([row, col]) => cellElement(row, col));
    const inRange = (cells) => cells.map((cell) => cell.classes.has('table-cell-in-range'));
    const open = (cells) => {
        const lib = fakeGridLib();
        const view = createTableView({ gridEl: { ...gridEl(), querySelectorAll: () => cells }, agGridLib: lib, onSelect: jest_fn() });
        view.setData(data, 0);
        return { lib, view };
    };

    it('is painted on the cells already shown, without redrawing any of them', () => {
        // A redraw replaces the text under the pointer, and the browser then drops the click.
        const cells = shown();
        const { lib, view } = open(cells);
        const redraws = lib.api.refreshCells.calls.length;

        view.setRange({ anchor: { row: 0, col: 1 }, focus: { row: 1, col: 1 } });

        expect(inRange(cells)).toEqual([false, true, false, true]);
        expect(lib.api.refreshCells.calls.length).toBe(redraws);
    });

    it('moves when a new range is made, and goes when there is none', () => {
        const cells = shown();
        const { view } = open(cells);
        view.setRange({ anchor: { row: 0, col: 0 }, focus: { row: 0, col: 0 } });
        expect(inRange(cells)).toEqual([true, false, false, false]);

        view.setRange({ anchor: { row: 1, col: 0 }, focus: { row: 1, col: 1 } });
        expect(inRange(cells)).toEqual([false, false, true, true]);

        view.setRange(null);
        expect(inRange(cells)).toEqual([false, false, false, false]);
    });
});

describe('searching the table', () => {
    const data = { columns: ['title'], rows: [{ index: 0, name: 'a', title: 'A' }, { index: 1, name: 'b', title: 'B' }] };
    const cell = (index) => ({ data: { index }, colDef: { field: 'title' } });
    const rules = (lib) => lib.options.columnDefs[1].cellClassRules;
    const open = (extra = {}) => {
        const lib = fakeGridLib();
        const onSelect = jest_fn();
        const view = createTableView({ gridEl: gridEl(), agGridLib: lib, onSelect, ...extra });
        view.setData(data, 0);
        lib.flush();
        return { lib, view, onSelect };
    };

    it('returns the matches and refreshes the cells', () => {
        const { lib, view } = open();
        const before = lib.api.refreshCells.calls.length;

        expect(view.setSearch('b')).toEqual([{ index: 1, label: 'title' }]);
        expect(lib.api.refreshCells.calls.length).toBeGreaterThan(before);
    });

    it('marks only the matching cells, and the current one once it is shown', () => {
        const { lib, view } = open();
        view.setSearch('b');

        expect(rules(lib)['table-cell-match'](cell(1))).toBe(true);
        expect(rules(lib)['table-cell-match'](cell(0))).toBe(false);
        expect(rules(lib)['table-cell-match-current'](cell(1))).toBe(false);

        view.showMatch(0);
        expect(rules(lib)['table-cell-match-current'](cell(1))).toBe(true);
    });

    it('scrolls to the row and column without selecting it', () => {
        const { lib, view, onSelect } = open();
        view.setSearch('b');

        view.showMatch(0);
        lib.flush();

        expect(lib.api.ensureIndexVisible.calls.at(-1)[0]).toBe(1);
        expect(lib.api.ensureColumnVisible.calls.at(-1)[0]).toBe('title');
        expect(onSelect.calls).toEqual([]);
    });

    it('marks the match without scrolling when asked not to', () => {
        const { lib, view } = open();
        view.setSearch('b');

        view.showMatch(0, false);

        expect(rules(lib)['table-cell-match-current'](cell(1))).toBe(true);
        expect(lib.api.ensureIndexVisible.calls).toEqual([]);
        expect(lib.api.ensureColumnVisible.calls).toEqual([]);
    });

    it('ignores a position with no match', () => {
        const { lib, view } = open();
        view.setSearch('b');

        view.showMatch(5);
        view.showMatch(-1);

        expect(lib.api.ensureIndexVisible.calls).toEqual([]);
        expect(rules(lib)['table-cell-match-current'](cell(1))).toBe(false);
    });

    it('clears the matches for an empty query', () => {
        const { lib, view } = open();
        view.setSearch('b');

        expect(view.setSearch('')).toEqual([]);
        expect(rules(lib)['table-cell-match'](cell(1))).toBe(false);
    });

    it('searches the text as it was edited, not as it was loaded', () => {
        const { lib, view } = open();
        lib.nodes[1].setData({ index: 1, name: 'b', title: 'edited' }); // a saved edit

        expect(view.setSearch('edited')).toEqual([{ index: 1, label: 'title' }]);
        expect(view.setSearch('b')).toEqual([]);
    });

    it('drops matches left from before when the data is replaced', () => {
        const { lib, view } = open();
        view.setSearch('b');

        view.setData(data, 0);

        expect(rules(lib)['table-cell-match'](cell(1))).toBe(false);
    });
});

describe('cellEditorFor', () => {
    it('edits one line of text in the cell', () => {
        expect(cellEditorFor({ value: 'one line' })).toMatchObject({ component: 'agTextCellEditor' });
        expect(cellEditorFor({ value: undefined })).toMatchObject({ component: 'agTextCellEditor' });
    });

    it('uses a larger box for text with line breaks, so they are not lost', () => {
        for (const value of ['a\nb', 'a\r\nb']) {
            expect(cellEditorFor({ value })).toMatchObject({ component: 'agLargeTextCellEditor', popup: true });
        }
    });
});

describe('parseClipboard and formatClipboard', () => {
    it('reads tab-separated cells and lines, ignoring one trailing line break', () => {
        expect(parseClipboard('a\tb\nc\td\n')).toEqual([['a', 'b'], ['c', 'd']]);
        expect(parseClipboard('one')).toEqual([['one']]);
        expect(parseClipboard('a\r\nb')).toEqual([['a'], ['b']]);
        expect(parseClipboard('')).toEqual([]);
    });

    it('reads a quoted cell that holds tabs, line breaks and quotes', () => {
        expect(parseClipboard('"line 1\nline 2"\t"say ""hi"""\tplain')).toEqual([['line 1\nline 2', 'say "hi"', 'plain']]);
    });

    it('keeps an empty cell between two tabs', () => {
        expect(parseClipboard('a\t\tc')).toEqual([['a', '', 'c']]);
    });

    it('formats what it reads', () => {
        const rows = [['plain', 'two\nlines'], ['say "hi"', '']];
        expect(parseClipboard(formatClipboard(rows))).toEqual(rows);
    });
});

describe('pasteTargets', () => {
    const bounds = rangeBounds({ anchor: { row: 2, col: 3 }, focus: { row: 1, col: 1 } });

    it('takes the corners of a range dragged in any direction', () => {
        expect(bounds).toEqual({ r1: 1, r2: 2, c1: 1, c2: 3 });
    });

    it('fills every cell of the range with a single value', () => {
        const targets = pasteTargets([['x']], bounds, 10, 10);
        expect(targets).toHaveLength(6);
        expect(new Set(targets.map((t) => t.text))).toEqual(new Set(['x']));
    });

    it('lays a block from the top-left of the range, cut off at the table edge', () => {
        const targets = pasteTargets([['a', 'b'], ['c', 'd']], bounds, 3, 2);
        expect(targets).toEqual([{ row: 1, col: 1, text: 'a' }, { row: 2, col: 1, text: 'c' }]);
    });
});

describe('pasting into the table', () => {
    const data = {
        columns: ['title', 'notes'],
        rows: [
            { index: 0, name: 'a', title: 'A', notes: 'n0', __editable: ['title', 'notes'] },
            { index: 1, name: 'b', title: 'B', notes: 'n1', __editable: ['title'] },
            { index: 2, name: 'c', title: 'C', __editable: ['title'] },
        ],
    };

    function setup(result) {
        const lib = fakeGridLib();
        const onEdit = vi.fn(async (edits) => result || { saved: edits.map(({ index, label }) => ({ index, label })), skipped: [] });
        const onStatus = jest_fn();
        const view = createTableView({ gridEl: gridEl(), agGridLib: lib, onSelect: jest_fn(), onEdit, onStatus });
        view.setData(data, 0);
        return { lib, view, onEdit, onStatus };
    }

    it('saves one pasted value to every editable cell in the range', async () => {
        const { lib, view, onEdit, onStatus } = setup();
        view.setRange({ anchor: { row: 0, col: 1 }, focus: { row: 2, col: 2 } }); // title + notes of all 3 pages

        view.pasteText('NEW');
        await new Promise((r) => setTimeout(r));

        const edits = onEdit.mock.calls[0][0];
        expect(edits.map((e) => [e.index, e.label])).toEqual([[0, 'title'], [0, 'notes'], [1, 'title'], [2, 'title']]);
        expect(new Set(edits.map((e) => e.text))).toEqual(new Set(['NEW']));
        expect(lib.nodes.map((n) => n.data.title)).toEqual(['NEW', 'NEW', 'NEW']);
        expect(onStatus.calls.at(-1)[0]).toBe('Saved 4 cells \u00b7 skipped 2 that cannot be edited'); // notes of pages 1 and 2
    });

    it('does not save a cell that already holds the text', async () => {
        const { view, onEdit } = setup();
        view.setRange({ anchor: { row: 0, col: 1 }, focus: { row: 0, col: 1 } });

        view.pasteText('A');
        await new Promise((r) => setTimeout(r));

        expect(onEdit).not.toHaveBeenCalled();
    });

    it('leaves a cell as it was when it could not be saved', async () => {
        const { lib, view } = setup({ saved: [], skipped: [{ index: 0, label: 'title', reason: 'no' }] });
        view.setRange({ anchor: { row: 0, col: 1 }, focus: { row: 0, col: 1 } });

        view.pasteText('NEW');
        await new Promise((r) => setTimeout(r));

        expect(lib.nodes[0].data.title).toBe('A');
    });

    it('says why a cell was not saved', async () => {
        const { view, onStatus } = setup({ saved: [], skipped: [{ index: 0, label: 'title', reason: 'Latitude must be between −90 and 90' }] });
        view.setRange({ anchor: { row: 0, col: 1 }, focus: { row: 0, col: 1 } });

        view.pasteText('137.8');
        await new Promise((r) => setTimeout(r));

        expect(onStatus.calls.at(-1)[0]).toBe('Saved 0 cells \u00b7 1 not saved: Latitude must be between −90 and 90');
    });

    it('never writes to the file name column', async () => {
        const { onEdit, view } = setup();
        view.setRange({ anchor: { row: 0, col: 0 }, focus: { row: 0, col: 0 } });

        view.pasteText('NEW');
        await new Promise((r) => setTimeout(r));

        expect(onEdit).not.toHaveBeenCalled();
    });
});

describe('the table tab in a saved arrangement', () => {
    it('is saved and restored like a DAG tab, once per panel', () => {
        const panel = new Panel();
        panel.addTab(new Tab({ id: 't', nodeId: null, label: 'Table', kind: 'table' }));

        const saved = serializeArrangement({ bottom: panel }, 'bottom', (id) => id);
        expect(saved.panels.bottom.tabs).toEqual([{ kind: 'table' }]);

        const restored = new Panel();
        let n = 0;
        restorePanelTabs(restored, { active: 0, tabs: [{ kind: 'table' }, { kind: 'table' }] }, {
            makeId: () => 'id' + n++, instancesFor: () => [], labelFor: (g) => g,
        });
        expect(restored.tabs.map((t) => [t.kind, t.label])).toEqual([['table', 'Table']]);
    });
});

describe('typing into a cell', () => {
    const data = {
        columns: ['place:latitude'],
        parts: { 'place:latitude': { label: 'place', column: 'latitude', numeric: true } },
        rows: [{ index: 0, name: 'a', 'place:latitude': '137.8', __editable: ['place:latitude'],
            __problems: { 'place:latitude': 'Latitude must be between −90 and 90' } }],
    };

    function typed(result) {
        const lib = fakeGridLib();
        const onStatus = jest_fn();
        const onReload = jest_fn();
        const onEdit = vi.fn(async () => result);
        const view = createTableView({ gridEl: gridEl(), agGridLib: lib, onSelect: jest_fn(), onEdit, onStatus, onReload });
        view.setData(data, 0);
        const node = lib.nodes[0];
        return { lib, node, onStatus, onReload, change: (value) => lib.options.onCellValueChanged({
            newValue: value, oldValue: '137.8', colDef: { field: 'place:latitude' }, data: node.data, node,
        }) };
    }

    it('says why it was not saved, and puts the old value back', async () => {
        const { node, onStatus, onReload, change } = typed({ saved: [], skipped: [{ index: 0, label: 'place:latitude', reason: 'Latitude must be a number of degrees' }] });
        await change('37S');
        expect(onStatus.calls.at(-1)[0]).toBe('Not saved: Latitude must be a number of degrees');
        expect(node.data['place:latitude']).toBe('137.8');
        expect(onReload.calls).toHaveLength(0);
    });

    it('reads the table again once a value that was wrong is put right', async () => {
        const { onStatus, onReload, change } = typed({ saved: [{ index: 0, label: 'place:latitude' }], skipped: [] });
        await change('37.8');
        expect(onStatus.calls.at(-1)[0]).toBe('Saved 1 cell');
        expect(onReload.calls).toHaveLength(1);
    });
});
