const fs = require('node:fs');
const html = fs.readFileSync(require.resolve('../collectra/gui/index.html'), 'utf8');
const {assistantSteps, followAssistant} = require('../collectra/gui/assistantLink.js');

describe('assistantSteps', () => {
    it('does nothing without requests', () => {
        expect(assistantSteps(undefined)).toEqual([]);
        expect(assistantSteps([])).toEqual([]);
    });

    it('opens a page, then selects the artefact asked for', () => {
        expect(assistantSteps([{action: 'open', index: 3, label: 'genus'}])).toEqual([
            {do: 'open', index: 3},
            {do: 'select', label: 'genus'},
        ]);
    });

    it('opens a page without selecting when no artefact was asked for', () => {
        expect(assistantSteps([{action: 'open', index: 3}])).toEqual([{do: 'open', index: 3}]);
    });

    it('follows only the latest page asked for', () => {
        const steps = assistantSteps([{action: 'open', index: 1}, {action: 'open', index: 2}]);
        expect(steps).toEqual([{do: 'open', index: 2}]);
    });

    it('reloads the open page once however many edits there were, before opening another', () => {
        const steps = assistantSteps([
            {action: 'reload'}, {action: 'open', index: 4}, {action: 'reload'},
        ]);
        expect(steps).toEqual([{do: 'reload'}, {do: 'open', index: 4}]);
    });

    it('refreshes the tables once, last', () => {
        const steps = assistantSteps([{action: 'refresh'}, {action: 'reload'}, {action: 'refresh'}]);
        expect(steps).toEqual([{do: 'reload'}, {do: 'refresh'}]);
    });

    it('ignores requests it does not know', () => {
        expect(assistantSteps([{action: 'dance'}])).toEqual([]);
    });
});

describe('followAssistant', () => {
    function recorder() {
        const done = [];
        return {
            done,
            actions: {
                reload: async () => done.push('reload'),
                open: async (index) => done.push(`open ${index}`),
                select: async (label) => done.push(`select ${label}`),
                refresh: () => done.push('refresh'),
            },
        };
    }

    it('runs the steps in order, waiting for each', async () => {
        const {done, actions} = recorder();
        await followAssistant(
            [{action: 'refresh'}, {action: 'open', index: 2, label: 'age'}, {action: 'reload'}],
            actions,
        );
        expect(done).toEqual(['reload', 'open 2', 'select age', 'refresh']);
    });
});

describe('the page', () => {
    it('loads the assistant script', () => {
        expect(html).toContain('<script src="assistantLink.js"></script>');
    });

    it('checks for the assistant\'s requests once the API is ready', () => {
        const ready = html.slice(html.indexOf("window.addEventListener('pywebviewready'"));
        expect(ready).toContain('setInterval(pollAssistant, ASSISTANT_POLL_MS)');
    });

    it('takes the requests and follows them with the page\'s own functions', () => {
        const from = html.indexOf('async function pollAssistant(');
        const poll = html.slice(from, html.indexOf('\n        }\n', from));
        expect(poll).toContain('window.pywebview.api.take_assistant_requests()');
        expect(poll).toContain('followAssistant(requests');
        expect(poll).toContain('folderLoading');
        for (const action of ['reloadOpenPage', 'loadCollectraFolder', 'selectNode', 'refreshTables']) {
            expect(poll).toContain(action);
        }
    });
});
