const fs = require('node:fs');
const {
    chatItems, toolLabel, costText, pollDelay, createChatSession, chatActivity, markdownBlocks, inlineParts,
    elapsedText, toolAbout, foundText, friendlyError, pageParts,
} = require('../collectra/gui/chatView.js');

const html = fs.readFileSync(require.resolve('../collectra/gui/index.html'), 'utf8');

describe('chatItems (what the chat shows, from the events)', () => {
    it('joins the pieces of a reply into one message', () => {
        expect(chatItems([
            { type: 'user', text: 'Hi', context: 'Page p1' },
            { type: 'text', text: 'Hello' },
            { type: 'text', text: ', curator.' },
        ])).toEqual([
            { kind: 'user', text: 'Hi' },
            { kind: 'assistant', text: 'Hello, curator.' },
        ]);
    });

    it('shows a tool call as one row that its result completes', () => {
        const items = chatItems([
            { type: 'text', text: 'Let me look.' },
            { type: 'tool', id: 'c0', name: 'read_page', kind: 'read', args: { page: '/p/p1.hespi' } },
            { type: 'tool_result', id: 'c0', ok: true, text: '{...}' },
            { type: 'tool', id: 'c1', name: 'broken', kind: 'read', args: {} },
            { type: 'tool_result', id: 'c1', ok: false, text: 'the label is missing' },
            { type: 'text', text: 'Done.' },
        ]);
        expect(items).toEqual([
            { kind: 'assistant', text: 'Let me look.' },
            {
                kind: 'tool', id: 'c0', label: 'Read a page', about: 'p1.hespi', status: 'ok', detail: '',
                count: null, args: { page: '/p/p1.hespi' }, result: '{...}',
            },
            {
                kind: 'tool', id: 'c1', label: 'Broken', about: '', status: 'failed', detail: 'the label is missing',
                count: null, args: {}, result: 'the label is missing',
            },
            { kind: 'assistant', text: 'Done.' },
        ]);
    });

    it('says how many a tool found', () => {
        const [row] = chatItems([
            { type: 'tool', id: 'c0', name: 'find_values', kind: 'read', args: { folder: '/x/test-gui', artefact: 'genus', pattern: 'Correa' } },
            { type: 'tool_result', id: 'c0', ok: true, text: '[...]', count: 2 },
        ]);
        expect(row).toMatchObject({ about: 'genus matching “Correa” in test-gui', count: 2 });
    });

    it('shows a tool still running as running', () => {
        expect(chatItems([{ type: 'tool', id: 'c0', name: 'try_pipeline', kind: 'run', args: {} }]))
            .toMatchObject([{ kind: 'tool', id: 'c0', label: 'Try the pipeline on a sample', status: 'running' }]);
    });

    it('stops the tools a turn left unfinished when it ends with an error or a stop', () => {
        const tool = (id) => ({ type: 'tool', id, name: 'find_values', kind: 'read', args: {} });
        const unfinished = (id) => ({ kind: 'tool', id, label: 'Search the values', status: 'unfinished' });
        expect(chatItems([tool('c0'), tool('c1'), { type: 'error', message: 'broke' }])).toMatchObject([
            unfinished('c0'), unfinished('c1'), { kind: 'error', message: 'broke' },
        ]);
        expect(chatItems([tool('c0'), { type: 'stopped' }])).toMatchObject([
            unfinished('c0'), { kind: 'note', text: 'Stopped.' },
        ]);
    });

    it('asks Apply? until the curator decides, then says what they decided', () => {
        const ask = { type: 'approval', id: 'c0', name: 'add_task', args: { name: 'reader', reason: 'read the date as well' } };
        expect(chatItems([ask])).toEqual([
            { kind: 'approval', id: 'c0', label: 'Add a task', reason: 'read the date as well', decided: null },
        ]);
        const [after] = chatItems([ask, { type: 'decided', id: 'c0', approved: false }]);
        expect(after.decided).toBe(false);
    });

    it('marks the tool row of an applied edit by its result', () => {
        const items = chatItems([
            { type: 'approval', id: 'c0', name: 'set_value', args: { reason: 'r' } },
            { type: 'decided', id: 'c0', approved: true },
            { type: 'tool_result', id: 'c0', ok: true, text: '{}' },
        ]);
        expect(items).toEqual([{ kind: 'approval', id: 'c0', label: 'Set a shared value', reason: 'r', decided: true, status: 'ok' }]);
    });

    it('offers a restart after a change to this pipeline', () => {
        const items = chatItems([{ type: 'changed', what: 'pipeline', folder: '/p' }]);
        expect(items).toEqual([{ kind: 'restart' }]);
    });

    it('offers one restart however many changes there were, after the last', () => {
        const items = chatItems([
            { type: 'changed', what: 'pipeline' }, { type: 'text', text: 'And…' }, { type: 'changed', what: 'pipeline' },
        ]);
        expect(items.filter((i) => i.kind === 'restart')).toHaveLength(1);
        expect(items[items.length - 1]).toEqual({ kind: 'restart' });
    });

    it('shows errors in plain words and stops, and leaves out the usage', () => {
        expect(chatItems([
            { type: 'error', message: 'no API key' },
            { type: 'stopped' },
            { type: 'usage', input_tokens: 1, output_tokens: 1, cost: null },
        ])).toEqual([
            { kind: 'error', message: 'no API key', ...friendlyError('no API key') },
            { kind: 'note', text: 'Stopped.' },
        ]);
    });
});

describe('friendlyError (what went wrong, and what to do)', () => {
    it('says when the API key is missing or wrong', () => {
        for (const message of ['no API key', 'status_code: 401, Unauthorized', 'authentication_error']) {
            expect(friendlyError(message)).toMatchObject({ text: expect.stringMatching(/API key/), retry: true });
        }
    });

    it('says when the model is busy', () => {
        for (const message of ['status_code: 529, overloaded_error', '429 Too Many Requests', 'rate limit reached']) {
            expect(friendlyError(message)).toMatchObject({ text: 'The model is busy right now.', retry: true });
        }
    });

    it('says when the model cannot be reached', () => {
        expect(friendlyError('Connection error.').text).toBe('Could not reach the model.');
        expect(friendlyError('Request timed out').text).toBe('Could not reach the model.');
    });

    it('says to start again when the conversation is too long, as trying again would not help', () => {
        expect(friendlyError('prompt is too long: 210000 tokens > 200000 maximum'))
            .toMatchObject({ text: 'The conversation is too long for the model.', hint: 'Start a new chat.', retry: false });
    });

    it('says something went wrong otherwise', () => {
        expect(friendlyError("'NoneType' object has no attribute 'label'"))
            .toEqual({ text: 'Something went wrong.', hint: 'Try again, or start a new chat.', retry: true });
    });
});

describe('toolAbout (what a tool was asked)', () => {
    it('says a search in words', () => {
        expect(toolAbout('find_values', { folder: '/a/test-gui', artefact: 'genus', pattern: 'Correa' }))
            .toBe('genus matching “Correa” in test-gui');
        expect(toolAbout('find_values', { folder: '/a/test-gui/', artefact: 'genus' })).toBe('genus in test-gui');
    });

    it('names the page, not its whole path', () => {
        expect(toolAbout('read_page', { page: '/a/b/p1.hespi' })).toBe('p1.hespi');
        expect(toolAbout('view_image', { page: '/a/p1.hespi', artefact: 'label' })).toBe('label on p1.hespi');
        expect(toolAbout('edit_value', { page: '/a/p1.hespi', artefact: 'genus', value: 'Correa', reason: 'r' }))
            .toBe('genus on p1.hespi → “Correa”');
    });

    it('makes do with the short values of a tool it does not know', () => {
        expect(toolAbout('filter_evaluation', {
            file: '/a/boxes.csv', outcome: 'false negative', label: '', limit: 50, reason: 'long words', classes: ['a'],
        })).toBe('boxes.csv · false negative · 50');
        expect(toolAbout('describe_pipeline', {})).toBe('');
    });

    it('cuts a long value short', () => {
        expect(toolAbout('mystery', { text: 'x'.repeat(100) })).toBe('x'.repeat(39) + '…');
    });
});

describe('foundText', () => {
    it('says how many were found', () => {
        expect(foundText(2)).toBe('2 found');
        expect(foundText(0)).toBe('nothing found');
        expect(foundText(null)).toBe('');
    });
});

describe('elapsedText (how long the assistant has been at it)', () => {
    it('counts seconds, then minutes', () => {
        expect(elapsedText(0)).toBe('0s');
        expect(elapsedText(14.7)).toBe('14s');
        expect(elapsedText(65)).toBe('1m 05s');
    });
});

describe('pageParts (page names in a reply, to open them)', () => {
    it('finds the names and paths of pages', () => {
        expect(pageParts('See MELUD1_x.hespi and /a/b/c-2.hespi, not notes.txt.', 'hespi')).toEqual([
            { text: 'See ' }, { page: 'MELUD1_x.hespi' }, { text: ' and ' }, { page: '/a/b/c-2.hespi' },
            { text: ', not notes.txt.' },
        ]);
    });

    it('leaves the text alone without an extension or a page', () => {
        expect(pageParts('a.hespi', '')).toEqual([{ text: 'a.hespi' }]);
        expect(pageParts('a.hespian', 'hespi')).toEqual([{ text: 'a.hespian' }]);
    });
});

describe('chatActivity (what the assistant is doing now)', () => {
    it('is thinking after a message, before any reply', () => {
        expect(chatActivity([{ type: 'user', text: 'Hi' }], 'running')).toEqual({ kind: 'thinking', text: 'Thinking' });
    });

    it('is writing while a reply comes in', () => {
        expect(chatActivity([{ type: 'user' }, { type: 'text', text: 'Hel' }], 'running'))
            .toEqual({ kind: 'writing', text: 'Writing' });
    });

    it('says which tool it is using', () => {
        const events = [{ type: 'user' }, { type: 'tool', id: 'c0', name: 'read_page', args: {} }];
        expect(chatActivity(events, 'running')).toEqual({ kind: 'tool', text: 'Read a page' });
    });

    it('is thinking again once a tool has answered or an edit is decided', () => {
        for (const last of [{ type: 'tool_result', id: 'c0', ok: true }, { type: 'decided', id: 'c0', approved: true }]) {
            expect(chatActivity([{ type: 'user' }, last], 'running').kind).toBe('thinking');
        }
    });

    it('waits for the curator to apply an edit', () => {
        expect(chatActivity([{ type: 'approval', id: 'c0', name: 'add_task', args: {} }], 'waiting'))
            .toEqual({ kind: 'waiting', text: 'Waiting for you to apply or not' });
    });

    it('is nothing when idle', () => {
        expect(chatActivity([{ type: 'user' }, { type: 'text', text: 'Hi.' }], 'idle')).toBe(null);
    });
});

describe('markdownBlocks (a reply, formatted)', () => {
    it('makes paragraphs, headings, lists and code', () => {
        const text = '## Plan\n\nI will:\n\n- find the labels\n- read them\n\n1. first\n2. second\n\n```yaml\nllm: x\n```\nDone.';
        expect(markdownBlocks(text).map((b) => b.type)).toEqual(['heading', 'paragraph', 'list', 'list', 'code', 'paragraph']);
        const [heading, , bullets, numbers, code] = markdownBlocks(text);
        expect(heading).toMatchObject({ level: 2, text: 'Plan' });
        expect(bullets).toEqual({ type: 'list', ordered: false, items: ['find the labels', 'read them'] });
        expect(numbers.ordered).toBe(true);
        expect(code).toEqual({ type: 'code', text: 'llm: x' });
    });

    it('keeps the lines of a paragraph together', () => {
        expect(markdownBlocks('one\ntwo')).toEqual([{ type: 'paragraph', text: 'one\ntwo' }]);
    });

    it('makes a table, with its columns lined up as the separator says', () => {
        const text = 'Found:\n\n| Page | Genus | Count |\n|:-----|-------|------:|\n| a.hespi | **Correa** | 2 |\n| b.hespi | Acacia |\n\nDone.';
        expect(markdownBlocks(text)).toEqual([
            { type: 'paragraph', text: 'Found:' },
            {
                type: 'table',
                header: ['Page', 'Genus', 'Count'],
                align: ['left', '', 'right'],
                rows: [['a.hespi', '**Correa**', '2'], ['b.hespi', 'Acacia', '']],
            },
            { type: 'paragraph', text: 'Done.' },
        ]);
    });

    it('makes a table without the outer pipes, and keeps an escaped pipe in a cell', () => {
        expect(markdownBlocks('a | b\n:-: | ---\nx \\| y | z')).toEqual([
            { type: 'table', header: ['a', 'b'], align: ['center', ''], rows: [['x | y', 'z']] },
        ]);
    });

    it('leaves a line with a pipe alone when no separator follows', () => {
        expect(markdownBlocks('a | b\nmore')).toEqual([{ type: 'paragraph', text: 'a | b\nmore' }]);
    });

    it('shows a code block that is still coming', () => {
        expect(markdownBlocks('```\nllm:')).toEqual([{ type: 'code', text: 'llm:' }]);
    });
});

describe('inlineParts', () => {
    it('finds bold, italic and code', () => {
        expect(inlineParts('a **bold** and *it* and `code`')).toEqual([
            { text: 'a ' }, { text: 'bold', bold: true }, { text: ' and ' },
            { text: 'it', italic: true }, { text: ' and ' }, { text: 'code', code: true },
        ]);
    });

    it('leaves plain text alone', () => {
        expect(inlineParts('2 * 3 = 6')).toEqual([{ text: '2 * 3 = 6' }]);
    });
});

describe('toolLabel', () => {
    it('says what a tool does in plain words', () => {
        expect(toolLabel('view_image')).toBe('Look at an image');
        expect(toolLabel('edit_value')).toBe('Change a value');
    });

    it('makes do with the name of a tool it does not know', () => {
        expect(toolLabel('count_the_labels')).toBe('Count the labels');
    });
});

describe('costText', () => {
    it('says the cost so far', () => {
        expect(costText({ cost: 0.0123, unpriced: 0, input_tokens: 10, output_tokens: 5 })).toBe('$0.012');
        expect(costText({ cost: 1.5, unpriced: 0, input_tokens: 10, output_tokens: 5 })).toBe('$1.50');
    });

    it('says when the cost of some answers is not known', () => {
        expect(costText({ cost: null, unpriced: 2, input_tokens: 1200, output_tokens: 300 }))
            .toBe('1,500 tokens (cost not known)');
        expect(costText({ cost: 0.5, unpriced: 1, input_tokens: 1, output_tokens: 1 })).toBe('$0.50 + some not known');
    });

    it('is blank before anything was asked', () => {
        expect(costText({ cost: null, unpriced: 0, input_tokens: 0, output_tokens: 0 })).toBe('');
        expect(costText(undefined)).toBe('');
    });
});

describe('pollDelay', () => {
    it('polls often while answering, and not at all otherwise', () => {
        expect(pollDelay('running')).toBe(400);
        expect(pollDelay('waiting')).toBe(null);
        expect(pollDelay('idle')).toBe(null);
    });
});

// A stand-in for window.pywebview.api.
function fakeApi(turns) {
    const events = [];
    let state = 'idle';
    const api = {
        calls: [],
        async chat_poll(since) {
            api.calls.push(['poll', since]);
            if (state === 'running' && turns.length) {
                events.push(...turns.shift());
                state = turns.length && turns[0] === 'wait' ? (turns.shift(), 'waiting') : 'idle';
            }
            return { success: true, events: events.slice(since), since: events.length, state, model: 'm', ext: 'hespi', usage: { cost: null, unpriced: 0, input_tokens: 0, output_tokens: 0 } };
        },
        async chat_send(text, nodeId) {
            api.calls.push(['send', text, nodeId]);
            if (state !== 'idle') return { success: false, error: 'still answering' };
            events.push({ type: 'user', text, context: '' });
            state = 'running';
            return { success: true };
        },
        async chat_decide(id, approved) {
            api.calls.push(['decide', id, approved]);
            events.push({ type: 'decided', id, approved });
            state = 'running';
            return { success: true };
        },
        async chat_stop() { api.calls.push(['stop']); return { success: true }; },
        async chat_show_page(page) {
            api.calls.push(['show', page]);
            return page === 'gone.hespi' ? { success: false, error: 'gone.hespi is not in the window\'s list of pages' } : { success: true };
        },
        async chat_new() { api.calls.push(['new']); events.length = 0; return { success: true }; },
        async chat_set_model(model) {
            api.calls.push(['model', model]);
            return model === 'bad' ? { success: false, error: 'Cannot tell which provider' } : { success: true, model };
        },
    };
    return api;
}

describe('createChatSession (the chat tab without its page)', () => {
    const run = async (session) => { while (await session.poll()) { /* until it stops */ } };

    it('sends a message with the selected artefact, and polls until the answer is in', async () => {
        const api = fakeApi([[{ type: 'text', text: 'Hello.' }]]);
        const shown = [];
        const session = createChatSession({ api, selected: () => 'size-1', onUpdate: (view) => shown.push(view) });
        await session.send('Hi');
        await run(session);
        expect(api.calls[0]).toEqual(['send', 'Hi', 'size-1']);
        const last = shown[shown.length - 1];
        expect(last.items.map((i) => i.kind)).toEqual(['user', 'assistant']);
        expect(last.state).toBe('idle');
    });

    it('asks only for the events it has not got', async () => {
        const api = fakeApi([[{ type: 'text', text: 'One.' }], [{ type: 'text', text: 'Two.' }]]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.send('a');
        await run(session);
        await session.send('b');
        await run(session);
        const polls = api.calls.filter((c) => c[0] === 'poll').map((c) => c[1]);
        expect(polls[polls.length - 1]).toBeGreaterThan(0);
        expect(session.view().items.map((i) => i.text)).toEqual(['a', 'One.', 'b', 'Two.']);
    });

    it('stops polling while waiting for Apply?, and goes on once decided', async () => {
        const api = fakeApi([
            [{ type: 'approval', id: 'c0', name: 'add_task', args: { reason: 'r' } }], 'wait',
            [{ type: 'text', text: 'Added.' }],
        ]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.send('Add it');
        await run(session);
        expect(session.view().state).toBe('waiting');
        await session.decide('c0', true);
        await run(session);
        expect(session.view().items.map((i) => i.kind)).toEqual(['user', 'approval', 'assistant']);
    });

    it('shows the message and that it is thinking at once, before the backend answers', async () => {
        const api = fakeApi([]);
        const shown = [];
        let answer;
        api.chat_send = () => new Promise((resolve) => { answer = resolve; });
        const session = createChatSession({ api, selected: () => '', onUpdate: (view) => shown.push(view) });
        const sending = session.send('Hi');
        const first = shown[shown.length - 1];
        expect(first.items).toEqual([{ kind: 'user', text: 'Hi' }]);
        expect(first.activity).toEqual({ kind: 'thinking', text: 'Thinking' });
        answer({ success: false, error: 'still answering' });
        await sending;
        expect(session.view().items).toEqual([]);
    });

    it('does not send a blank message', async () => {
        const api = fakeApi([]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        expect(await session.send('   ')).toBe(false);
        expect(api.calls).toEqual([]);
    });

    it('shows why a message was not sent', async () => {
        const api = fakeApi([]);
        api.chat_send = async () => ({ success: false, error: 'still answering' });
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        expect(await session.send('Hi')).toBe(false);
        expect(session.view().problem).toBe('still answering');
    });

    it('starts a new conversation from nothing', async () => {
        const api = fakeApi([[{ type: 'text', text: 'One.' }]]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.send('a');
        await run(session);
        await session.newChat();
        expect(session.view().items).toEqual([]);
        expect(api.calls.filter((c) => c[0] === 'poll').pop()).toEqual(['poll', 0]);
    });

    it('changes the model, or says why it cannot', async () => {
        const api = fakeApi([]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.setModel('openai:gpt-5');
        expect(session.view().model).toBe('openai:gpt-5');
        await session.setModel('bad');
        expect(session.view().problem).toMatch('provider');
        expect(session.view().model).toBe('openai:gpt-5');
    });

    it('times the turn from when it was sent until it ends', async () => {
        const api = fakeApi([[{ type: 'text', text: 'Hello.' }]]);
        let clock = 1000;
        const session = createChatSession({ api, selected: () => '', onUpdate() {}, now: () => clock });
        await session.send('Hi');
        expect(session.view().started).toBe(1000);
        clock = 5000;
        await run(session);
        expect(session.view().started).toBe(null);
    });

    it('times a turn that was already running when the tab opened', async () => {
        const api = fakeApi([]);
        await api.chat_send('Hi');
        const session = createChatSession({ api, selected: () => '', onUpdate() {}, now: () => 7 });
        await session.poll();
        expect(session.view().started).toBe(7);
    });

    it('tries the last message again after an error', async () => {
        const api = fakeApi([[{ type: 'error', message: 'overloaded' }], [{ type: 'text', text: 'Hello.' }]]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.send('Hi');
        await run(session);
        expect(session.view().canRetry).toBe(true);
        expect(await session.retry()).toBe(true);
        await run(session);
        expect(api.calls.filter((c) => c[0] === 'send').map((c) => c[1])).toEqual(['Hi', 'Hi']);
        expect(session.view().canRetry).toBe(false);
    });

    it('offers no retry when trying again would not help', async () => {
        const api = fakeApi([[{ type: 'error', message: 'prompt is too long' }]]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.send('Hi');
        await run(session);
        expect(session.view().canRetry).toBe(false);
        expect(await session.retry()).toBe(false);
    });

    it('knows the pipeline\'s extension, to find pages in a reply', async () => {
        const api = fakeApi([]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.poll();
        expect(session.view().ext).toBe('hespi');
    });

    it('opens a page named in the chat, or says why it cannot', async () => {
        const api = fakeApi([]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.showPage('a.hespi');
        expect(api.calls).toContainEqual(['show', 'a.hespi']);
        expect(session.view().problem).toBe('');
        await session.showPage('gone.hespi');
        expect(session.view().problem).toMatch('not in');
    });

    it('stops a turn', async () => {
        const api = fakeApi([]);
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        await session.stop();
        expect(api.calls[0]).toEqual(['stop']);
    });

    it('keeps going when a poll fails', async () => {
        const api = fakeApi([]);
        api.chat_poll = async () => { throw new Error('gone'); };
        const session = createChatSession({ api, selected: () => '', onUpdate() {} });
        expect(await session.poll()).toBe(false);
        expect(session.view().problem).toBe('gone');
    });
});

describe('the chat tab in the page', () => {
    it('loads the chat view and has a toolbar button for it', () => {
        // A round send button: the window's own button padding would stretch it.
        expect(html).toMatch(/\.chat-send \{[^}]*padding: 0;[^}]*box-sizing: border-box;/);
        expect(html).toMatch(/\.chat-tool-unfinished/);
        // Stop is a labelled button while the assistant works.
        expect(html).toMatch(/\.chat-send-stop \{[^}]*width: auto;/);
        expect(html).toMatch(/\.chat-page-link/);
        expect(html).toMatch(/\.chat-error-hint/);
        expect(html).toMatch(/\.chat-table/);
        expect(html).toContain('<script src="chatView.js"></script>');
        expect(html).toMatch(/id="chatToolbarBtn"[^>]*onclick="openChatTab\(\)"/);
    });

    it('opens, draws and closes the chat like the table', () => {
        expect(html).toContain('openChatKindTab()');
        expect(html).toMatch(/kind === 'chat'\) this\.destroyChatTab\(\)/);
        expect(html).toContain('renderChatTab()');
    });

    it('sends the selected artefact and restarts the window when asked', () => {
        expect(html).toContain('selected: () => chatSelectedNode()');
        expect(html).toContain('restart_gui()');
    });
});
