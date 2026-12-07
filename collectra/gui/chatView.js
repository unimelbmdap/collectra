// The chat tab: a conversation with the assistant, which can check this
// pipeline's results and build or edit pipelines. The backend runs the
// conversation (collectra/gui/chat_api.py); the tab sends messages, polls for
// what has happened since, and asks "Apply?" before a pipeline is changed.
//
// chatItems, toolLabel, costText and pollDelay are pure; createChatSession
// holds the conversation's state without touching the page; createChatView
// draws it into a panel.
(function () {
    // What each tool does, in the words of the chat.
    const TOOL_LABELS = {
        describe_pipeline: 'Read about the pipeline',
        list_pages: 'List the pages',
        read_page: 'Read a page',
        view_image: 'Look at an image',
        find_values: 'Search the values',
        edit_value: 'Change a value',
        list_edits: 'Read the changes to a page',
        gui_status: 'See what the window shows',
        gui_show: 'Show something in the window',
        collectra_guide: 'Read the guide',
        list_tasks: 'List the tasks',
        describe_task: 'Read about a task',
        list_resource_types: 'List the helpers',
        describe_resource_type: 'Read about a helper',
        list_examples: 'List the recipes',
        read_example: 'Read a recipe',
        list_pipelines: 'List the pipelines',
        read_pipeline: 'Read a pipeline',
        validate_pipeline: 'Check a pipeline',
        draw_pipeline: 'Draw a pipeline',
        list_pipeline_edits: 'Read the changes to a pipeline',
        new_pipeline: 'Start a new pipeline',
        update_pipeline: 'Change the pipeline\'s details',
        add_task: 'Add a task',
        update_task: 'Change a task',
        rename_task: 'Rename a task',
        remove_task: 'Remove a task',
        add_resource: 'Add a helper',
        update_resource: 'Change a helper',
        rename_resource: 'Rename a helper',
        remove_resource: 'Remove a helper',
        set_value: 'Set a shared value',
        undo_edit: 'Undo the last change',
        estimate_try: 'Work out what a try costs',
        try_pipeline: 'Try the pipeline on a sample',
    };

    function toolLabel(name) {
        if (TOOL_LABELS[name]) return TOOL_LABELS[name];
        const words = String(name).replace(/_/g, ' ');
        return words.charAt(0).toUpperCase() + words.slice(1);
    }

    // The chat's rows, from the backend's events: a message from the
    // curator, a reply (its pieces joined), a row per tool call, an "Apply?"
    // per call that waits for the curator, errors and notes, and a restart
    // offer after the last change to this window's pipeline.
    function chatItems(events) {
        const items = [];
        const byId = new Map();
        let restart = false;
        for (const event of events || []) {
            const last = items[items.length - 1];
            if (event.type === 'user') {
                items.push({ kind: 'user', text: event.text });
            } else if (event.type === 'text') {
                if (last && last.kind === 'assistant') last.text += event.text;
                else items.push({ kind: 'assistant', text: event.text });
            } else if (event.type === 'tool') {
                if (byId.has(event.id)) continue; // an approved call, shown by its Apply?
                const row = { kind: 'tool', id: event.id, label: toolLabel(event.name), status: 'running', detail: '' };
                byId.set(event.id, row);
                items.push(row);
            } else if (event.type === 'approval') {
                const args = event.args || {};
                const row = { kind: 'approval', id: event.id, label: toolLabel(event.name), reason: args.reason || '', decided: null };
                byId.set(event.id, row);
                items.push(row);
            } else if (event.type === 'decided') {
                const row = byId.get(event.id);
                if (row) row.decided = event.approved;
            } else if (event.type === 'tool_result') {
                const row = byId.get(event.id);
                if (!row) continue;
                row.status = event.ok ? 'ok' : 'failed';
                if (row.kind === 'tool') row.detail = event.ok ? '' : event.text;
            } else if (event.type === 'changed') {
                if (event.what === 'pipeline') restart = true;
                continue;
            } else if (event.type === 'error') {
                items.push({ kind: 'error', text: event.message });
            } else if (event.type === 'stopped') {
                items.push({ kind: 'note', text: 'Stopped.' });
            }
        }
        if (restart) items.push({ kind: 'restart' });
        return items;
    }

    function dollars(cost) {
        return '$' + (cost < 0.1 ? cost.toPrecision(2) : cost.toFixed(2));
    }

    // The cost of the conversation so far, or its tokens when a provider
    // gives no price (a local model, or one pydantic-ai has no price for).
    function costText(usage) {
        if (!usage) return '';
        const tokens = (usage.input_tokens || 0) + (usage.output_tokens || 0);
        if (usage.cost === null || usage.cost === undefined) {
            return usage.unpriced ? tokens.toLocaleString('en') + ' tokens (cost not known)' : '';
        }
        return dollars(usage.cost) + (usage.unpriced ? ' + some not known' : '');
    }

    // How long to wait before polling again: often while an answer comes,
    // and not at all while idle or waiting for the curator.
    function pollDelay(state) {
        return state === 'running' ? 400 : null;
    }

    function failure(error) {
        return { success: false, error: (error && error.message) || String(error) };
    }

    async function ask(call) {
        try {
            return await call();
        } catch (error) {
            return failure(error);
        }
    }

    // The conversation as the tab knows it, without the page:
    // api is window.pywebview.api, selected() the id of the selected
    // artefact (or ''), and onUpdate(view) is called after every change.
    function createChatSession({ api, selected, onUpdate }) {
        let events = [];
        let since = 0;
        const state = { state: 'idle', usage: null, model: '', problem: '' };

        const view = () => ({ items: chatItems(events), ...state });
        const update = () => onUpdate(view());

        // Fetch what has happened; returns whether to poll again.
        async function poll() {
            const result = await ask(() => api.chat_poll(since));
            if (!result.success) {
                state.problem = result.error;
                update();
                return false;
            }
            events = events.concat(result.events);
            since = result.since;
            Object.assign(state, { state: result.state, usage: result.usage, model: result.model });
            update();
            return pollDelay(result.state) !== null;
        }

        async function send(text) {
            if (!text || !text.trim()) return false;
            const result = await ask(() => api.chat_send(text, selected() || ''));
            state.problem = result.success ? '' : result.error;
            if (result.success) state.state = 'running';
            update();
            return result.success;
        }

        async function decide(id, approved) {
            const result = await ask(() => api.chat_decide(id, approved));
            state.problem = result.success ? '' : result.error;
            if (result.success) state.state = 'running';
            update();
            return result.success;
        }

        async function stop() {
            await ask(() => api.chat_stop());
        }

        async function newChat() {
            await ask(() => api.chat_new());
            events = [];
            since = 0;
            state.problem = '';
            await poll();
        }

        async function setModel(model) {
            const result = await ask(() => api.chat_set_model(model));
            state.problem = result.success ? '' : result.error;
            if (result.success) state.model = result.model;
            update();
        }

        return { poll, send, decide, stop, newChat, setModel, view };
    }

    // --- the page ----------------------------------------------------------------

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    const STATUS_MARKS = { running: '…', ok: '✓', failed: '!' };

    function itemNode(item, actions) {
        if (item.kind === 'user' || item.kind === 'assistant') {
            return el('div', 'chat-message chat-' + item.kind, item.text);
        }
        if (item.kind === 'tool') {
            const row = el('div', 'chat-tool chat-tool-' + item.status);
            row.append(el('span', 'chat-tool-mark', STATUS_MARKS[item.status]), el('span', '', item.label));
            if (item.detail) row.append(el('span', 'chat-tool-detail', item.detail));
            return row;
        }
        if (item.kind === 'approval') {
            const box = el('div', 'chat-approval');
            box.append(el('div', 'chat-approval-what', item.label + (item.reason ? ': ' + item.reason : '')));
            if (item.decided === null) {
                const yes = el('button', 'chat-btn chat-btn-primary', 'Apply');
                const no = el('button', 'chat-btn', 'Don\'t');
                yes.type = no.type = 'button';
                yes.addEventListener('click', () => actions.decide(item.id, true));
                no.addEventListener('click', () => actions.decide(item.id, false));
                const row = el('div', 'chat-approval-buttons');
                row.append(el('span', '', 'Apply?'), yes, no);
                box.append(row);
            } else {
                const failed = item.status === 'failed';
                box.append(el('div', 'chat-approval-decided',
                    !item.decided ? 'Not applied.' : failed ? 'Applied, but it failed.' : 'Applied.'));
            }
            return box;
        }
        if (item.kind === 'restart') {
            const box = el('div', 'chat-restart');
            const button = el('button', 'chat-btn chat-btn-primary', 'Restart');
            button.type = 'button';
            button.addEventListener('click', () => actions.restart());
            box.append(el('span', '', 'The pipeline changed. Restart the window to use it.'), button);
            return box;
        }
        return el('div', 'chat-' + item.kind, item.text);
    }

    // Draw the chat into rootEl. selected() gives the selected artefact's id;
    // restart() restarts the window. Returns {refresh(), destroy()}.
    function createChatView({ rootEl, api, selected, restart }) {
        rootEl.replaceChildren();
        const header = el('div', 'chat-header');
        const model = el('input', 'chat-model');
        model.placeholder = 'provider:model';
        model.title = 'The model that answers, such as anthropic:claude-opus-5-5 or ollama:qwen2.5vl:7b';
        const cost = el('span', 'chat-cost');
        const fresh = el('button', 'chat-btn', 'New chat');
        fresh.type = 'button';
        header.append(model, cost, fresh);
        const log = el('div', 'chat-log');
        const problem = el('div', 'chat-problem');
        const form = el('div', 'chat-form');
        const input = el('textarea', 'chat-input');
        input.rows = 2;
        input.placeholder = 'Ask about these results, or what the pipeline should do…';
        const button = el('button', 'chat-btn chat-btn-primary', 'Send');
        button.type = 'button';
        form.append(input, button);
        rootEl.append(header, log, problem, form);

        let timer = null;
        let destroyed = false;
        let lastCount = -1;

        const session = createChatSession({ api, selected, onUpdate: draw });
        const actions = {
            decide: async (id, approved) => { await session.decide(id, approved); loop(); },
            restart,
        };

        function draw(view) {
            if (destroyed) return;
            const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
            log.replaceChildren(...view.items.map((item) => itemNode(item, actions)));
            if (atBottom || view.items.length !== lastCount) log.scrollTop = log.scrollHeight;
            lastCount = view.items.length;
            if (document.activeElement !== model) model.value = view.model || '';
            cost.textContent = costText(view.usage);
            problem.textContent = view.problem || '';
            const running = view.state === 'running';
            button.textContent = running ? 'Stop' : 'Send';
            input.disabled = view.state === 'waiting';
        }

        async function loop() {
            clearTimeout(timer);
            if (destroyed) return;
            if (await session.poll()) timer = setTimeout(loop, pollDelay('running'));
        }

        async function submit() {
            if (session.view().state === 'running') { await session.stop(); loop(); return; }
            if (await session.send(input.value)) { input.value = ''; loop(); }
        }

        button.addEventListener('click', submit);
        input.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); submit(); }
        });
        fresh.addEventListener('click', async () => { await session.newChat(); input.focus(); });
        model.addEventListener('change', async () => { await session.setModel(model.value); });

        loop();
        return {
            refresh: loop,
            destroy() { destroyed = true; clearTimeout(timer); rootEl.replaceChildren(); },
        };
    }

    const api = { chatItems, toolLabel, costText, pollDelay, createChatSession, createChatView };
    if (typeof module !== 'undefined') module.exports = api;
    else Object.assign(window, api);
})();
