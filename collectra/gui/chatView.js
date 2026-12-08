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

    // What the assistant is doing now, for the line under the conversation:
    // thinking (before a reply, or after a tool), writing, using a tool, or
    // waiting for the curator to apply an edit. null when idle.
    const THINKING = { kind: 'thinking', text: 'Thinking' };
    function chatActivity(events, state) {
        if (state === 'waiting') return { kind: 'waiting', text: 'Waiting for you to apply or not' };
        if (state !== 'running') return null;
        let last = null;
        for (let i = (events || []).length - 1; i >= 0; i--) {
            if (events[i].type !== 'usage' && events[i].type !== 'changed') { last = events[i]; break; }
        }
        if (last && last.type === 'text') return { kind: 'writing', text: 'Writing' };
        if (last && last.type === 'tool') return { kind: 'tool', text: toolLabel(last.name) };
        return THINKING;
    }

    // --- formatting a reply: a small, safe subset of Markdown ------------------------
    // Blocks: headings, paragraphs, lists and code; the page builds them as
    // elements with textContent, so a reply can never add HTML.

    const BULLET = /^\s*[-*•]\s+(.*)$/;
    const NUMBERED = /^\s*\d+[.)]\s+(.*)$/;
    const HEADING = /^(#{1,6})\s+(.*)$/;

    function markdownBlocks(text) {
        const blocks = [];
        const lines = String(text || '').split('\n');
        let paragraph = [];
        let list = null;
        const endParagraph = () => {
            if (paragraph.length) blocks.push({ type: 'paragraph', text: paragraph.join('\n') });
            paragraph = [];
        };
        const endList = () => { if (list) blocks.push(list); list = null; };
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            if (line.trim().startsWith('```')) {
                endParagraph(); endList();
                const code = [];
                for (i++; i < lines.length && !lines[i].trim().startsWith('```'); i++) code.push(lines[i]);
                blocks.push({ type: 'code', text: code.join('\n') });
                continue;
            }
            const heading = line.match(HEADING);
            const bullet = line.match(BULLET);
            const numbered = !bullet && line.match(NUMBERED);
            if (heading) {
                endParagraph(); endList();
                blocks.push({ type: 'heading', level: heading[1].length, text: heading[2] });
            } else if (bullet || numbered) {
                endParagraph();
                const ordered = Boolean(numbered);
                if (list && list.ordered !== ordered) endList();
                if (!list) list = { type: 'list', ordered, items: [] };
                list.items.push((bullet || numbered)[1]);
            } else if (!line.trim()) {
                endParagraph(); endList();
            } else {
                endList();
                paragraph.push(line);
            }
        }
        endParagraph(); endList();
        return blocks;
    }

    const INLINE = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\s][^*\n]*\*)/;

    function inlineParts(text) {
        return String(text).split(INLINE).filter(Boolean).map((piece) => {
            if (piece.startsWith('**') && piece.endsWith('**') && piece.length > 4) return { text: piece.slice(2, -2), bold: true };
            if (piece.startsWith('`') && piece.endsWith('`') && piece.length > 2) return { text: piece.slice(1, -1), code: true };
            if (INLINE.test(piece) && piece.startsWith('*')) return { text: piece.slice(1, -1), italic: true };
            return { text: piece };
        });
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
    // A message shows at once, with "Thinking", before the backend has it.
    function createChatSession({ api, selected, onUpdate }) {
        let events = [];
        let since = 0;
        let pending = null; // a message sent that the events do not have yet
        const state = { state: 'idle', usage: null, model: '', problem: '' };

        const view = () => {
            const items = chatItems(events);
            if (pending !== null) items.push({ kind: 'user', text: pending });
            const activity = pending !== null ? THINKING : chatActivity(events, state.state);
            return { items, activity, ...state };
        };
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
            if (result.events.some((event) => event.type === 'user')) pending = null;
            Object.assign(state, { state: result.state, usage: result.usage, model: result.model });
            update();
            return pollDelay(result.state) !== null;
        }

        async function send(text) {
            if (!text || !text.trim()) return false;
            pending = text;
            state.problem = '';
            update();
            const result = await ask(() => api.chat_send(text, selected() || ''));
            if (result.success) {
                state.state = 'running';
            } else {
                pending = null;
                state.problem = result.error;
            }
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
            pending = null;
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

    function svgIcon(path) {
        const ns = 'http://www.w3.org/2000/svg';
        const svg = document.createElementNS(ns, 'svg');
        svg.setAttribute('viewBox', '0 0 16 16');
        svg.setAttribute('width', '14');
        svg.setAttribute('height', '14');
        svg.setAttribute('aria-hidden', 'true');
        const shape = document.createElementNS(ns, 'path');
        shape.setAttribute('d', path);
        shape.setAttribute('fill', 'currentColor');
        svg.append(shape);
        return svg;
    }
    const SEND_ICON = 'M8 2.5l5 5-1.1 1.1-3.1-3.1V13.5H7.2V5.5L4.1 8.6 3 7.5z';
    const STOP_ICON = 'M4 4h8v8H4z';
    const NEW_ICON = 'M7.25 3h1.5v4.25H13v1.5H8.75V13h-1.5V8.75H3v-1.5h4.25z';

    function inlineNodes(text) {
        return inlineParts(text).map((part) => {
            if (part.bold) return el('strong', '', part.text);
            if (part.italic) return el('em', '', part.text);
            if (part.code) return el('code', '', part.text);
            return document.createTextNode(part.text);
        });
    }

    function markdownNode(text) {
        const box = el('div', 'chat-message chat-assistant');
        for (const block of markdownBlocks(text)) {
            if (block.type === 'code') {
                const pre = el('pre', 'chat-code');
                pre.append(el('code', '', block.text));
                box.append(pre);
            } else if (block.type === 'list') {
                const list = el(block.ordered ? 'ol' : 'ul');
                for (const item of block.items) {
                    const li = el('li');
                    li.append(...inlineNodes(item));
                    list.append(li);
                }
                box.append(list);
            } else {
                const node = el(block.type === 'heading' ? 'h4' : 'p');
                node.append(...inlineNodes(block.text));
                box.append(node);
            }
        }
        return box;
    }

    const STATUS_MARKS = { running: '', ok: '✓', failed: '!' };

    function itemNode(item, actions) {
        if (item.kind === 'user') return el('div', 'chat-message chat-user', item.text);
        if (item.kind === 'assistant') return markdownNode(item.text);
        if (item.kind === 'tool') {
            const row = el('div', 'chat-tool chat-tool-' + item.status);
            const mark = el('span', 'chat-tool-mark', STATUS_MARKS[item.status]);
            row.append(mark, el('span', 'chat-tool-label', item.label));
            if (item.detail) row.append(el('span', 'chat-tool-detail', item.detail));
            return row;
        }
        if (item.kind === 'approval') {
            const box = el('div', 'chat-approval' + (item.decided === null ? ' chat-approval-open' : ''));
            box.append(el('div', 'chat-approval-what', item.label));
            if (item.reason) box.append(el('div', 'chat-approval-reason', item.reason));
            if (item.decided === null) {
                const yes = el('button', 'chat-btn chat-btn-primary', 'Apply');
                const no = el('button', 'chat-btn', 'Don\'t apply');
                yes.type = no.type = 'button';
                yes.addEventListener('click', () => { yes.disabled = no.disabled = true; actions.decide(item.id, true); });
                no.addEventListener('click', () => { yes.disabled = no.disabled = true; actions.decide(item.id, false); });
                const row = el('div', 'chat-approval-buttons');
                row.append(yes, no);
                box.append(row);
            } else {
                const failed = item.status === 'failed';
                const said = !item.decided ? 'Not applied' : failed ? 'Applied, but it failed' : 'Applied';
                box.append(el('div', 'chat-approval-decided ' + (item.decided && !failed ? 'chat-yes' : 'chat-no'), said));
            }
            return box;
        }
        if (item.kind === 'restart') {
            const box = el('div', 'chat-restart');
            const button = el('button', 'chat-btn chat-btn-primary', 'Restart');
            button.type = 'button';
            button.addEventListener('click', () => actions.restart());
            box.append(el('span', '', 'The pipeline has changed. Restart the window to use it.'), button);
            return box;
        }
        return el('div', 'chat-' + item.kind, item.text);
    }

    function activityNode(activity) {
        const row = el('div', 'chat-activity chat-activity-' + activity.kind);
        const dots = el('span', 'chat-dots');
        dots.append(el('span'), el('span'), el('span'));
        row.append(dots, el('span', '', activity.text));
        return row;
    }

    const SUGGESTIONS = [
        'What does this pipeline do?',
        'Check the values on this page',
        'Start a new pipeline that reads the labels on my specimen photos',
    ];

    function welcomeNode(useSuggestion) {
        const box = el('div', 'chat-welcome');
        box.append(el('div', 'chat-welcome-title', 'Ask the assistant'),
            el('div', 'chat-welcome-text', 'It can check these results, and build or change pipelines. It asks before it changes a pipeline.'));
        for (const text of SUGGESTIONS) {
            const button = el('button', 'chat-suggestion', text);
            button.type = 'button';
            button.addEventListener('click', () => useSuggestion(text));
            box.append(button);
        }
        return box;
    }

    // Draw the chat into rootEl. selected() gives the selected artefact's id;
    // restart() restarts the window. Returns {refresh(), destroy()}.
    function createChatView({ rootEl, api, selected, restart }) {
        rootEl.replaceChildren();
        const header = el('div', 'chat-header');
        const model = el('input', 'chat-model');
        model.placeholder = 'provider:model';
        model.spellcheck = false;
        model.title = 'The model that answers, such as anthropic:claude-opus-5-5 or ollama:qwen2.5vl:7b. Press Enter to use it.';
        const cost = el('span', 'chat-cost');
        const fresh = el('button', 'chat-icon-btn');
        fresh.type = 'button';
        fresh.title = 'New chat';
        fresh.setAttribute('aria-label', 'New chat');
        fresh.append(svgIcon(NEW_ICON));
        header.append(model, cost, fresh);

        const log = el('div', 'chat-log');
        const problem = el('div', 'chat-problem');
        const composer = el('div', 'chat-composer');
        const input = el('textarea', 'chat-input');
        input.rows = 1;
        input.placeholder = 'Message the assistant…';
        const button = el('button', 'chat-send');
        button.type = 'button';
        composer.append(input, button);
        const hint = el('div', 'chat-hint', 'Enter to send, Shift+Enter for a new line');
        rootEl.append(header, log, problem, composer, hint);

        let timer = null;
        let destroyed = false;
        let lastCount = -1;
        let lastDrawn = '';
        let current = { state: 'idle' };

        const session = createChatSession({ api, selected, onUpdate: draw });
        const actions = {
            decide: async (id, approved) => { await session.decide(id, approved); loop(); },
            restart,
        };

        function fit() {
            input.style.height = 'auto';
            input.style.height = Math.min(input.scrollHeight, 160) + 'px';
        }

        function drawButton() {
            const running = current.state === 'running' || (current.activity && current.activity.kind === 'thinking');
            button.replaceChildren(svgIcon(running ? STOP_ICON : SEND_ICON));
            button.title = running ? 'Stop' : 'Send';
            button.setAttribute('aria-label', button.title);
            button.classList.toggle('chat-send-stop', running);
            button.disabled = !running && (!input.value.trim() || current.state === 'waiting');
        }

        function draw(view) {
            if (destroyed) return;
            current = view;
            // Redraw the conversation only when it changed, so animations
            // (the dots, a tool's spinner) run smoothly between polls.
            const drawn = JSON.stringify([view.items, view.activity]);
            if (drawn !== lastDrawn) {
                lastDrawn = drawn;
                const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
                const nodes = view.items.map((item) => itemNode(item, actions));
                if (view.activity) nodes.push(activityNode(view.activity));
                if (!nodes.length) {
                    nodes.push(welcomeNode((text) => { input.value = text; fit(); drawButton(); input.focus(); }));
                }
                log.replaceChildren(...nodes);
                if (nearBottom || view.items.length !== lastCount) log.scrollTop = log.scrollHeight;
                lastCount = view.items.length;
            }
            if (document.activeElement !== model) model.value = view.model || '';
            cost.textContent = costText(view.usage);
            cost.title = 'The cost of this conversation so far';
            problem.textContent = view.problem || '';
            input.disabled = view.state === 'waiting';
            input.placeholder = view.state === 'waiting' ? 'Apply the change above, or not, to go on' : 'Message the assistant…';
            drawButton();
        }

        async function loop() {
            clearTimeout(timer);
            if (destroyed) return;
            if (await session.poll()) timer = setTimeout(loop, pollDelay('running'));
        }

        async function submit() {
            if (button.classList.contains('chat-send-stop')) { await session.stop(); loop(); return; }
            const text = input.value;
            if (!text.trim()) return;
            input.value = '';
            fit();
            if (await session.send(text)) loop();
            else { input.value = text; fit(); drawButton(); }
        }

        button.addEventListener('click', submit);
        input.addEventListener('input', () => { fit(); drawButton(); });
        input.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); submit(); }
        });
        fresh.addEventListener('click', async () => { await session.newChat(); input.focus(); });
        model.addEventListener('change', async () => { await session.setModel(model.value); });
        model.addEventListener('keydown', (event) => { if (event.key === 'Enter') model.blur(); });

        loop();
        return {
            refresh: loop,
            destroy() { destroyed = true; clearTimeout(timer); rootEl.replaceChildren(); },
        };
    }

    const api = {
        chatItems, chatActivity, markdownBlocks, inlineParts, toolLabel, costText, pollDelay,
        createChatSession, createChatView,
    };
    if (typeof module !== 'undefined') module.exports = api;
    else Object.assign(window, api);
})();
