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

    // --- saying what a tool was asked, and found -----------------------------------

    const ABOUT_LENGTH = 40;
    function clip(text) {
        text = String(text);
        return text.length <= ABOUT_LENGTH ? text : text.slice(0, ABOUT_LENGTH - 1) + '…';
    }
    // The last part of a path: a page's or a folder's name.
    function baseName(value) {
        const text = String(value);
        if (!/[\/\\]/.test(text)) return text;
        return text.split(/[\/\\]/).filter(Boolean).pop() || text;
    }
    const quoted = (text) => '“' + clip(text) + '”';

    // What a tool was asked, in a few words: "genus matching “Correa” in test-gui".
    function toolAbout(name, args) {
        const a = args || {};
        const on = () => [a.artefact, a.page && 'on ' + baseName(a.page)].filter(Boolean).join(' ');
        switch (name) {
            case 'find_values':
                return [a.artefact, a.pattern && 'matching ' + quoted(a.pattern), a.folder && 'in ' + baseName(a.folder)]
                    .filter(Boolean).join(' ');
            case 'read_page': case 'list_edits': case 'gui_show':
                return a.page ? clip(baseName(a.page)) : '';
            case 'list_pages':
                return a.folder ? clip(baseName(a.folder)) : '';
            case 'view_image':
                return on();
            case 'edit_value':
                return on() + (a.value !== undefined ? ' → ' + quoted(a.value) : '');
            default:
                return Object.entries(a)
                    .filter(([key, value]) => key !== 'reason'
                        && (typeof value === 'string' || typeof value === 'number') && value !== '')
                    .map(([, value]) => clip(baseName(value)))
                    .join(' · ');
        }
    }

    function foundText(count) {
        if (count === null || count === undefined) return '';
        return count === 0 ? 'nothing found' : count + ' found';
    }

    // How long the assistant has been at it: "14s", "1m 05s".
    function elapsedText(seconds) {
        const whole = Math.floor(seconds);
        if (whole < 60) return whole + 's';
        return Math.floor(whole / 60) + 'm ' + String(whole % 60).padStart(2, '0') + 's';
    }

    // An error from the model or a tool, in plain words, with what to do.
    const ERRORS = [
        [/api[_ ]?key|\b401\b|unauthori[sz]ed|authentication/i,
            { text: 'The model would not answer: its API key is missing or wrong.', hint: 'Set the API key, then try again.', retry: true }],
        [/\b429\b|\b529\b|rate.?limit|overloaded|too many requests/i,
            { text: 'The model is busy right now.', hint: 'Wait a moment, then try again.', retry: true }],
        [/too long|context (length|window)|maximum context/i,
            { text: 'The conversation is too long for the model.', hint: 'Start a new chat.', retry: false }],
        [/connect|network|timed? ?out|getaddrinfo|unreachable/i,
            { text: 'Could not reach the model.', hint: 'Check the internet connection, then try again.', retry: true }],
    ];
    function friendlyError(message) {
        for (const [pattern, said] of ERRORS) {
            if (pattern.test(String(message))) return { ...said };
        }
        return { text: 'Something went wrong.', hint: 'Try again, or start a new chat.', retry: true };
    }

    // A reply's text, with the names (or paths) of pages picked out to open them.
    function pageParts(text, ext) {
        text = String(text);
        if (!ext) return [{ text }];
        const escaped = ext.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const pattern = new RegExp('((?:~?/)?(?:[\\w.~-]+/)*[\\w.-]+\\.' + escaped + ')(?![\\w-])', 'g');
        const parts = [];
        let at = 0;
        for (const match of text.matchAll(pattern)) {
            if (match.index > at) parts.push({ text: text.slice(at, match.index) });
            parts.push({ page: match[1] });
            at = match.index + match[0].length;
        }
        if (at < text.length) parts.push({ text: text.slice(at) });
        return parts.length ? parts : [{ text }];
    }

    // The chat's rows, from the backend's events: a message from the
    // curator, a reply (its pieces joined), a row per tool call, an "Apply?"
    // per call that waits for the curator, errors and notes, and a restart
    // offer after the last change to this window's pipeline.
    // A turn that ended (with an error, or stopped) left its running tools unfinished.
    function endTurn(items) {
        for (const item of items) {
            if (item.kind === 'tool' && item.status === 'running') item.status = 'unfinished';
        }
    }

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
                const row = {
                    kind: 'tool', id: event.id, label: toolLabel(event.name), about: toolAbout(event.name, event.args),
                    status: 'running', detail: '', count: null, args: event.args || {}, result: '',
                };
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
                if (row.kind === 'tool') {
                    row.detail = event.ok ? '' : event.text;
                    row.result = event.text || '';
                    row.count = event.count ?? null;
                }
            } else if (event.type === 'changed') {
                if (event.what === 'pipeline') restart = true;
                continue;
            } else if (event.type === 'error') {
                endTurn(items);
                items.push({ kind: 'error', message: event.message, ...friendlyError(event.message) });
            } else if (event.type === 'stopped') {
                endTurn(items);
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
    const TABLE_SEPARATOR = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

    // A table row's cells: the outer pipes left off, and "\|" kept as a pipe.
    function tableCells(line) {
        let text = line.trim();
        if (text.startsWith('|')) text = text.slice(1);
        if (text.endsWith('|') && !text.endsWith('\\|')) text = text.slice(0, -1);
        return text.split(/(?<!\\)\|/).map((cell) => cell.trim().replace(/\\\|/g, '|'));
    }

    function columnAlign(cell) {
        const left = cell.startsWith(':');
        const right = cell.endsWith(':');
        return left && right ? 'center' : right ? 'right' : left ? 'left' : '';
    }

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
            if (line.includes('|') && i + 1 < lines.length && lines[i + 1].includes('-')
                && TABLE_SEPARATOR.test(lines[i + 1])) {
                endParagraph(); endList();
                const header = tableCells(line);
                const fit = (cells) => header.map((_, column) => cells[column] ?? '');
                const align = fit(tableCells(lines[i + 1]).map(columnAlign));
                const rows = [];
                for (i += 2; i < lines.length && lines[i].includes('|') && lines[i].trim(); i++) {
                    rows.push(fit(tableCells(lines[i])));
                }
                i--;
                blocks.push({ type: 'table', header, align, rows });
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
    // now() gives the time in milliseconds, to time a turn.
    function createChatSession({ api, selected, onUpdate, now = Date.now }) {
        let events = [];
        let since = 0;
        let pending = null; // a message sent that the events do not have yet
        const state = { state: 'idle', usage: null, model: '', ext: '', problem: '', started: null };

        // The last message, to try again when the turn ended in an error that may pass.
        const retryable = (items) => {
            const last = items[items.length - 1];
            return state.state === 'idle' && pending === null && Boolean(last && last.kind === 'error' && last.retry);
        };
        const lastMessage = () => {
            for (let i = events.length - 1; i >= 0; i--) if (events[i].type === 'user') return events[i].text;
            return null;
        };
        const view = () => {
            const items = chatItems(events);
            const canRetry = retryable(items);
            if (pending !== null) items.push({ kind: 'user', text: pending });
            const activity = pending !== null ? THINKING : chatActivity(events, state.state);
            return { items, activity, canRetry, ...state };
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
            Object.assign(state, { state: result.state, usage: result.usage, model: result.model, ext: result.ext || '' });
            if (state.state !== 'running') state.started = null;
            else if (state.started === null) state.started = now();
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
                state.started = now();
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
            if (result.success) Object.assign(state, { state: 'running', started: now() });
            update();
            return result.success;
        }

        async function retry() {
            if (!retryable(chatItems(events))) return false;
            return send(lastMessage());
        }

        async function showPage(page) {
            const result = await ask(() => api.chat_show_page(page));
            state.problem = result.success ? '' : result.error;
            update();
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

        return { poll, send, decide, retry, showPage, stop, newChat, setModel, view };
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

    // A page's name, as a link that opens it in the window.
    function withPages(text, links) {
        return pageParts(text, links.ext).map((part) => {
            if (!part.page) return document.createTextNode(part.text);
            const link = el('a', 'chat-page-link', part.page);
            link.href = '#';
            link.title = 'Open this page';
            link.addEventListener('click', (event) => { event.preventDefault(); links.showPage(part.page); });
            return link;
        });
    }

    function inlineNodes(text, links) {
        return inlineParts(text).map((part) => {
            const tag = part.bold ? 'strong' : part.italic ? 'em' : part.code ? 'code' : null;
            if (!tag) {
                const span = document.createDocumentFragment();
                span.append(...withPages(part.text, links));
                return span;
            }
            const node = el(tag);
            node.append(...withPages(part.text, links));
            return node;
        });
    }

    function markdownNode(text, links) {
        const box = el('div', 'chat-message chat-assistant');
        for (const block of markdownBlocks(text)) {
            if (block.type === 'code') {
                const pre = el('pre', 'chat-code');
                pre.append(el('code', '', block.text));
                box.append(pre);
            } else if (block.type === 'table') {
                // In a box of its own, so a wide table scrolls rather than the chat.
                const wrap = el('div', 'chat-table-wrap');
                const table = el('table', 'chat-table');
                const row = (cells, tag) => {
                    const tr = el('tr');
                    cells.forEach((cell, column) => {
                        const td = el(tag);
                        if (block.align[column]) td.style.textAlign = block.align[column];
                        td.append(...inlineNodes(cell, links));
                        tr.append(td);
                    });
                    return tr;
                };
                const head = el('thead');
                head.append(row(block.header, 'th'));
                const body = el('tbody');
                body.append(...block.rows.map((cells) => row(cells, 'td')));
                table.append(head, body);
                wrap.append(table);
                box.append(wrap);
            } else if (block.type === 'list') {
                const list = el(block.ordered ? 'ol' : 'ul');
                for (const item of block.items) {
                    const li = el('li');
                    li.append(...inlineNodes(item, links));
                    list.append(li);
                }
                box.append(list);
            } else {
                const node = el(block.type === 'heading' ? 'h4' : 'p');
                node.append(...inlineNodes(block.text, links));
                box.append(node);
            }
        }
        return box;
    }

    const STATUS_MARKS = { running: '', ok: '✓', failed: '!', unfinished: '–' };

    function itemNode(item, actions) {
        if (item.kind === 'user') return el('div', 'chat-message chat-user', item.text);
        if (item.kind === 'assistant') return markdownNode(item.text, actions);
        if (item.kind === 'tool') {
            // A row that opens to show what the tool was given and what it gave back.
            const row = el('details', 'chat-tool chat-tool-' + item.status);
            const summary = el('summary', 'chat-tool-summary');
            summary.append(el('span', 'chat-tool-mark', STATUS_MARKS[item.status]), el('span', 'chat-tool-label', item.label));
            if (item.about) summary.append(el('span', 'chat-tool-about', item.about));
            const found = foundText(item.count);
            if (found) summary.append(el('span', 'chat-tool-found', '· ' + found));
            if (item.detail) summary.append(el('span', 'chat-tool-detail', item.detail));
            const more = el('div', 'chat-tool-more');
            more.append(el('div', 'chat-tool-heading', 'Asked'), el('pre', 'chat-code', JSON.stringify(item.args, null, 2)));
            if (item.result) more.append(el('div', 'chat-tool-heading', 'Answer'), el('pre', 'chat-code', item.result));
            row.append(summary, more);
            return row;
        }
        if (item.kind === 'error') {
            const box = el('div', 'chat-error');
            box.append(el('div', 'chat-error-text', item.text));
            const row = el('div', 'chat-error-hint');
            row.append(el('span', '', item.hint));
            if (item.canRetry) {
                const again = el('button', 'chat-btn chat-btn-primary', 'Try again');
                again.type = 'button';
                again.addEventListener('click', () => { again.disabled = true; actions.retry(); });
                row.append(again);
            }
            box.append(row);
            const why = el('details', 'chat-error-why');
            why.append(el('summary', '', 'Details'), el('div', '', item.message));
            box.append(why);
            return box;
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
        row.append(dots, el('span', '', activity.text), el('span', 'chat-activity-time'));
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
            retry: async () => { if (await session.retry()) loop(); },
            showPage: (page) => session.showPage(page),
            ext: '',
            restart,
        };

        function fit() {
            input.style.height = 'auto';
            input.style.height = Math.min(input.scrollHeight, 160) + 'px';
        }

        function drawButton() {
            const running = current.state === 'running' || (current.activity && current.activity.kind === 'thinking');
            button.replaceChildren(svgIcon(running ? STOP_ICON : SEND_ICON));
            if (running) button.append(el('span', '', 'Stop'));
            button.title = running ? 'Stop (Esc)' : 'Send';
            hint.textContent = running ? 'Esc to stop' : 'Enter to send, Shift+Enter for a new line';
            button.setAttribute('aria-label', button.title);
            button.classList.toggle('chat-send-stop', running);
            button.disabled = !running && (!input.value.trim() || current.state === 'waiting');
        }

        function draw(view) {
            if (destroyed) return;
            current = view;
            actions.ext = view.ext || '';
            const items = view.items.map((item, i) => (
                item.kind === 'error' && i === view.items.length - 1 ? { ...item, canRetry: view.canRetry } : item));
            // Redraw the conversation only when it changed, so animations
            // (the dots, a tool's spinner) run smoothly between polls, and a
            // tool row opened to read stays open.
            const drawn = JSON.stringify([items, view.activity, actions.ext]);
            if (drawn !== lastDrawn) {
                lastDrawn = drawn;
                const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
                const opened = new Set([...log.querySelectorAll('details[open][data-id]')].map((node) => node.dataset.id));
                const nodes = items.map((item) => {
                    const node = itemNode(item, actions);
                    if (item.kind === 'tool') {
                        node.dataset.id = item.id;
                        node.open = opened.has(item.id);
                    }
                    return node;
                });
                if (view.activity) nodes.push(activityNode(view.activity));
                if (!nodes.length) {
                    nodes.push(welcomeNode((text) => { input.value = text; fit(); drawButton(); input.focus(); }));
                }
                log.replaceChildren(...nodes);
                if (nearBottom || view.items.length !== lastCount) log.scrollTop = log.scrollHeight;
                lastCount = view.items.length;
            }
            tick();
            if (document.activeElement !== model) model.value = view.model || '';
            cost.textContent = costText(view.usage);
            cost.title = 'The cost of this conversation so far';
            problem.textContent = view.problem || '';
            input.disabled = view.state === 'waiting';
            input.placeholder = view.state === 'waiting' ? 'Apply the change above, or not, to go on' : 'Message the assistant…';
            drawButton();
        }

        // How long the assistant has been at it, on the line saying what it does.
        function tick() {
            const time = log.querySelector('.chat-activity-time');
            if (!time) return;
            const seconds = current.started ? (Date.now() - current.started) / 1000 : 0;
            time.textContent = seconds >= 2 ? '· ' + elapsedText(seconds) : '';
        }
        const ticker = setInterval(tick, 1000);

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
        rootEl.addEventListener('keydown', async (event) => {
            if (event.key === 'Escape' && button.classList.contains('chat-send-stop')) {
                event.preventDefault();
                await session.stop();
                loop();
            }
        });
        fresh.addEventListener('click', async () => { await session.newChat(); input.focus(); });
        model.addEventListener('change', async () => { await session.setModel(model.value); });
        model.addEventListener('keydown', (event) => { if (event.key === 'Enter') model.blur(); });

        loop();
        return {
            refresh: loop,
            destroy() { destroyed = true; clearTimeout(timer); clearInterval(ticker); rootEl.replaceChildren(); },
        };
    }

    const api = {
        chatItems, chatActivity, markdownBlocks, inlineParts, toolLabel, costText, pollDelay,
        createChatSession, createChatView, elapsedText, toolAbout, foundText, friendlyError, pageParts,
    };
    if (typeof module !== 'undefined') module.exports = api;
    else Object.assign(window, api);
})();
