// What the window does for an assistant's requests (from the pipeline's MCP
// server, through the backend): reload the open page after an edit, open a
// page and select an artefact on it, and refresh the tables.

// The steps for a batch of requests, in the order to take them: a reload of
// the open page first, once; then only the latest page asked for, and its
// artefact; then a refresh of the tables, once.
function assistantSteps(requests) {
    let reload = false;
    let refresh = false;
    let open = null;
    for (const request of requests || []) {
        if (request.action === 'reload') reload = true;
        else if (request.action === 'refresh') refresh = true;
        else if (request.action === 'open') open = request;
    }
    const steps = [];
    if (reload) steps.push({do: 'reload'});
    if (open) {
        steps.push({do: 'open', index: open.index});
        if (open.label) steps.push({do: 'select', label: open.label});
    }
    if (refresh) steps.push({do: 'refresh'});
    return steps;
}

// Take the steps one at a time with the page's own functions:
// actions = {reload(), open(index), select(label), refresh()}
async function followAssistant(requests, actions) {
    for (const step of assistantSteps(requests)) {
        if (step.do === 'reload') await actions.reload();
        else if (step.do === 'open') await actions.open(step.index);
        else if (step.do === 'select') await actions.select(step.label);
        else if (step.do === 'refresh') await actions.refresh();
    }
}

if (typeof module !== 'undefined') module.exports = {assistantSteps, followAssistant};
