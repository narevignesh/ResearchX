/**
 * ResearchX Frontend Controller (Vanilla JS + Bootstrap 5)
 *
 * Clean, factual, zero-dummy-data controller across the 4 pages:
 * 1. Home: Workflow A (Search by Topic: 5/10/20) & Workflow B (Upload PDF: 5/10/20)
 * 2. Search: Retrieved results + Uploaded PDF first + Select/Deselect persistence
 * 3. Summary & Chat: Paper Info, Executive Summary, dynamically numbered Individual Summary,
 *    citations, and isolated Selected-Paper Chat (+ separate General Assistant mode)
 * 4. Literature Review: Multi-paper review of selected papers + TOC + PDF/MD exports
 */

// ---------------------------------------------------------------------------
// Shared Session State (Preserved across Home -> Search -> Summary -> Literature)
// ---------------------------------------------------------------------------
const state = {
    workflowMode: sessionStorage.getItem('rx_workflow_mode') || 'topic',
    activeTopic: sessionStorage.getItem('rx_active_topic') || '',
    topK: parseInt(sessionStorage.getItem('rx_top_k') || '5', 10) || 5,
    uploadedPaper: JSON.parse(sessionStorage.getItem('rx_uploaded_paper') || 'null'),
    uploadedKeywords: JSON.parse(sessionStorage.getItem('rx_uploaded_keywords') || '[]'),
    searchResults: JSON.parse(sessionStorage.getItem('rx_search_results_v6') || '[]'),
    selectedIds: JSON.parse(sessionStorage.getItem('rx_selected_ids_v6') || '[]'),
    summaryCache: JSON.parse(sessionStorage.getItem('rx_summary_cache_v6') || '{}'),
    chatByContext: JSON.parse(sessionStorage.getItem('rx_chat_by_context_v6') || '{}'),
    isChatBusy: false
};

function persistSearchState() {
    state.selectedIds = Array.from(new Set((state.selectedIds || []).filter(Boolean)));
    sessionStorage.setItem('rx_workflow_mode', state.workflowMode);
    sessionStorage.setItem('rx_active_topic', state.activeTopic);
    sessionStorage.setItem('rx_top_k', String(state.topK));
    sessionStorage.setItem('rx_uploaded_paper', JSON.stringify(state.uploadedPaper));
    sessionStorage.setItem('rx_uploaded_keywords', JSON.stringify(state.uploadedKeywords));
    sessionStorage.setItem('rx_search_results_v6', JSON.stringify(state.searchResults));
    sessionStorage.setItem('rx_selected_ids_v6', JSON.stringify(state.selectedIds));
}

function getPaperId(paperObj) {
    return paperObj?.canonical_id || paperObj?.clean_id || paperObj?.id || '';
}

function getSelectedPaperObjects() {
    const selectedSet = new Set(state.selectedIds);
    const seen = new Set();
    const out = [];
    for (const item of state.searchResults) {
        const p = item.paper || item;
        const pid = getPaperId(p);
        if (pid && selectedSet.has(pid) && !seen.has(pid)) {
            seen.add(pid);
            out.push(p);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Utility Helpers
// ---------------------------------------------------------------------------
function updateServiceBadge(elId, telemetry) {
    const el = document.getElementById(elId);
    if (!el) return;
    // Provider, model, and fallback telemetry stay internal to backend diagnostics only.
    el.innerText = '';
    el.classList.add('d-none');
}
function escapeHtml(text) {
    if (text === null || text === undefined) return '';
    return String(text)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

function renderListItems(items, ordered = false) {
    if (!Array.isArray(items) || items.length === 0) return '';
    const tag = ordered ? 'ol' : 'ul';
    return `<${tag}>${items.map(x => `<li>${escapeHtml(x)}</li>`).join('')}</${tag}>`;
}

async function apiRequest(url, options = {}) {
    const resp = await fetch(url, options);
    let payload = null;
    try {
        payload = await resp.json();
    } catch {
        throw new Error(`Server returned an unexpected response (HTTP ${resp.status}).`);
    }
    if (!resp.ok || !payload || payload.success === false) {
        const msg = payload?.error?.message || payload?.detail || `Request failed (HTTP ${resp.status}).`;
        throw new Error(msg);
    }
    return payload.data;
}

// ---------------------------------------------------------------------------
// 1. HOME PAGE CONTROLLER (Functional Workflow A & Workflow B Switcher)
// ---------------------------------------------------------------------------
function initHomePage() {
    const btnTopic = document.getElementById('btnModeTopic');
    const btnUpload = document.getElementById('btnModeUpload');
    const workflowASection = document.getElementById('workflowASection');
    const workflowBSection = document.getElementById('workflowBSection');

    const topicForm = document.getElementById('homeTopicForm');
    const queryInput = document.getElementById('homeQueryInput');
    const topKSelect = document.getElementById('homeTopKSelect');
    const uploadTopKSelect = document.getElementById('homeUploadTopKSelect');
    const dropzone = document.getElementById('pdfUploadDropzone');
    const fileInput = document.getElementById('pdfFileInput');
    const uploadSpinner = document.getElementById('uploadSpinner');
    const uploadNotice = document.getElementById('uploadNotice');
    const uploadErrorBox = document.getElementById('uploadErrorBox');
    const recentBox = document.getElementById('recentSearchesBox');
    const recentList = document.getElementById('recentSearchesList');
    const btnClearHistory = document.getElementById('btnClearHistory');

    renderRecentSearches();

    function activateWorkflowTab(mode) {
        const isTopic = mode === 'topic';
        btnTopic?.classList.toggle('active', isTopic);
        btnTopic?.setAttribute('aria-selected', isTopic ? 'true' : 'false');
        btnUpload?.classList.toggle('active', !isTopic);
        btnUpload?.setAttribute('aria-selected', !isTopic ? 'true' : 'false');

        workflowASection?.classList.toggle('d-none', !isTopic);
        workflowBSection?.classList.toggle('d-none', isTopic);
        if (isTopic) queryInput?.focus();
    }

    btnTopic?.addEventListener('click', () => activateWorkflowTab('topic'));
    btnUpload?.addEventListener('click', () => activateWorkflowTab('upload'));

    topicForm?.addEventListener('submit', (e) => {
        e.preventDefault();
        const q = (queryInput?.value || '').trim();
        if (!q) return;
        const k = parseInt(topKSelect?.value || '5', 10) || 5;
        saveRecentSearch(q);
        state.workflowMode = 'topic';
        state.activeTopic = q;
        state.topK = k;
        state.uploadedPaper = null;
        state.uploadedKeywords = [];
        persistSearchState();
        window.location.href = `/search?q=${encodeURIComponent(q)}&top_k=${encodeURIComponent(k)}`;
    });

    btnClearHistory?.addEventListener('click', () => {
        localStorage.removeItem('rx_recent_searches_v6');
        renderRecentSearches();
    });

    if (dropzone && fileInput) {
        dropzone.addEventListener('click', () => fileInput.click());
        dropzone.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                fileInput.click();
            }
        });
        ['dragenter', 'dragover'].forEach(ev => {
            dropzone.addEventListener(ev, (e) => {
                e.preventDefault();
                dropzone.classList.add('dragover');
            });
        });
        ['dragleave', 'drop'].forEach(ev => {
            dropzone.addEventListener(ev, (e) => {
                e.preventDefault();
                dropzone.classList.remove('dragover');
            });
        });
        dropzone.addEventListener('drop', (e) => {
            const files = e.dataTransfer?.files;
            if (files && files.length > 0) handlePdfUpload(files[0]);
        });
        fileInput.addEventListener('change', () => {
            if (fileInput.files && fileInput.files.length > 0) handlePdfUpload(fileInput.files[0]);
        });
    }

    async function handlePdfUpload(file) {
        uploadErrorBox?.classList.add('d-none');
        if (!file.name.toLowerCase().endsWith('.pdf')) {
            if (uploadErrorBox) {
                uploadErrorBox.innerText = 'Please upload a valid .pdf file.';
                uploadErrorBox.classList.remove('d-none');
            }
            return;
        }
        const simK = parseInt(uploadTopKSelect?.value || '5', 10) || 5;
        uploadSpinner?.classList.remove('d-none');
        if (uploadNotice) uploadNotice.innerText = `Processing '${file.name}' and finding ${simK} similar papers...`;

        const fd = new FormData();
        fd.append('file', file);
        fd.append('find_related', 'true');
        fd.append('top_k', String(simK));

        try {
            const data = await apiRequest('/api/upload', { method: 'POST', body: fd });
            const uploaded = data.uploaded_paper;
            const upId = getPaperId(uploaded);
            const relatedResults = (data.related_search?.results || []).filter(
                r => getPaperId(r.paper || r) !== upId
            );
            const keywords = data.extracted_keywords || [];

            const uploadedItem = {
                paper: uploaded,
                clean_id: upId,
                is_uploaded_primary: true,
                relevance_score: 1.0,
                relevance_pct: 100,
                match_reason: uploaded.merged_with_existing
                    ? 'Your uploaded PDF (merged with catalog metadata; full PDF text active)'
                    : 'Your uploaded PDF (primary document)',
                matching_keywords: keywords.slice(0, 6)
            };

            state.workflowMode = 'upload';
            state.uploadedPaper = uploaded;
            state.uploadedKeywords = keywords;
            state.activeTopic = data.related_search?.primary_topic || uploaded.title;
            state.topK = simK;
            state.searchResults = [uploadedItem, ...relatedResults];
            state.selectedIds = Array.from(new Set(state.searchResults.map(r => getPaperId(r.paper || r)).filter(Boolean)));
            persistSearchState();

            saveRecentSearch(uploaded.title || file.name);
            window.location.href = data.redirect_url || `/search?mode=upload&upload_id=${encodeURIComponent(upId)}&top_k=${simK}`;
        } catch (err) {
            if (uploadErrorBox) {
                uploadErrorBox.innerText = err.message;
                uploadErrorBox.classList.remove('d-none');
            }
        } finally {
            uploadSpinner?.classList.add('d-none');
        }
    }

    function saveRecentSearch(topic) {
        try {
            let arr = JSON.parse(localStorage.getItem('rx_recent_searches_v6') || '[]');
            arr = arr.filter(x => x.toLowerCase() !== topic.toLowerCase());
            arr.unshift(topic);
            localStorage.setItem('rx_recent_searches_v6', JSON.stringify(arr.slice(0, 6)));
        } catch {}
    }

    function renderRecentSearches() {
        if (!recentBox || !recentList) return;
        try {
            const arr = JSON.parse(localStorage.getItem('rx_recent_searches_v6') || '[]');
            if (!arr.length) {
                recentBox.classList.add('d-none');
                return;
            }
            recentBox.classList.remove('d-none');
            recentList.innerHTML = arr.map(item =>
                `<a href="/search?q=${encodeURIComponent(item)}&top_k=5" class="btn btn-sm btn-light border">${escapeHtml(item)}</a>`
            ).join('');
        } catch {}
    }
}

// ---------------------------------------------------------------------------
// 2. SEARCH & PAPER SELECTION PAGE CONTROLLER
// ---------------------------------------------------------------------------
async function initSearchPage() {
    const searchForm = document.getElementById('searchForm');
    const queryInput = document.getElementById('queryInput');
    const topKSelect = document.getElementById('topKSelect');
    const sortSelect = document.getElementById('sortSelect');
    const resultsControlCard = document.getElementById('resultsControlCard');
    const resultsContainer = document.getElementById('searchResultsList');
    const resultsPill = document.getElementById('resultsPill');
    const selectedCountPill = document.getElementById('selectedCountPill');
    const activeTopicLabel = document.getElementById('activeTopicLabel');
    const skeleton = document.getElementById('searchSkeleton');
    const warningBox = document.getElementById('relevanceWarningBox');
    const warningText = document.getElementById('relevanceWarningText');

    const uploadBanner = document.getElementById('uploadWorkflowBanner');
    const uploadedBannerTitle = document.getElementById('uploadedBannerTitle');
    const uploadedBannerConcepts = document.getElementById('uploadedBannerConcepts');
    const uploadSimSelect = document.getElementById('uploadSimilarCountSelect');
    const btnRefreshSimilar = document.getElementById('btnRefreshUploadSimilar');

    const btnSelectAll = document.getElementById('btnSelectAllPapers');
    const btnDeselectAll = document.getElementById('btnDeselectAllPapers');
    const btnGoSummary = document.getElementById('btnGoSummary');
    const btnGoLiterature = document.getElementById('btnGoLiterature');

    const params = new URLSearchParams(window.location.search);
    const urlMode = params.get('mode');
    const urlUploadId = params.get('upload_id');
    const qParam = (params.get('q') || '').trim();
    const kParam = params.get('top_k');

    if (kParam && ['5', '10', '20'].includes(kParam)) {
        state.topK = parseInt(kParam, 10);
        if (topKSelect) topKSelect.value = kParam;
        if (uploadSimSelect) uploadSimSelect.value = kParam;
    } else if (topKSelect) {
        topKSelect.value = String(state.topK || 5);
    }

    if ((urlMode === 'upload' || urlUploadId) && state.uploadedPaper && (!urlUploadId || getPaperId(state.uploadedPaper) === urlUploadId || state.uploadedPaper.upload_id === urlUploadId)) {
        state.workflowMode = 'upload';
        showUploadBanner();
        if (activeTopicLabel) activeTopicLabel.innerText = `"${state.activeTopic || state.uploadedPaper.title}"`;
        renderCurrentItems();
    } else if (urlMode === 'upload' && urlUploadId) {
        try {
            const upData = await apiRequest(`/api/upload/paper/${encodeURIComponent(urlUploadId)}`);
            state.workflowMode = 'upload';
            state.uploadedPaper = upData.paper;
            state.activeTopic = upData.paper.title;
            await refreshSimilarForUploaded(state.topK || 5);
        } catch (err) {
            if (resultsContainer) resultsContainer.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
        }
    } else if (qParam) {
        state.workflowMode = 'topic';
        state.uploadedPaper = null;
        uploadBanner?.classList.add('d-none');
        if (queryInput) queryInput.value = qParam;
        if (activeTopicLabel) activeTopicLabel.innerText = `"${qParam}"`;
        await runTopicSearch(qParam, parseInt(topKSelect?.value || '5', 10));
    } else if (state.searchResults.length > 0) {
        if (state.workflowMode === 'upload' && state.uploadedPaper) {
            showUploadBanner();
            if (uploadSimSelect) uploadSimSelect.value = String(state.topK || 5);
        } else if (queryInput) {
            queryInput.value = state.activeTopic;
        }
        if (activeTopicLabel) activeTopicLabel.innerText = `"${state.activeTopic}"`;
        renderCurrentItems();
    } else {
        // Clean empty state when visiting /search directly with no query or session results
        resultsControlCard?.classList.add('d-none');
        if (resultsContainer) {
            resultsContainer.innerHTML = `
                <div class="rx-card p-4 text-center">
                    <i class="bi bi-search text-primary fs-2 d-block mb-2"></i>
                    <h6 class="fw-bold text-dark mb-1">Explore Research Papers</h6>
                    <p class="small text-muted mb-0">Enter a topic above or upload a PDF on <a href="/" class="fw-semibold">Home</a> to view relevant papers.</p>
                </div>`;
        }
    }

    searchForm?.addEventListener('submit', async (e) => {
        e.preventDefault();
        const q = (queryInput?.value || '').trim();
        if (!q) return;
        const k = parseInt(topKSelect?.value || '5', 10) || 5;
        state.workflowMode = 'topic';
        state.uploadedPaper = null;
        uploadBanner?.classList.add('d-none');
        window.history.pushState({}, '', `/search?q=${encodeURIComponent(q)}&top_k=${encodeURIComponent(k)}`);
        if (activeTopicLabel) activeTopicLabel.innerText = `"${q}"`;
        await runTopicSearch(q, k);
    });

    btnRefreshSimilar?.addEventListener('click', async () => {
        if (!state.uploadedPaper) return;
        const simK = parseInt(uploadSimSelect?.value || '5', 10) || 5;
        await refreshSimilarForUploaded(simK);
    });

    btnSelectAll?.addEventListener('click', () => {
        state.selectedIds = state.searchResults.map(item => getPaperId(item.paper || item)).filter(Boolean);
        persistSearchState();
        renderResults(sortSelect?.value || 'relevance');
    });

    btnDeselectAll?.addEventListener('click', () => {
        state.selectedIds = [];
        persistSearchState();
        renderResults(sortSelect?.value || 'relevance');
    });

    sortSelect?.addEventListener('change', () => renderResults(sortSelect.value));

    [btnGoSummary, btnGoLiterature].forEach(btn => {
        btn?.addEventListener('click', (e) => {
            if (!state.selectedIds.length) {
                e.preventDefault();
                alert('Please select at least 1 paper before proceeding.');
            }
        });
    });

    function showUploadBanner() {
        if (!uploadBanner || !state.uploadedPaper) return;
        uploadBanner.classList.remove('d-none');
        if (uploadedBannerTitle) uploadedBannerTitle.innerText = state.uploadedPaper.title;
        if (uploadedBannerConcepts) {
            const kws = state.uploadedKeywords || [];
            uploadedBannerConcepts.innerText = kws.length
                ? `Key topics: ${kws.slice(0, 6).join(', ')}`
                : 'Uploaded PDF ready for summary and chat';
        }
    }

    async function refreshSimilarForUploaded(simK) {
        if (!state.uploadedPaper) return;
        showUploadBanner();
        skeleton?.classList.remove('d-none');

        const upId = getPaperId(state.uploadedPaper);
        const seedQuery = (state.uploadedKeywords || []).slice(0, 6).join(' ') || state.uploadedPaper.title;
        try {
            const data = await apiRequest('/api/search', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: seedQuery, top_k: simK, exclude_paper_id: upId })
            });
            const uploadedItem = {
                paper: state.uploadedPaper,
                clean_id: upId,
                is_uploaded_primary: true,
                relevance_score: 1.0,
                relevance_pct: 100,
                match_reason: state.uploadedPaper.merged_with_existing
                    ? 'Your uploaded PDF (merged with catalog metadata; full PDF text active)'
                    : 'Your uploaded PDF (primary document)',
                matching_keywords: (state.uploadedKeywords || []).slice(0, 6)
            };
            const related = (data.results || []).filter(r => getPaperId(r.paper || r) !== upId);
            state.topK = simK;
            state.activeTopic = data.primary_topic || state.uploadedPaper.title;
            state.searchResults = [uploadedItem, ...related];
            state.selectedIds = Array.from(new Set(state.searchResults.map(r => getPaperId(r.paper || r)).filter(Boolean)));
            persistSearchState();

            if (activeTopicLabel) activeTopicLabel.innerText = `"${state.activeTopic}"`;
            if (data.insufficient_warning && warningBox && warningText) {
                warningText.innerText = data.insufficient_warning;
                warningBox.classList.remove('d-none');
            } else {
                warningBox?.classList.add('d-none');
            }
            renderCurrentItems();
        } catch (err) {
            const topicBox = document.getElementById('topicResultsContainer');
            if (topicBox) topicBox.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
        } finally {
            skeleton?.classList.add('d-none');
        }
    }

    async function runTopicSearch(query, topK) {
        skeleton?.classList.remove('d-none');
        warningBox?.classList.add('d-none');
        const upSec = document.getElementById('uploadedPaperSection');
        const relSec = document.getElementById('relatedPapersSection');
        const topicBox = document.getElementById('topicResultsContainer');
        upSec?.classList.add('d-none');
        relSec?.classList.add('d-none');
        if (topicBox) topicBox.innerHTML = '';

        try {
            const data = await apiRequest('/api/search', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query, top_k: topK })
            });

            const results = data.results || [];
            const seenIds = new Set();
            const uniqueResults = [];
            for (const item of results) {
                const pid = getPaperId(item.paper || item);
                if (pid && !seenIds.has(pid)) {
                    seenIds.add(pid);
                    uniqueResults.push(item);
                }
            }
            state.activeTopic = query;
            state.topK = topK;
            state.searchResults = uniqueResults;
            state.selectedIds = Array.from(seenIds);
            persistSearchState();

            if (data.insufficient_warning && warningBox && warningText) {
                warningText.innerText = data.insufficient_warning;
                warningBox.classList.remove('d-none');
            }
            renderCurrentItems();
        } catch (err) {
            resultsControlCard?.classList.add('d-none');
            if (topicBox) topicBox.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
        } finally {
            skeleton?.classList.add('d-none');
        }
    }

    function renderCurrentItems() {
        const uniqueItems = [];
        const seen = new Set();
        for (const item of state.searchResults) {
            const pid = getPaperId(item.paper || item);
            if (pid && !seen.has(pid)) {
                seen.add(pid);
                uniqueItems.push(item);
            }
        }
        state.searchResults = uniqueItems;
        const count = uniqueItems.length;
        resultsControlCard?.classList.remove('d-none');

        const isUploadFlow = state.workflowMode === 'upload' && uniqueItems.some(i => i.is_uploaded_primary || (i.paper || i).is_uploaded);
        if (resultsPill) {
            if (isUploadFlow) {
                const relCount = uniqueItems.filter(i => !(i.is_uploaded_primary || (i.paper || i).is_uploaded)).length;
                resultsPill.innerText = `Uploaded Paper: 1 • Related Papers: ${relCount} • Total Unique: ${count}`;
            } else {
                resultsPill.innerText = `${count} unique paper(s)`;
            }
        }
        updateSelectedBadge();

        if (!count) {
            const topicBox = document.getElementById('topicResultsContainer');
            if (topicBox) {
                topicBox.innerHTML = `
                    <div class="rx-card p-4 text-center">
                        <i class="bi bi-search text-muted fs-2 d-block mb-2"></i>
                        <h6 class="fw-bold text-dark">No relevant papers found</h6>
                        <p class="small text-muted mb-0">Try broadening your research terms or checking spelling.</p>
                    </div>`;
            }
            return;
        }
        renderResults(sortSelect?.value || 'relevance');
    }

    function updateSelectedBadge() {
        const validSet = new Set(state.searchResults.map(r => getPaperId(r.paper || r)).filter(Boolean));
        state.selectedIds = Array.from(new Set(state.selectedIds.filter(id => validSet.has(id))));
        persistSearchState();
        if (selectedCountPill) {
            selectedCountPill.innerText = `${state.selectedIds.length} of ${validSet.size} selected`;
        }
    }

    function renderPaperCard(item, idx, selectedSet) {
        const p = item.paper || item;
        const cid = getPaperId(p);
        const isUploaded = Boolean(p.is_uploaded || item.is_uploaded_primary || String(cid).startsWith('upload_'));
        const isChecked = selectedSet.has(cid);
        const abs = p.abstract || '';
        const isLong = abs.length > 260;
        const snippet = isLong ? abs.slice(0, 260) + '...' : abs;
        const uid = `abs_${idx}_${cid.replace(/[^a-zA-Z0-9]/g, '_')}`;

        const arxBadge = p.arxiv_id
            ? `<span class="badge bg-light text-dark border font-monospace">${escapeHtml(p.arxiv_id)}</span>`
            : (!isUploaded ? `<span class="badge bg-light text-dark border font-monospace">${escapeHtml(cid)}</span>` : '');
        const sourceBadge = isUploaded
            ? `<span class="badge bg-primary">${escapeHtml(p.source_type || 'Uploaded PDF')}</span> ${arxBadge}`
            : arxBadge;
        const pubDateText = p.publication_date && p.publication_date !== 'Unknown'
            ? p.publication_date
            : (p.publication_year || 'Year unavailable');

        const externalLinks = (p.arxiv_url || p.arxiv_id)
            ? `<a href="${escapeHtml(p.arxiv_url || ('https://arxiv.org/abs/' + (p.arxiv_id || cid)))}" target="_blank" class="btn btn-sm btn-outline-secondary">Original</a>
               <a href="/api/pdf/${encodeURIComponent(cid)}" target="_blank" class="btn btn-sm btn-outline-secondary"><i class="bi bi-file-earmark-pdf"></i> PDF</a>`
            : `<a href="/api/pdf/${encodeURIComponent(cid)}" target="_blank" class="btn btn-sm btn-outline-secondary"><i class="bi bi-file-earmark-pdf"></i> PDF</a>`;

        return `
            <article class="paper-item ${isUploaded ? 'border-primary' : ''}">
                <div class="d-flex justify-content-between align-items-start flex-wrap gap-2 mb-1">
                    <div class="d-flex align-items-start gap-2 flex-grow-1">
                        <input class="form-check-input mt-1 chk-paper-select" type="checkbox"
                               data-paper-id="${escapeHtml(cid)}" ${isChecked ? 'checked' : ''} aria-label="Select paper">
                        <a href="/summary?paper_id=${encodeURIComponent(cid)}" class="paper-title view-single-link" data-paper-id="${escapeHtml(cid)}">
                            ${escapeHtml(p.title)}
                        </a>
                    </div>
                    <div class="d-flex align-items-center flex-wrap gap-2">
                        <span class="badge-relevance">${isUploaded ? 'Uploaded Paper' : `Relevance: ${item.relevance_pct}%`}</span>
                        <a href="/summary?paper_id=${encodeURIComponent(cid)}" class="btn btn-sm btn-rx-primary px-3 py-1 view-single-link" data-paper-id="${escapeHtml(cid)}">View Summary</a>
                        ${externalLinks}
                    </div>
                </div>
                <div class="small text-muted mb-1 ps-4">
                    <span class="fw-semibold text-dark">${escapeHtml(p.authors)}</span> &bull;
                    ${sourceBadge} &bull;
                    <span>${escapeHtml(pubDateText)}</span>
                    ${p.doi ? `&bull; <span class="badge bg-light text-dark border">DOI: ${escapeHtml(p.doi)}</span>` : ''}
                    ${p.category_code && !isUploaded ? `&bull; <span class="badge bg-light text-primary border">${escapeHtml(p.category_code)}</span>` : ''}
                </div>
                ${p.affiliations ? `<div class="small text-muted mb-1 ps-4 fst-italic">${escapeHtml(p.affiliations)}</div>` : ''}
                ${item.match_reason ? `
                    <div class="small text-primary mb-1 ps-4">
                        <i class="bi bi-check2-circle me-1"></i><strong>Match:</strong> ${escapeHtml(item.match_reason)}
                    </div>` : ''}
                ${item.matched_passage ? `
                    <div class="small text-secondary bg-light border rounded px-2 py-1 mb-1 ms-4">
                        <strong>Matched PDF Passage${item.matched_page ? ` (Page ${escapeHtml(item.matched_page)})` : ''}:</strong> "${escapeHtml(item.matched_passage)}..."
                    </div>` : ''}
                <p class="small text-secondary mb-1 ps-4">
                    <span id="${uid}_short">${escapeHtml(snippet)}</span>
                    ${isLong ? `<span id="${uid}_full" class="d-none">${escapeHtml(abs)}</span>
                    <button type="button" class="btn btn-link btn-sm p-0 ms-1" onclick="toggleAbstract('${uid}')" id="${uid}_toggle">Read more</button>` : ''}
                </p>
                ${(item.matching_keywords && item.matching_keywords.length) ? `
                    <div class="d-flex flex-wrap gap-1 ps-4">
                        ${item.matching_keywords.map(k => `<span class="badge-concept">${escapeHtml(k)}</span>`).join('')}
                    </div>` : ''}
            </article>`;
    }

    function renderResults(sortBy) {
        const upSec = document.getElementById('uploadedPaperSection');
        const upBox = document.getElementById('uploadedPaperContainer');
        const relSec = document.getElementById('relatedPapersSection');
        const relBox = document.getElementById('relatedPapersContainer');
        const relBadge = document.getElementById('relatedSectionBadge');
        const topicBox = document.getElementById('topicResultsContainer');

        const uploadedItems = state.searchResults.filter(i => i.is_uploaded_primary);
        const otherItems = state.searchResults.filter(i => !i.is_uploaded_primary);

        if (sortBy === 'date_desc') {
            otherItems.sort((a, b) => (b.paper.publication_date || '').localeCompare(a.paper.publication_date || ''));
        } else if (sortBy === 'date_asc') {
            otherItems.sort((a, b) => (a.paper.publication_date || '').localeCompare(b.paper.publication_date || ''));
        } else {
            otherItems.sort((a, b) => (b.relevance_score || 0) - (a.relevance_score || 0));
        }

        const selectedSet = new Set(state.selectedIds);
        if (state.workflowMode === 'upload' && uploadedItems.length) {
            upSec?.classList.remove('d-none');
            relSec?.classList.remove('d-none');
            if (topicBox) topicBox.innerHTML = '';
            if (upBox) upBox.innerHTML = uploadedItems.map((it, idx) => renderPaperCard(it, idx, selectedSet)).join('');
            if (relBadge) relBadge.innerText = `${otherItems.length} Unique Related Paper(s)`;
            if (relBox) {
                relBox.innerHTML = otherItems.length
                    ? otherItems.map((it, idx) => renderPaperCard(it, idx + 1, selectedSet)).join('')
                    : `<div class="rx-card p-3 small text-muted">No additional distinct related papers were found beyond your uploaded paper.</div>`;
            }
        } else {
            upSec?.classList.add('d-none');
            relSec?.classList.add('d-none');
            if (topicBox) topicBox.innerHTML = otherItems.map((it, idx) => renderPaperCard(it, idx, selectedSet)).join('');
        }

        resultsContainer.querySelectorAll('.chk-paper-select').forEach(chk => {
            chk.addEventListener('change', (e) => {
                const pid = e.target.getAttribute('data-paper-id');
                if (!pid) return;
                if (e.target.checked) {
                    if (!state.selectedIds.includes(pid)) state.selectedIds.push(pid);
                } else {
                    state.selectedIds = state.selectedIds.filter(id => id !== pid);
                }
                updateSelectedBadge();
            });
        });

        resultsContainer.querySelectorAll('.view-single-link').forEach(link => {
            link.addEventListener('click', () => {
                const pid = link.getAttribute('data-paper-id');
                if (pid && !state.selectedIds.includes(pid)) {
                    state.selectedIds.unshift(pid);
                    persistSearchState();
                }
            });
        });
    }
}

window.toggleAbstract = function(uid) {
    const s = document.getElementById(`${uid}_short`);
    const f = document.getElementById(`${uid}_full`);
    const b = document.getElementById(`${uid}_toggle`);
    if (!s || !f || !b) return;
    const showingShort = f.classList.contains('d-none');
    s.classList.toggle('d-none', showingShort);
    f.classList.toggle('d-none', !showingShort);
    b.innerText = showingShort ? 'Show less' : 'Read more';
};

// ---------------------------------------------------------------------------
// 3. INDIVIDUAL SUMMARY & SELECTED-PAPER CHAT CONTROLLER
// ---------------------------------------------------------------------------
async function initSummaryPage() {
    const activeTopicHeader = document.getElementById('activeTopicHeader');
    const headerPaperCount = document.getElementById('headerPaperCount');
    const selectorCountText = document.getElementById('selectorCountText');
    const paperSelect = document.getElementById('activePaperSelect');
    const emptyNotice = document.getElementById('indivEmptyNotice');
    const headerCard = document.getElementById('indivHeaderCard');

    const btnExportMd = document.getElementById('btnExportSummaryMd');
    const indivSpinner = document.getElementById('indivSummarySpinner');
    const indivError = document.getElementById('indivSummaryError');
    const indivErrorText = document.getElementById('indivSummaryErrorText');
    const indivBody = document.getElementById('indivSummaryBody');
    const btnRetryIndiv = document.getElementById('btnRetryIndivSummary');

    const summaryPane = document.getElementById('summaryPane');
    const chatPane = document.getElementById('chatPane');
    const btnMobileSummary = document.getElementById('btnMobileSummaryPane');
    const btnMobileChat = document.getElementById('btnMobileChatPane');

    const chatModeSelect = document.getElementById('chatModeSelect');
    const chatActiveLabel = document.getElementById('chatActivePaperLabel');
    const chatHistoryBox = document.getElementById('chatHistory');
    const chatForm = document.getElementById('chatForm');
    const chatInput = document.getElementById('chatInput');
    const btnSendChat = document.getElementById('btnSendChat');
    const chatSendIcon = document.getElementById('chatSendIcon');
    const chatSendSpinner = document.getElementById('chatSendSpinner');
    const btnClearChat = document.getElementById('btnClearChat');
    const suggestionsBox = document.getElementById('quickSuggestionsContainer');

    btnMobileSummary?.addEventListener('click', () => {
        btnMobileSummary.classList.add('active');
        btnMobileChat.classList.remove('active');
        summaryPane?.classList.remove('d-none');
        chatPane?.classList.add('d-none');
    });
    btnMobileChat?.addEventListener('click', () => {
        btnMobileChat.classList.add('active');
        btnMobileSummary.classList.remove('active');
        chatPane?.classList.remove('d-none');
        summaryPane?.classList.add('d-none');
    });

    const params = new URLSearchParams(window.location.search);
    const urlPid = params.get('paper_id');

    if (urlPid && urlPid.startsWith('upload_') && (!state.uploadedPaper || state.uploadedPaper.id !== urlPid)) {
        try {
            const upData = await apiRequest(`/api/upload/paper/${encodeURIComponent(urlPid)}`);
            state.uploadedPaper = upData.paper;
            if (!state.searchResults.some(r => getPaperId(r.paper || r) === urlPid)) {
                state.searchResults.unshift({ paper: upData.paper, clean_id: urlPid, is_uploaded_primary: true });
            }
            if (!state.selectedIds.includes(urlPid)) state.selectedIds.unshift(urlPid);
            persistSearchState();
        } catch {}
    }

    let selectedPapers = getSelectedPaperObjects();
    if (urlPid && !selectedPapers.some(p => getPaperId(p) === urlPid)) {
        const found = state.searchResults.find(r => getPaperId(r.paper || r) === urlPid);
        if (found) {
            state.selectedIds.unshift(urlPid);
            persistSearchState();
            selectedPapers = getSelectedPaperObjects();
        }
    }

    if (activeTopicHeader) {
        if (state.workflowMode === 'upload' && state.uploadedPaper) {
            activeTopicHeader.innerText = state.uploadedPaper.title;
        } else if (state.activeTopic) {
            activeTopicHeader.innerText = `"${state.activeTopic}"`;
        } else {
            activeTopicHeader.innerText = 'No topic selected';
        }
    }
    if (headerPaperCount) headerPaperCount.innerText = `${selectedPapers.length} Selected`;
    if (selectorCountText) selectorCountText.innerText = String(selectedPapers.length);

    if (!selectedPapers.length) {
        emptyNotice?.classList.remove('d-none');
        if (paperSelect) paperSelect.innerHTML = '<option value="">No papers selected</option>';
        updateChatContextLabel();
        renderChatThread();
    } else {
        emptyNotice?.classList.add('d-none');
        paperSelect.innerHTML = selectedPapers.map(p => {
            const cid = getPaperId(p);
            const tag = (p.is_uploaded || String(cid).startsWith('upload_')) ? '[Uploaded PDF]' : `[${cid}]`;
            return `<option value="${escapeHtml(cid)}">${tag} ${escapeHtml(p.title)}</option>`;
        }).join('');

        const initialId = (urlPid && selectedPapers.some(p => getPaperId(p) === urlPid))
            ? urlPid
            : getPaperId(selectedPapers[0]);
        paperSelect.value = initialId;
        await loadIndividualSummary(initialId);
    }

    paperSelect?.addEventListener('change', () => loadIndividualSummary(paperSelect.value));
    btnRetryIndiv?.addEventListener('click', () => loadIndividualSummary(paperSelect.value, true));

    chatModeSelect?.addEventListener('change', () => {
        updateChatContextLabel();
        renderChatThread();
    });

    btnExportMd?.addEventListener('click', () => {
        const pid = paperSelect?.value;
        if (pid && state.summaryCache[pid]) {
            downloadTextFile(
                `ResearchX_${pid.replace(/[^a-zA-Z0-9._-]/g, '_')}_Summary.md`,
                formatIndividualSummaryMarkdown(state.summaryCache[pid])
            );
        }
    });

    function getActiveChatContextKey() {
        const mode = chatModeSelect?.value || 'individual';
        if (mode === 'general') return 'general';
        return `paper:${paperSelect?.value || 'none'}`;
    }

    function updateChatContextLabel() {
        if (!chatActiveLabel) return;
        const mode = chatModeSelect?.value || 'individual';
        if (mode === 'general') {
            chatActiveLabel.innerText = 'General Research Assistant';
            if (chatInput) chatInput.placeholder = 'Ask a general research question...';
        } else {
            const active = selectedPapers.find(p => getPaperId(p) === paperSelect?.value);
            chatActiveLabel.innerText = active ? active.title : 'Select a paper first';
            if (chatInput) chatInput.placeholder = 'Ask about the selected paper...';
        }
    }

    async function loadIndividualSummary(paperId, forceRefresh = false) {
        if (!paperId) return;
        const paper = selectedPapers.find(p => getPaperId(p) === paperId);
        const isUp = Boolean(paper?.is_uploaded || String(paperId).startsWith('upload_'));

        headerCard?.classList.remove('d-none');
        const srcBadge = document.getElementById('indivSourceBadge');
        if (srcBadge) {
            srcBadge.className = isUp ? 'badge bg-primary' : 'badge bg-light text-dark border';
            srcBadge.innerText = isUp ? 'Uploaded PDF' : `Paper ID: ${paperId}`;
        }
        const modeBadge = document.getElementById('indivSourceModeBadge');
        if (modeBadge) modeBadge.classList.add('d-none');
        document.getElementById('indivPaperTitle').innerText = paper?.title || `Paper ${paperId}`;
        document.getElementById('indivPaperMeta').innerText = paper
            ? `${paper.authors || 'Authors unavailable'} • ${paper.publication_date || ''}`
            : paperId;

        const arxivLink = document.getElementById('indivArxivLink');
        const pdfLink = document.getElementById('indivPdfLink');
        if (arxivLink) {
            const arxHref = paper?.arxiv_url || (paper?.arxiv_id ? `https://arxiv.org/abs/${encodeURIComponent(paper.arxiv_id)}` : (!isUp ? `https://arxiv.org/abs/${encodeURIComponent(paperId)}` : ''));
            if (!arxHref) arxivLink.classList.add('d-none');
            else {
                arxivLink.href = arxHref;
                arxivLink.classList.remove('d-none');
            }
        }
        if (pdfLink) {
            pdfLink.href = `/api/pdf/${encodeURIComponent(paperId)}`;
            pdfLink.classList.remove('d-none');
        }

        updateChatContextLabel();
        renderChatThread();
        refreshSuggestedQuestions(paperId);

        if (!forceRefresh && state.summaryCache[paperId]) {
            renderIndividualSummary(state.summaryCache[paperId]);
            return;
        }

        indivError?.classList.add('d-none');
        indivBody?.classList.add('d-none');
        indivSpinner?.classList.remove('d-none');

        try {
            const data = await apiRequest('/api/summary/individual', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ paper_id: paperId, force_refresh: forceRefresh })
            });
            state.summaryCache[paperId] = data;
            sessionStorage.setItem('rx_summary_cache_v6', JSON.stringify(state.summaryCache));
            renderIndividualSummary(data);
        } catch (err) {
            if (indivErrorText) indivErrorText.innerText = err.message;
            updateServiceBadge('indivServiceBadge', { status: 'FAILED', fallback_used: false });
            indivError?.classList.remove('d-none');
        } finally {
            indivSpinner?.classList.add('d-none');
        }
    }

    function renderIndividualSummary(data) {
        indivBody?.classList.remove('d-none');
        const info = data.paper_metadata || {};
        if (info.title) document.getElementById('indivPaperTitle').innerText = info.title;

        const isFullPdf = data.source_mode === 'pdf_fulltext';
        const modeBadge = document.getElementById('indivSourceModeBadge');
        if (modeBadge) {
            modeBadge.className = isFullPdf
                ? 'badge bg-success-subtle text-success border border-success-subtle'
                : 'badge bg-warning-subtle text-dark border border-warning-subtle';
            modeBadge.innerText = data.source_label || (isFullPdf ? 'Full-Paper Summary (PDF Text Verified)' : 'Abstract-Based Summary (Full PDF Unavailable)');
            modeBadge.classList.remove('d-none');
        }

        const coverageLabel = info.text_coverage || (isFullPdf ? 'Full PDF Text' : 'Abstract Only – PDF Unavailable');
        const metaParts = [
            info.authors,
            info.author_year,
            info.publication_dates_detail || info.publication_date,
            info.study_type,
            coverageLabel
        ].filter(Boolean);
        document.getElementById('indivPaperMeta').innerText = metaParts.join(' • ');
        updateServiceBadge('indivServiceBadge', data.provider_telemetry);

        document.getElementById('indivExecSummaryText').innerText = data.executive_summary || '';

        const sectionsHtml = (data.sections || []).map(sec => {
            let bodyHtml = '';
            if (sec.kind === 'models_table') {
                bodyHtml = `
                    <div class="table-responsive">
                        <table class="table table-sm table-bordered mb-0">
                            <thead class="table-light"><tr><th>Model / Method</th><th>Purpose</th><th>Why Used</th></tr></thead>
                            <tbody>
                                ${(sec.content || []).map(m => `
                                    <tr>
                                        <td class="fw-semibold">${escapeHtml(m.name)}</td>
                                        <td>${escapeHtml(m.purpose || '')}</td>
                                        <td>${escapeHtml(m.why_used || m.details || '')}</td>
                                    </tr>`).join('')}
                            </tbody>
                        </table>
                    </div>`;
            } else if (sec.kind === 'limitations') {
                const lim = sec.content || {};
                const blocks = [];
                if (lim.author_reported?.length) {
                    blocks.push(`<div class="small fw-bold text-dark mb-1">Author-Reported Limitations:</div>${renderListItems(lim.author_reported)}`);
                }
                if (lim.evidence_supported?.length) {
                    blocks.push(`<div class="small fw-bold text-primary mt-2 mb-1">Interpretation / Scope Observations:</div>${renderListItems(lim.evidence_supported)}`);
                }
                bodyHtml = blocks.join('');
            } else if (sec.kind === 'ordered_list') {
                bodyHtml = renderListItems(sec.content, true);
            } else if (sec.kind === 'list' && sec.key === 'technical_terms') {
                const items = Array.isArray(sec.content) ? sec.content : [];
                bodyHtml = `<div class="d-flex flex-column gap-2">` + items.map(item => {
                    const str = String(item || '');
                    const colonIdx = str.indexOf(':');
                    if (colonIdx > 0 && colonIdx < 48) {
                        const term = str.slice(0, colonIdx).trim();
                        const defn = str.slice(colonIdx + 1).trim();
                        return `<div class="small p-2 rounded border bg-light"><span class="badge bg-primary-subtle text-primary border border-primary-subtle me-2" title="${escapeHtml(defn)}">${escapeHtml(term)}</span><span>${escapeHtml(defn)}</span></div>`;
                    }
                    return `<div class="small p-2 rounded border bg-light">${escapeHtml(str)}</div>`;
                }).join('') + `</div>`;
            } else if (sec.kind === 'list') {
                bodyHtml = renderListItems(sec.content, false);
            } else {
                bodyHtml = `<p class="small mb-0">${escapeHtml(sec.content)}</p>`;
            }
            if (!bodyHtml) return '';
            return `<div class="academic-section"><h6>${escapeHtml(sec.title)}</h6>${bodyHtml}</div>`;
        }).filter(Boolean).join('');

        const citationsHtml = (data.page_citations_allowed !== false && Array.isArray(data.citations) && data.citations.length)
            ? `<div class="academic-section">
                   <h6>Supporting Citations</h6>
                   ${data.citations.map(ev => `
                       <div class="p-2 border rounded bg-light mb-2 small">
                           <div><strong>${escapeHtml(ev.claim)}</strong></div>
                           <div class="text-muted">${escapeHtml(info.title || data.paper_id)}${ev.page_number ? ` &bull; Page ${escapeHtml(ev.page_number)}` : ''}${ev.section_name ? `, ${escapeHtml(ev.section_name)}` : ''}</div>
                           ${ev.excerpt ? `<div class="fst-italic text-secondary mt-1">"${escapeHtml(ev.excerpt)}"</div>` : ''}
                       </div>`).join('')}
               </div>`
            : '';

        document.getElementById('indivStructuredSections').innerHTML = sectionsHtml + citationsHtml;
    }

    // -----------------------------------------------------------------------
    // SELECTED-PAPER CHAT (+ Separate General Assistant Mode)
    // -----------------------------------------------------------------------
    chatInput?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            chatForm?.dispatchEvent(new Event('submit'));
        }
    });

    chatForm?.addEventListener('submit', async (e) => {
        e.preventDefault();
        const q = (chatInput?.value || '').trim();
        if (!q || state.isChatBusy) return;
        chatInput.value = '';
        await sendChatQuestion(q);
    });

    btnClearChat?.addEventListener('click', () => {
        const ctxKey = getActiveChatContextKey();
        delete state.chatByContext[ctxKey];
        sessionStorage.setItem('rx_chat_by_context_v6', JSON.stringify(state.chatByContext));
        renderChatThread();
    });

    async function refreshSuggestedQuestions(paperId) {
        if (!suggestionsBox) return;
        try {
            const data = await apiRequest(`/api/chat/suggested-questions?paper_id=${encodeURIComponent(paperId || '')}`);
            suggestionsBox.innerHTML = (data.questions || []).slice(0, 4).map(q =>
                `<button type="button" class="quick-q-btn">${escapeHtml(q)}</button>`
            ).join('');
            suggestionsBox.querySelectorAll('.quick-q-btn').forEach(btn => {
                btn.addEventListener('click', () => {
                    if (state.isChatBusy) return;
                    sendChatQuestion(btn.innerText);
                });
            });
        } catch {}
    }

    async function sendChatQuestion(question) {
        const mode = chatModeSelect?.value || 'individual';
        const selectedPid = paperSelect?.value;
        if (mode === 'individual' && !selectedPid) {
            appendErrorBubble(question, 'Please select a paper first to ask questions about it.');
            return;
        }

        const ctxKey = getActiveChatContextKey();
        const historyList = state.chatByContext[ctxKey] || [];

        state.isChatBusy = true;
        setChatLoading(true);
        appendUserBubble(question);

        const loadingEl = appendLoadingBubble();
        try {
            const data = await apiRequest('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question,
                    mode,
                    paper_ids: mode === 'individual' ? [selectedPid] : [],
                    history: historyList.slice(-6).map(m => ({ role: m.role, content: m.content }))
                })
            });
            loadingEl.remove();
            appendAiBubble(data);

            historyList.push({ role: 'user', content: question });
            historyList.push({ role: 'assistant', content: data.answer || '', payload: data });
            state.chatByContext[ctxKey] = historyList;
            sessionStorage.setItem('rx_chat_by_context_v6', JSON.stringify(state.chatByContext));
        } catch (err) {
            loadingEl.remove();
            appendErrorBubble(question, err.message);
        } finally {
            state.isChatBusy = false;
            setChatLoading(false);
            chatInput?.focus();
        }
    }

    function setChatLoading(busy) {
        if (btnSendChat) btnSendChat.disabled = busy;
        if (chatInput) chatInput.disabled = busy;
        chatSendIcon?.classList.toggle('d-none', busy);
        chatSendSpinner?.classList.toggle('d-none', !busy);
    }

    function appendUserBubble(text) {
        const div = document.createElement('div');
        div.className = 'chat-msg chat-msg-user';
        div.innerText = text;
        chatHistoryBox.appendChild(div);
        chatHistoryBox.scrollTop = chatHistoryBox.scrollHeight;
    }

    function appendLoadingBubble() {
        const div = document.createElement('div');
        div.className = 'chat-msg chat-msg-ai';
        div.innerHTML = `<span class="spinner-border spinner-border-sm text-primary me-2"></span><span class="small text-muted">Generating answer...</span>`;
        chatHistoryBox.appendChild(div);
        chatHistoryBox.scrollTop = chatHistoryBox.scrollHeight;
        return div;
    }

    function appendErrorBubble(origQ, msg) {
        const div = document.createElement('div');
        div.className = 'chat-msg chat-msg-ai border-danger bg-danger-subtle';
        div.innerHTML = `<div class="small text-danger fw-semibold mb-2">${escapeHtml(msg)}</div>`;
        const retry = document.createElement('button');
        retry.type = 'button';
        retry.className = 'btn btn-sm btn-outline-danger';
        retry.innerHTML = '<i class="bi bi-arrow-clockwise me-1"></i> Retry';
        retry.addEventListener('click', () => sendChatQuestion(origQ));
        div.appendChild(retry);
        chatHistoryBox.appendChild(div);
        chatHistoryBox.scrollTop = chatHistoryBox.scrollHeight;
    }

    function appendAiBubble(data) {
        const isGen = data.mode === 'general';
        const pillCls = isGen ? 'chat-mode-general' : 'chat-mode-grounded';
        const modeLabel = isGen ? 'General Assistant' : 'Selected Paper';
        const ptsHtml = Array.isArray(data.key_points) && data.key_points.length
            ? `<div class="fw-bold small mt-2 mb-1">Key Points</div><ul class="small mb-1 ps-3">${data.key_points.map(p => `<li>${escapeHtml(p)}</li>`).join('')}</ul>`
            : '';
        const exHtml = data.example
            ? `<div class="fw-bold small mt-2 mb-1">Example</div><div class="small text-secondary">${escapeHtml(data.example)}</div>`
            : '';
        const evHtml = Array.isArray(data.evidence) && data.evidence.length
            ? `<div class="fw-bold small mt-2 mb-1">Citations</div>${data.evidence.map(e => `<div class="small text-muted mb-1">[Page ${escapeHtml(e.page_number)}, ${escapeHtml(e.section_name)}] "${escapeHtml(e.quote)}"</div>`).join('')}`
            : '';
        const srcHtml = Array.isArray(data.sources) && data.sources.length
            ? `<div class="mt-2 pt-1 border-top small text-muted"><strong>Source:</strong> ${escapeHtml(data.paper_title || data.paper_id)} (${data.sources.map(s => `p.${escapeHtml(s.page_number)}`).join(', ')})</div>`
            : '';

        const plainCopy = [
            data.answer,
            ...(data.key_points || []),
            data.example || ''
        ].filter(Boolean).join('\n\n');

        const div = document.createElement('div');
        div.className = 'chat-msg chat-msg-ai';
        div.innerHTML = `
            <span class="chat-mode-pill ${pillCls}">${escapeHtml(modeLabel)}</span>
            <div><strong>${isGen ? 'Explanation' : 'Answer'}</strong><div class="mt-1">${escapeHtml(data.answer)}</div></div>
            ${ptsHtml}${exHtml}${evHtml}${srcHtml}
            <div class="d-flex justify-content-end mt-2">
                <button type="button" class="btn btn-link btn-sm p-0 text-muted text-decoration-none copy-btn"><i class="bi bi-clipboard me-1"></i>Copy answer</button>
            </div>`;
        div.querySelector('.copy-btn')?.addEventListener('click', (e) => {
            navigator.clipboard.writeText(plainCopy);
            e.currentTarget.innerHTML = '<i class="bi bi-check2 text-success me-1"></i>Copied';
        });
        chatHistoryBox.appendChild(div);
        chatHistoryBox.scrollTop = chatHistoryBox.scrollHeight;
    }

    function renderChatThread() {
        if (!chatHistoryBox) return;
        const mode = chatModeSelect?.value || 'individual';
        const ctxKey = getActiveChatContextKey();
        const msgs = state.chatByContext[ctxKey] || [];

        if (!msgs.length) {
            chatHistoryBox.innerHTML = mode === 'general'
                ? `<div class="chat-msg chat-msg-ai"><span class="chat-mode-pill chat-mode-general">General Assistant</span><div>Ask conceptual scientific questions. Responses in this mode do not cite specific papers.</div></div>`
                : `<div class="chat-msg chat-msg-ai"><span class="chat-mode-pill chat-mode-grounded">Selected Paper</span><div>Ask a question about the currently selected paper. Answers are grounded strictly in this paper.</div></div>`;
            return;
        }
        chatHistoryBox.innerHTML = '';
        msgs.forEach(m => {
            if (m.role === 'user') appendUserBubble(m.content);
            else appendAiBubble(m.payload || { mode, answer: m.content });
        });
    }
}

function downloadTextFile(filename, content) {
    const blob = new Blob([content], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
}

function formatIndividualSummaryMarkdown(data) {
    const info = data.paper_metadata || {};
    const lines = [
        `# ${info.title || data.paper_id}`,
        `**Source Coverage:** ${data.source_label || info.text_coverage || ''} | **Study Type:** ${info.study_type || 'N/A'} | **Citation:** ${info.author_year || ''} | **ID:** ${data.paper_id} | **Date:** ${info.publication_dates_detail || info.publication_date || ''}`,
        `\n## Executive Summary\n${data.executive_summary || ''}`
    ];
    (data.sections || []).forEach(sec => {
        lines.push(`\n## ${sec.title}`);
        if (sec.kind === 'models_table') {
            (sec.content || []).forEach(m => lines.push(`- **${m.name}** (${m.purpose || ''}): ${m.why_used || m.details || ''}`));
        } else if (sec.kind === 'limitations') {
            const lim = sec.content || {};
            if (lim.author_reported?.length) {
                lines.push('**Author-Reported Limitations:**');
                lim.author_reported.forEach(x => lines.push(`- ${x}`));
            }
            if (lim.evidence_supported?.length) {
                lines.push('**Interpretation / Scope Observations:**');
                lim.evidence_supported.forEach(x => lines.push(`- ${x}`));
            }
        } else if (Array.isArray(sec.content)) {
            sec.content.forEach(item => lines.push(`- ${item}`));
        } else {
            lines.push(String(sec.content || ''));
        }
    });
    return lines.join('\n');
}

// ---------------------------------------------------------------------------
// 4. SYSTEMATIC LITERATURE REVIEW CONTROLLER
// ---------------------------------------------------------------------------
async function initLiteraturePage() {
    const topicLabel = document.getElementById('litTopicLabel');
    const countBadge = document.getElementById('litPaperCountBadge');
    const spinner = document.getElementById('litSpinner');
    const emptyBox = document.getElementById('litEmptyBox');
    const errorBox = document.getElementById('litErrorBox');
    const errorText = document.getElementById('litErrorText');
    const tocCard = document.getElementById('litTocCard');
    const reportCard = document.getElementById('litReportCard');
    const btnRefresh = document.getElementById('btnRefreshReview');
    const btnRetry = document.getElementById('btnRetryLit');
    const btnPdf = document.getElementById('btnDownloadReviewPDF');
    const btnMd = document.getElementById('btnDownloadReviewMD');

    const selectedPapers = getSelectedPaperObjects();
    const selectedIds = selectedPapers.map(p => getPaperId(p)).filter(Boolean);
    const topic = state.activeTopic || (state.uploadedPaper ? state.uploadedPaper.title : '');

    if (topicLabel) topicLabel.innerText = topic ? `"${topic}"` : 'Selected Studies';
    if (countBadge) countBadge.innerText = `${selectedIds.length} Selected Paper(s)`;

    if (!selectedIds.length) {
        emptyBox?.classList.remove('d-none');
        return;
    }

    const effectiveTopic = topic || 'Selected Research Literature';
    const exportParams = `query=${encodeURIComponent(effectiveTopic)}&paper_ids=${encodeURIComponent(selectedIds.join(','))}&top_k=${selectedIds.length}`;
    if (btnPdf) btnPdf.href = `/api/literature-review/pdf?${exportParams}`;
    if (btnMd) btnMd.href = `/api/literature-review/markdown?${exportParams}`;

    await loadReview(false);
    btnRefresh?.addEventListener('click', () => loadReview(true));
    btnRetry?.addEventListener('click', () => loadReview(true));

    async function loadReview(force) {
        errorBox?.classList.add('d-none');
        emptyBox?.classList.add('d-none');
        tocCard?.classList.add('d-none');
        reportCard?.classList.add('d-none');
        spinner?.classList.remove('d-none');
        try {
            const data = await apiRequest('/api/literature-review', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    query: effectiveTopic,
                    paper_ids: selectedIds,
                    top_k: selectedIds.length,
                    force_refresh: force
                })
            });
            renderReview(data);
        } catch (err) {
            if (errorText) errorText.innerText = err.message;
            updateServiceBadge('litServiceBadge', { status: 'FAILED', fallback_used: false });
            errorBox?.classList.remove('d-none');
        } finally {
            spinner?.classList.add('d-none');
        }
    }

    function renderReview(rev) {
        tocCard?.classList.remove('d-none');
        reportCard?.classList.remove('d-none');
        if (countBadge) countBadge.innerText = `${rev.papers_reviewed_count} Paper(s) Analyzed`;

        const typeBadge = document.getElementById('litReviewTypeBadge');
        if (typeBadge) typeBadge.innerText = rev.review_type || 'Selected-Paper Literature Review';
        updateServiceBadge('litServiceBadge', rev.provider_telemetry);
        document.getElementById('litReportTitle').innerText = rev.title;
        document.getElementById('litReportMeta').innerText =
            `Generated: ${rev.generated_date} • Studies Reviewed: ${rev.papers_reviewed_count}`;

        const scopeEl = document.getElementById('litReviewScope');
        if (scopeEl) {
            if (rev.review_scope) {
                scopeEl.innerText = rev.review_scope;
                scopeEl.classList.remove('d-none');
            } else {
                scopeEl.classList.add('d-none');
            }
        }
        document.getElementById('litExecSummary').innerText = rev.executive_summary || '';

        const tocEntries = [];
        const sectionHtmlParts = [];

        (rev.sections || []).forEach(sec => {
            const domId = `sec_${sec.key}`;
            tocEntries.push([domId, sec.title]);

            let bodyHtml = '';
            if (sec.kind === 'studies') {
                bodyHtml = (sec.content || []).map(st => {
                    const srcBadgeCls = st.source_mode === 'pdf_fulltext'
                        ? 'bg-success-subtle text-success border border-success-subtle'
                        : 'bg-warning-subtle text-dark border border-warning-subtle';
                    return `
                    <div class="study-card">
                        <div class="d-flex justify-content-between align-items-start flex-wrap gap-1 mb-1">
                            <div class="fw-bold text-dark">${escapeHtml(st.title)} (${escapeHtml(st.author_year || st.year)})</div>
                            <div class="d-flex flex-wrap gap-1">
                                ${st.study_type ? `<span class="badge bg-info-subtle text-dark border">${escapeHtml(st.study_type)}</span>` : ''}
                                <span class="badge ${srcBadgeCls}">${escapeHtml(st.source_label || (st.source_mode === 'pdf_fulltext' ? 'Full PDF' : 'Abstract Only'))}</span>
                                <span class="badge ${st.is_uploaded ? 'bg-primary' : 'bg-light text-dark border'}">${st.is_uploaded ? 'Uploaded PDF' : escapeHtml(st.paper_id)}</span>
                            </div>
                        </div>
                        <div class="small text-muted mb-2">
                            ${escapeHtml(st.authors)}${st.publication_dates ? ` &bull; ${escapeHtml(st.publication_dates)}` : ''}
                        </div>
                        <ul class="small mb-0 ps-3">
                            ${st.research_problem ? `<li><strong>Research Task &amp; Problem:</strong> ${escapeHtml(st.research_problem)}</li>` : ''}
                            ${st.methodology ? `<li><strong>Methodology:</strong> ${escapeHtml(st.methodology)}</li>` : ''}
                            ${st.dataset_and_setup ? `<li><strong>Dataset &amp; Experimental Setup:</strong> ${escapeHtml(st.dataset_and_setup)}</li>` : ''}
                            ${st.models ? `<li><strong>Models / Approaches:</strong> ${escapeHtml(st.models)}</li>` : ''}
                            ${st.experiments_and_results ? `<li><strong>Experiments &amp; Results:</strong> ${escapeHtml(st.experiments_and_results)}</li>` : ''}
                            ${st.discrepancies ? `<li><strong>Source Verification Notes:</strong> ${escapeHtml(st.discrepancies)}</li>` : ''}
                            ${st.limitations ? `<li><strong>Limitations:</strong> ${escapeHtml(st.limitations)}</li>` : ''}
                        </ul>
                    </div>`;
                }).join('');
            } else if (sec.kind === 'comparison_table') {
                bodyHtml = `
                    <div class="table-responsive">
                        <table class="table table-sm table-bordered table-striped align-middle mb-0 rx-comparison-table">
                            <thead class="table-dark">
                                <tr>
                                    <th>Paper</th>
                                    <th>Year</th>
                                    <th>Study Type</th>
                                    <th>Research Task</th>
                                    <th>Dataset</th>
                                    <th>Dataset Size</th>
                                    <th>Classes</th>
                                    <th>Models</th>
                                    <th>Experimental Setup</th>
                                    <th>Metrics</th>
                                    <th>Main Results</th>
                                    <th>Limitations</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${(sec.content || []).map(r => `
                                    <tr>
                                        <td class="fw-semibold">${escapeHtml(r.paper)}</td>
                                        <td>${escapeHtml(r.year)}</td>
                                        <td>${escapeHtml(r.study_type || '')}</td>
                                        <td>${escapeHtml(r.research_task || r.research_problem || '')}</td>
                                        <td>${escapeHtml(r.dataset || '')}</td>
                                        <td>${escapeHtml(r.dataset_size || '')}</td>
                                        <td>${escapeHtml(r.classes || '')}</td>
                                        <td>${escapeHtml(r.models || r.method || '')}</td>
                                        <td>${escapeHtml(r.experimental_setup || '')}</td>
                                        <td>${escapeHtml(r.metrics || '')}</td>
                                        <td>${escapeHtml(r.main_results || r.main_findings || '')}</td>
                                        <td>${escapeHtml(r.limitations || '')}</td>
                                    </tr>`).join('')}
                            </tbody>
                        </table>
                    </div>`;
            } else if (sec.kind === 'references') {
                bodyHtml = `<ul class="mb-0">${(sec.content || []).map(r =>
                    r.url
                        ? `<li><a href="${escapeHtml(r.url)}" target="_blank">${escapeHtml(r.citation)}</a></li>`
                        : `<li>${escapeHtml(r.citation)}</li>`
                ).join('')}</ul>`;
            } else if (sec.kind === 'list') {
                bodyHtml = renderListItems(sec.content, false);
            } else {
                bodyHtml = `<p class="small mb-0">${escapeHtml(sec.content)}</p>`;
            }

            if (bodyHtml) {
                sectionHtmlParts.push(`<div class="academic-section" id="${domId}"><h6>${escapeHtml(sec.title)}</h6>${bodyHtml}</div>`);
            }
        });

        document.getElementById('litTocLinks').innerHTML = tocEntries.map(([id, lbl]) => `<a href="#${id}">${escapeHtml(lbl)}</a>`).join('');
        document.getElementById('litSectionsContainer').innerHTML = sectionHtmlParts.join('');
    }
}

document.addEventListener('DOMContentLoaded', () => {
    const path = window.location.pathname;
    if (path === '/' || path.includes('index')) initHomePage();
    else if (path.includes('search')) initSearchPage();
    else if (path.includes('summary')) initSummaryPage();
    else if (path.includes('literature')) initLiteraturePage();
});
