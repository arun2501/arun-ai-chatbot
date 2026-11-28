/**
 * app.js
 * Frontend controller for Arunkumar K R's Personal AI Chatbot.
 * Features:
 * - Markdown rendering via marked.js
 * - Speech-to-Text (Voice input) via Web Speech API
 * - Text-to-Speech (Read aloud) via browser synthesis
 * - One-click Live Portfolio Sync (/api/sync)
 * - Persistent local storage for optional Free API keys (Groq/Gemini)
 * - Dynamic follow-up chips & quick prompt injection
 */

class ArunAIChat {
    constructor() {
        this.chatMessages = document.getElementById('chatMessages');
        this.welcomeHero = document.getElementById('welcomeHero');
        this.typingIndicator = document.getElementById('typingIndicator');
        this.userInput = document.getElementById('userInput');
        this.sendBtn = document.getElementById('sendBtn');
        this.micBtn = document.getElementById('micBtn');
        this.syncBtn = document.getElementById('syncBtn');
        this.toastNotification = document.getElementById('toastNotification');

        this.recognition = null;
        this.isRecording = false;
        this.history = this.loadHistory();
        this.conversationSummary = this.loadSummary();
        this.lastCompactedTurn = parseInt(sessionStorage.getItem('arun_last_compacted_turn') || '0', 10);

        this.init();
    }

    loadHistory() {
        try {
            const raw = sessionStorage.getItem('arun_chat_history');
            return raw ? JSON.parse(raw) : [];
        } catch (e) {
            return [];
        }
    }

    saveHistory() {
        try {
            // Preserve full visible conversation for UI and refresh (capped at 200 items for storage safety)
            const preserved = this.history.length > 200 ? this.history.slice(-200) : this.history;
            sessionStorage.setItem('arun_chat_history', JSON.stringify(preserved));
        } catch (e) {}
    }

    loadSummary() {
        try {
            return sessionStorage.getItem('arun_chat_summary') || '';
        } catch (e) {
            return '';
        }
    }

    saveSummary() {
        try {
            sessionStorage.setItem('arun_chat_summary', this.conversationSummary || '');
        } catch (e) {}
    }

    getCompleteTurns() {
        // A complete turn consists of one user message and the corresponding assistant response
        const turns = [];
        let currentUserMsg = null;
        for (const msg of this.history) {
            if (msg.role === 'user') {
                currentUserMsg = msg;
            } else if (msg.role === 'assistant' && currentUserMsg) {
                turns.push({
                    user: currentUserMsg,
                    assistant: msg
                });
                currentUserMsg = null;
            }
        }
        return turns;
    }

    getRecentTurns(maxTurns = 4) {
        // Layer B: Keep only the latest 4 complete turns as actual messages in chronological order
        const completeTurns = this.getCompleteTurns();
        const recent = completeTurns.slice(-maxTurns);
        const flattened = [];
        for (const turn of recent) {
            flattened.push({ role: 'user', content: turn.user.content });
            flattened.push({ role: 'assistant', content: turn.assistant.content });
        }
        return flattened;
    }

    compactOlderTurns(evictedTurns) {
        // Layer A: Compact older conversation turns into a factual summary without any LLM calls
        if (!evictedTurns || evictedTurns.length === 0) return;

        let summaryParts = [];
        if (this.conversationSummary) {
            summaryParts.push(this.conversationSummary);
        } else {
            // Record original first question asked by the user
            const firstTurn = evictedTurns[0];
            if (firstTurn && firstTurn.user && firstTurn.user.content) {
                const firstQ = firstTurn.user.content.trim().slice(0, 120);
                summaryParts.push(`Earlier, the user first asked about: "${firstQ}".`);
            }
        }

        const entityCatalog = [
            { name: "Smart e-PDS (Ration System)", regex: /\b(epds|ration|pds|public distribution)\b/i },
            { name: "IoT Pulse Nebulizer (APN)", regex: /\b(nebulizer|apn|pulse|asthma|isti)\b/i },
            { name: "Elysium Technologies Internship (Asset Management)", regex: /\b(elysium|asset management|asset)\b/i },
            { name: "Reccsar Internship", regex: /\b(reccsar)\b/i },
            { name: "Fruit Health Analysis (MMCNN)", regex: /\b(fruit|mmcnn|spectral)\b/i },
            { name: "Education & CGPA (Velammal College)", regex: /\b(college|btech|cgpa|velammal|vcet|10th|12th|sslc|hsc)\b/i },
            { name: "IEEE Research Publications", regex: /\b(ieee|paper|papers|publication|xplore)\b/i },
            { name: "Technical Skills (Java/Spring/React)", regex: /\b(skill|skills|java|spring|react|python)\b/i },
            { name: "Contact & Resume", regex: /\b(contact|hire|email|phone|resume|cv)\b/i }
        ];

        for (const turn of evictedTurns) {
            const uText = (turn.user && turn.user.content) ? turn.user.content.trim() : "";
            const aText = (turn.assistant && turn.assistant.content) ? turn.assistant.content.trim() : "";
            const combined = `${uText} ${aText}`;

            const foundEntities = entityCatalog
                .filter(e => e.regex.test(combined))
                .map(e => e.name);

            const uShort = uText.length > 80 ? uText.slice(0, 77) + "..." : uText;
            if (foundEntities.length > 0) {
                const entityList = foundEntities.join(", ");
                summaryParts.push(`Discussed ${entityList} (User asked: "${uShort}").`);
            } else if (uShort) {
                summaryParts.push(`User asked: "${uShort}".`);
            }
        }

        // Cap conversation summary at maximum 300 tokens (~1200 characters)
        let joined = summaryParts.join(" ");
        if (joined.length > 1200) {
            const head = joined.slice(0, 400);
            const tail = joined.slice(-700);
            joined = `${head} ... ${tail}`;
        }

        this.conversationSummary = joined;
        this.saveSummary();
    }

    clearChat() {
        this.history = [];
        this.conversationSummary = '';
        this.lastCompactedTurn = 0;
        try {
            sessionStorage.removeItem('arun_chat_history');
            sessionStorage.removeItem('arun_chat_summary');
            sessionStorage.removeItem('arun_last_compacted_turn');
        } catch (e) {}

        if (this.chatMessages) {
            this.chatMessages.innerHTML = '';
            if (this.welcomeHero) {
                this.welcomeHero.style.display = 'block';
                this.chatMessages.appendChild(this.welcomeHero);
            }
        }
    }

    restoreHistory() {
        if (this.history && this.history.length > 0) {
            if (this.welcomeHero) {
                this.welcomeHero.style.display = 'none';
            }
            this.history.forEach(item => {
                if (item.role === 'user') {
                    this.appendUserMessage(item.content);
                } else if (item.role === 'assistant') {
                    this.appendBotMessage({
                        answer: item.content,
                        engine: item.engine,
                        sources: item.sources,
                        suggested_chips: item.suggested_chips
                    });
                }
            });
            this.scrollToBottom();
        }
    }

    init() {
        this.setupEventListeners();
        this.setupSpeechRecognition();
        this.restoreHistory();

        // Dismiss the initial clean loader overlay once chat is ready
        const appLoader = document.getElementById('appLoader');
        if (appLoader) {
            appLoader.classList.add('hidden');
            setTimeout(() => {
                try { appLoader.remove(); } catch (e) {}
            }, 350);
        }

        // Auto focus input on desktop only (prevents unwanted mobile keyboard pop-up)
        if (this.userInput && window.innerWidth > 640) {
            this.userInput.focus();
        }
        // Ensure window never scrolls inside iframe (header is locked at top)
        window.scrollTo(0, 0);
        window.addEventListener('scroll', () => {
            if (window.scrollY !== 0 || window.scrollX !== 0) {
                window.scrollTo(0, 0);
            }
        }, { passive: true });
    }

    setupEventListeners() {
        // Handle mobile virtual keyboard adjustments
        if (window.visualViewport) {
            window.visualViewport.addEventListener('resize', () => {
                this.scrollToBottom();
            });
        }

        this.userInput.addEventListener('focus', () => {
            setTimeout(() => {
                this.scrollToBottom();
            }, 120);
        });

        // Send button click
        this.sendBtn.addEventListener('click', () => this.sendMessage());

        // Textarea keyboard listener (Enter sends, Shift+Enter adds newline)
        this.userInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendMessage();
            }
        });

        // Auto-expand textarea as user types without jitter
        this.userInput.addEventListener('input', () => {
            if (!this.userInput.value.trim()) {
                this.userInput.style.height = '';
            } else {
                this.userInput.style.height = 'auto';
                this.userInput.style.height = Math.min(this.userInput.scrollHeight, 80) + 'px';
            }
        });

        // Quick prompt chips in Welcome box
        document.querySelectorAll('.prompt-chip').forEach(chip => {
            chip.addEventListener('click', () => {
                const prompt = chip.getAttribute('data-prompt');
                if (prompt) {
                    this.userInput.value = prompt;
                    this.sendMessage();
                }
            });
        });

        // Live Portfolio Sync button
        if (this.syncBtn) {
            this.syncBtn.addEventListener('click', () => this.syncPortfolio());
        }
    }

    sendMessage() {
        const text = this.userInput.value.trim();
        if (!text) return;

        // Hide welcome hero on first message
        if (this.welcomeHero) {
            this.welcomeHero.style.display = 'none';
        }

        // Render user message bubble
        this.appendUserMessage(text);
        this.userInput.value = '';
        this.userInput.style.height = '';

        // Check if compaction is needed on older turns before adding this new user turn
        const priorTurns = this.getCompleteTurns();
        if (priorTurns.length > 4) {
            const evictUpTo = priorTurns.length - 4;
            if (evictUpTo > this.lastCompactedTurn) {
                const evicted = priorTurns.slice(this.lastCompactedTurn, evictUpTo);
                this.compactOlderTurns(evicted);
                this.lastCompactedTurn = evictUpTo;
                try {
                    sessionStorage.setItem('arun_last_compacted_turn', this.lastCompactedTurn.toString());
                } catch (e) {}
            }
        }

        // Layer B: Extract recent conversation (latest 4 complete turns)
        const recentHistory = this.getRecentTurns(4);

        // Save current user message to full visible history
        this.history.push({ role: 'user', content: text });
        this.saveHistory();

        // Show typing indicator
        this.showTyping(true);
        this.scrollToBottom();

        const scriptRoot = window.$SCRIPT_ROOT || '';
        const predictUrl = `${scriptRoot}/predict`;

        fetch(predictUrl, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: text,
                conversation_summary: this.conversationSummary,
                history: recentHistory
            })
        })
        .then(res => {
            if (!res.ok) throw new Error(`HTTP error ${res.status}`);
            return res.json();
        })
        .then(data => {
            this.showTyping(false);
            this.appendBotMessage(data);

            // Record assistant answer in session history for multi-turn follow-ups
            this.history.push({
                role: 'assistant',
                content: data.answer || '',
                engine: data.engine,
                sources: data.sources,
                suggested_chips: data.suggested_chips
            });
            this.saveHistory();

            // Check if completing this turn triggered need for compaction
            const updatedCompleteTurns = this.getCompleteTurns();
            if (updatedCompleteTurns.length > 4) {
                const evictUpTo = updatedCompleteTurns.length - 4;
                if (evictUpTo > this.lastCompactedTurn) {
                    const evicted = updatedCompleteTurns.slice(this.lastCompactedTurn, evictUpTo);
                    this.compactOlderTurns(evicted);
                    this.lastCompactedTurn = evictUpTo;
                    try {
                        sessionStorage.setItem('arun_last_compacted_turn', this.lastCompactedTurn.toString());
                    } catch (e) {}
                }
            }

            this.scrollToBottom();
        })
        .catch(err => {
            console.error('Chat error:', err);
            this.showTyping(false);
            this.appendBotMessage({
                answer: "I experienced a brief connection error. However, you can reach Arun directly at **krarun2504@gmail.com** or **+91 8778588180**!",
                engine: "Fallback",
                sources: [],
                suggested_chips: ["📞 How to Contact Arunkumar", "📄 Download CV"]
            });
            this.scrollToBottom();
        });
    }

    appendUserMessage(text) {
        const row = document.createElement('div');
        row.className = 'message-row user-row';

        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        bubble.textContent = text;

        row.appendChild(bubble);
        this.chatMessages.appendChild(row);
    }

    appendBotMessage(data) {
        const row = document.createElement('div');
        row.className = 'message-row bot-row';

        // Bot mini avatar
        const avatar = document.createElement('img');
        avatar.className = 'bot-avatar-mini';
        avatar.src = '/static/images/arun1.jpg';
        avatar.alt = 'Arun AI';
        avatar.onerror = () => { avatar.src = 'https://ui-avatars.com/api/?name=Arun+Kumar&background=0082ca&color=fff'; };

        const contentCol = document.createElement('div');
        contentCol.style.display = 'flex';
        contentCol.style.flexDirection = 'column';
        contentCol.style.width = '100%';

        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';

        // Render Markdown safely
        let rawHtml = '';
        if (window.marked && typeof window.marked.parse === 'function') {
            rawHtml = window.marked.parse(data.answer || '');
        } else {
            rawHtml = (data.answer || '').replace(/\n/g, '<br>');
        }
        bubble.innerHTML = rawHtml;

        // Ensure all external links open in new tab
        bubble.querySelectorAll('a').forEach(a => {
            a.setAttribute('target', '_blank');
            a.setAttribute('rel', 'noopener noreferrer');
        });

        // Bot meta bar (actions only)
        const metaBar = document.createElement('div');
        metaBar.className = 'bot-meta-bar';

        const actions = document.createElement('div');
        actions.className = 'message-actions';

        // Copy button
        const copyBtn = document.createElement('button');
        copyBtn.className = 'msg-action-btn';
        copyBtn.title = 'Copy Answer';
        copyBtn.innerHTML = '<i class="bi bi-clipboard"></i>';
        copyBtn.addEventListener('click', () => {
            navigator.clipboard.writeText(data.answer).then(() => {
                copyBtn.innerHTML = '<i class="bi bi-check2" style="color: #10b981;"></i>';
                setTimeout(() => { copyBtn.innerHTML = '<i class="bi bi-clipboard"></i>'; }, 2000);
            });
        });
        actions.appendChild(copyBtn);

        // Text-to-Speech Read Aloud button
        if ('speechSynthesis' in window) {
            const ttsBtn = document.createElement('button');
            ttsBtn.className = 'msg-action-btn';
            ttsBtn.title = 'Read Aloud (Voice)';
            ttsBtn.innerHTML = '<i class="bi bi-volume-up"></i>';
            ttsBtn.addEventListener('click', () => {
                window.speechSynthesis.cancel();
                // Strip markdown formatting for cleaner speech
                const cleanSpeech = (data.answer || '').replace(/[\#\*\_\`\[\]\(\)]/g, ' ');
                const utterance = new SpeechSynthesisUtterance(cleanSpeech);
                utterance.rate = 1.0;
                window.speechSynthesis.speak(utterance);
            });
            actions.appendChild(ttsBtn);
        }

        metaBar.appendChild(actions);
        bubble.appendChild(metaBar);
        contentCol.appendChild(bubble);

        // Render suggested follow-up chips if present
        if (data.suggested_chips && data.suggested_chips.length > 0) {
            const chipsRow = document.createElement('div');
            chipsRow.className = 'followup-chips-row';

            data.suggested_chips.forEach(chipText => {
                const chip = document.createElement('button');
                chip.className = 'followup-chip';
                chip.textContent = chipText;
                chip.addEventListener('click', () => {
                    this.userInput.value = chipText;
                    this.sendMessage();
                });
                chipsRow.appendChild(chip);
            });
            contentCol.appendChild(chipsRow);
        }

        row.appendChild(avatar);
        row.appendChild(contentCol);
        this.chatMessages.appendChild(row);
    }

    showTyping(show) {
        if (this.typingIndicator) {
            this.typingIndicator.style.display = show ? 'flex' : 'none';
        }
    }

    scrollToBottom() {
        if (this.chatMessages) {
            setTimeout(() => {
                this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
            }, 50);
        }
    }

    setupSpeechRecognition() {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) {
            if (this.micBtn) this.micBtn.style.display = 'none';
            return;
        }

        this.recognition = new SpeechRecognition();
        this.recognition.continuous = false;
        this.recognition.interimResults = false;
        this.recognition.lang = 'en-US';

        this.recognition.onstart = () => {
            this.isRecording = true;
            this.micBtn.classList.add('recording');
        };

        this.recognition.onend = () => {
            this.isRecording = false;
            this.micBtn.classList.remove('recording');
        };

        this.recognition.onresult = (event) => {
            const transcript = event.results[0][0].transcript;
            if (transcript) {
                this.userInput.value = transcript;
                this.sendMessage();
            }
        };

        this.micBtn.addEventListener('click', () => {
            if (this.isRecording) {
                this.recognition.stop();
            } else {
                this.recognition.start();
            }
        });
    }

    syncPortfolio() {
        const icon = this.syncBtn.querySelector('i');
        if (icon) icon.classList.add('spin');

        const scriptRoot = window.$SCRIPT_ROOT || '';
        fetch(`${scriptRoot}/api/sync`, { method: 'POST' })
        .then(res => res.json())
        .then(data => {
            if (icon) icon.classList.remove('spin');
            this.showToast('✓ Successfully refreshed live info from krarun-portfolio.netlify.app!');
        })
        .catch(err => {
            if (icon) icon.classList.remove('spin');
            this.showToast('⚠ Live sync notice: using current indexed knowledge.');
        });
    }

    showToast(msg) {
        if (!this.toastNotification) return;
        this.toastNotification.textContent = msg;
        this.toastNotification.style.display = 'block';
        setTimeout(() => {
            this.toastNotification.style.display = 'none';
        }, 4000);
    }
}

// Initialize on DOM load
document.addEventListener('DOMContentLoaded', () => {
    window.arunChat = new ArunAIChat();
    // Notify host portfolio iframe that chatbot UI has fully loaded
    try {
        window.parent.postMessage({ type: 'CHATBOT_READY' }, '*');
    } catch (e) {}
});
