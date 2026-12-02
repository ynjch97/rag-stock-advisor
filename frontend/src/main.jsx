import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ArrowUp, ChartNoAxesCombined, Check, Copy, LoaderCircle, Plus, Square } from 'lucide-react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import './styles.css';

function Message({ message }) {
    const [copied, setCopied] = useState(false);
    const timer = useRef(null);
    useEffect(() => () => clearTimeout(timer.current), []);

    async function copyAnswer() {
        try {
            await navigator.clipboard.writeText(message.content);
            setCopied(true);
            timer.current = setTimeout(() => setCopied(false), 1600);
        } catch {
            setCopied(false);
        }
    }

    if (message.role === 'user') {
        return <article className="user-message" aria-label="사용자 질문"><div>{message.content}</div></article>;
    }

    return (
        <article className="assistant-message" aria-label="Stock Advisor 응답">
            <div className="assistant-label"><ChartNoAxesCombined size={15} strokeWidth={1.8} />Stock Advisor</div>
            {message.status === 'pending' ? (
                <div className="typing-indicator" role="status" aria-label="응답 생성 중">
                    <span /><span /><span />
                </div>
            ) : (
                <>
                    <div className={`markdown ${message.status === 'error' ? 'message-error' : ''}`}>
                        <Markdown remarkPlugins={[remarkGfm]} skipHtml components={{
                            a: ({ children, href }) => <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>,
                            img: ({ alt }) => <span>{alt}</span>,
                            table: ({ children }) => <div className="table-scroll"><table>{children}</table></div>,
                        }}>{message.content}</Markdown>
                    </div>
                    {message.status === 'completed' && (
                        <button className="copy-button" type="button" onClick={copyAnswer}
                            title={copied ? '복사됨' : '응답 복사'} aria-label={copied ? '복사됨' : '응답 복사'}>
                            {copied ? <Check size={16} /> : <Copy size={16} />}
                        </button>
                    )}
                </>
            )}
        </article>
    );
}

function App() {
    const [messages, setMessages] = useState([]);
    const [draft, setDraft] = useState('');
    const [phase, setPhase] = useState('idle');
    const [error, setError] = useState('');
    const phaseRef = useRef('idle');
    const active = useRef(null);
    const input = useRef(null);
    const thread = useRef(null);
    const followBottom = useRef(true);

    function changePhase(value) {
        phaseRef.current = value;
        setPhase(value);
    }

    useLayoutEffect(() => {
        input.current.style.height = 'auto';
        input.current.style.height = `${Math.min(input.current.scrollHeight, 160)}px`;
    }, [draft]);

    useLayoutEffect(() => {
        if (followBottom.current) thread.current.scrollTop = thread.current.scrollHeight;
    }, [messages, phase]);

    useEffect(() => {
        function cancelOnLeave() {
            if (active.current) navigator.sendBeacon(`/api/chat/${active.current.id}/stop`);
        }
        window.addEventListener('pagehide', cancelOnLeave);
        return () => window.removeEventListener('pagehide', cancelOnLeave);
    }, []);

    function finish(request, result) {
        if (active.current !== request) return;
        const status = result.status;
        const content = status === 'completed' ? result.answer
            : status === 'stopped' ? '응답을 중지했습니다.'
            : result.error || '연결에 문제가 생겼습니다. 잠시 후 다시 전송해 주세요.';
        setMessages(previous => previous.map(message => message.id === request.assistantId
            ? { ...message, content, status } : message));
        active.current = null;
        changePhase('idle');
        input.current.focus();
    }

    async function sendQuestion() {
        const question = draft.trim();
        if (!question || phaseRef.current !== 'idle') return;
        const request = { id: crypto.randomUUID(), assistantId: crypto.randomUUID(), controller: new AbortController() };
        active.current = request;
        followBottom.current = true;
        changePhase('generating');
        setError('');
        setDraft('');
        setMessages(previous => [...previous,
            { id: crypto.randomUUID(), role: 'user', content: question },
            { id: request.assistantId, role: 'assistant', content: '', status: 'pending' },
        ]);
        try {
            const response = await fetch('/api/chat', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ request_id: request.id, question }), signal: request.controller.signal,
            });
            const result = await response.json();
            request.result = response.ok ? result : {
                status: 'error', error: typeof result.detail === 'string' ? result.detail : '질문을 처리하지 못했습니다.',
            };
        } catch (exception) {
            request.result = exception.name === 'AbortError'
                ? { status: 'stopped' } : { status: 'error', error: '서버에 연결할 수 없습니다. 연결 상태를 확인해 주세요.' };
        }
        if (phaseRef.current !== 'stopping') finish(request, request.result);
    }

    async function stopAnswer() {
        const request = active.current;
        if (!request || phaseRef.current !== 'generating') return;
        changePhase('stopping');
        setError('');
        try {
            const response = await fetch(`/api/chat/${request.id}/stop`, { method: 'POST' });
            if (!response.ok) throw new Error('Stop failed');
            await response.json();
            request.controller.abort();
            finish(request, { status: 'stopped' });
        } catch {
            setError('중지 요청에 실패했습니다. 다시 중지를 눌러 주세요.');
            if (request.result) finish(request, request.result);
            else changePhase('generating');
        }
    }

    function newConversation() {
        if (phaseRef.current !== 'idle') return;
        setMessages([]);
        setDraft('');
        setError('');
        input.current.focus();
    }

    const busy = phase !== 'idle';
    const stopping = phase === 'stopping';
    const buttonLabel = stopping ? '응답 중지 중' : busy ? '응답 중지' : '질문 전송';

    return (
        <div className="app-shell">
            <header className="topbar">
                <div className="brand"><span className="brand-symbol"><ChartNoAxesCombined size={19} /></span>Stock Advisor</div>
                <button className="new-chat" type="button" onClick={newConversation} disabled={busy}
                    title="새 대화" aria-label="새 대화"><Plus size={20} /></button>
            </header>

            <main ref={thread} className="thread" aria-label="대화 내역" onScroll={() => {
                const element = thread.current;
                followBottom.current = element.scrollHeight - element.scrollTop - element.clientHeight < 100;
            }}>
                {messages.length === 0 ? (
                    <div className="empty-state">
                        <div className="empty-mark"><ChartNoAxesCombined size={31} strokeWidth={1.45} /></div>
                        <h1>어떤 종목이 궁금한가요?</h1>
                    </div>
                ) : (
                    <div className="conversation" aria-live="polite" aria-relevant="additions text">
                        {messages.map(message => <Message key={message.id} message={message} />)}
                    </div>
                )}
            </main>

            <footer className="composer-area">
                <div className="composer-inner">
                    {error && <p className="connection-error" role="alert">{error}</p>}
                    <form className="composer" onSubmit={event => { event.preventDefault(); sendQuestion(); }}>
                        <textarea ref={input} value={draft} onChange={event => setDraft(event.target.value)} rows={1}
                            maxLength={8000} autoFocus placeholder="질문을 입력하세요" aria-label="질문 입력"
                            onKeyDown={event => {
                                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
                                    event.preventDefault();
                                    sendQuestion();
                                }
                            }} />
                        <button type={busy ? 'button' : 'submit'} className={`send-button ${busy || draft.trim() ? 'active' : ''}`}
                            disabled={stopping || (!busy && !draft.trim())} title={buttonLabel} aria-label={buttonLabel}
                            onClick={busy ? stopAnswer : undefined}>
                            {stopping ? <LoaderCircle className="spinner" size={20} />
                                : busy ? <Square size={16} fill="currentColor" strokeWidth={0} />
                                : <ArrowUp size={22} strokeWidth={2} />}
                        </button>
                    </form>
                    <p className="disclaimer">투자 판단과 결과에 대한 책임은 투자자 본인에게 있습니다.</p>
                </div>
            </footer>
        </div>
    );
}

createRoot(document.getElementById('root')).render(<App />);
