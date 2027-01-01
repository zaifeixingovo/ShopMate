import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  Activity, AlertTriangle, ArrowDownLeft, BookOpen, Bot, Check, ChevronDown,
  CircleHelp, Clock3, ExternalLink, FilePlus2, Inbox, LoaderCircle, MessageSquareText,
  MoreHorizontal, Plus, Search, Send, Settings2, ShieldCheck, ShoppingBag, Sparkles,
  TicketCheck, Trash2, UserRound, X,
} from "lucide-react";
import {
  api, streamMessage, type ClientConfig, type DemoOrder, type DemoRefund, type KnowledgeEntry, type Product,
  type RagStatus, type ReviewQuestion, type Source, type SupportMessage, type SupportSession,
} from "./api";

type View = "inbox" | "knowledge" | "catalog" | "review";

const quickQuestions = ["邮费是多少？", "签收后几天内可以退货？", "你们有哪些衣服？"];

function formatTime(value: string) {
  return new Intl.DateTimeFormat("zh-CN", { hour: "2-digit", minute: "2-digit" }).format(new Date(value));
}

function formatRelative(value: string) {
  const date = new Date(value);
  const today = new Date();
  if (date.toDateString() === today.toDateString()) return formatTime(value);
  return new Intl.DateTimeFormat("zh-CN", { month: "numeric", day: "numeric" }).format(date);
}

function orderStatusLabel(status: string) {
  return ({ processing: "处理中", shipped: "运输中", delivered: "已送达", cancelled: "已取消" } as Record<string, string>)[status] ?? status;
}

function App() {
  const [view, setView] = useState<View>("inbox");
  const [config, setConfig] = useState<ClientConfig | null>(null);
  const [sessions, setSessions] = useState<SupportSession[]>([]);
  const [activeSession, setActiveSession] = useState("");
  const [messages, setMessages] = useState<SupportMessage[]>([]);
  const [knowledge, setKnowledge] = useState<KnowledgeEntry[]>([]);
  const [questions, setQuestions] = useState<ReviewQuestion[]>([]);
  const [orders, setOrders] = useState<DemoOrder[]>([]);
  const [refunds, setRefunds] = useState<DemoRefund[]>([]);
  const [products, setProducts] = useState<Product[]>([]);
  const [ragStatus, setRagStatus] = useState<RagStatus | null>(null);
  const [input, setInput] = useState("");
  const [agentReply, setAgentReply] = useState("");
  const [busy, setBusy] = useState(false);
  const [agentReplyBusy, setAgentReplyBusy] = useState(false);
  const [sessionFilter, setSessionFilter] = useState<"all" | "attention">("all");
  const [streamStatus, setStreamStatus] = useState("Agent 正在处理");
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [selectedSource, setSelectedSource] = useState<Source | null>(null);
  const initializingSession = useRef(false);

  const reloadWorkspace = useCallback(async () => {
    const [nextConfig, nextSessions, nextKnowledge, nextQuestions, nextProducts, nextRagStatus] = await Promise.all([
      api.config(), api.sessions(), api.knowledge(), api.reviewQuestions(), api.catalogProducts(), api.ragStatus(),
    ]);
    setConfig(nextConfig);
    setSessions(nextSessions);
    setKnowledge(nextKnowledge);
    setQuestions(nextQuestions);
    setProducts(nextProducts);
    setRagStatus(nextRagStatus);
    if (nextSessions.length) setActiveSession((current) => current || nextSessions[0].id);
    if (!nextSessions.length && !initializingSession.current) {
      initializingSession.current = true;
      try {
        const created = await api.createSession();
        setSessions((current) => current.length ? current : [created]);
        setActiveSession((current) => current || created.id);
      } finally {
        initializingSession.current = false;
      }
    }
  }, []);

  useEffect(() => {
    const customerId = sessions.find((item) => item.id === activeSession)?.customer_id;
    if (!customerId) return;
    void Promise.all([api.demoOrders(customerId), api.demoRefunds(customerId)])
      .then(([nextOrders, nextRefunds]) => {
        setOrders(nextOrders);
        setRefunds(nextRefunds);
      })
      .catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "读取当前账户订单失败"));
  }, [activeSession, sessions]);

  useEffect(() => {
    void reloadWorkspace().catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "服务连接失败"));
  }, [reloadWorkspace]);

  const loadMessages = useCallback(async (sessionId: string) => {
    if (!sessionId) return;
    try {
      setMessages(await api.messages(sessionId));
      setError("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "读取对话失败");
    }
  }, []);

  useEffect(() => { void loadMessages(activeSession); }, [activeSession, loadMessages]);

  async function createConversation() {
    try {
      const created = await api.createSession();
      setSessions((current) => [created, ...current]);
      setActiveSession(created.id);
      setView("inbox");
      setMessages([]);
      setInput("");
      setError("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "创建会话失败");
    }
  }

  async function deleteConversation(id: string) {
    if (!window.confirm("删除这段会话及其消息？")) return;
    try {
      await api.deleteSession(id);
      const next = sessions.filter((item) => item.id !== id);
      setSessions(next);
      if (activeSession === id) {
        if (next.length) setActiveSession(next[0].id);
        else {
          setActiveSession("");
          const created = await api.createSession();
          setSessions([created]);
          setActiveSession(created.id);
        }
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "删除会话失败");
    }
  }

  async function sendMessage(event?: FormEvent, preset?: string) {
    event?.preventDefault();
    const content = (preset ?? input).trim();
    if (!content || busy || !activeSession) return;
    const previousMessages = messages;
    setInput("");
    setBusy(true);
    setStreamStatus(config?.model_enabled ? "正在连接模型并检索知识依据" : "正在识别问题并检索知识依据");
    setError("");
    const placeholderId = -Date.now();
    setMessages((current) => [
      ...current,
      { id: placeholderId - 1, role: "user", content, intent: null, sources: [], metadata_json: {}, created_at: new Date().toISOString() },
      { id: placeholderId, role: "assistant", content: "", intent: null, sources: [], metadata_json: {}, created_at: new Date().toISOString() },
    ]);
    let streamed = "";
    try {
      await streamMessage(activeSession, content, (delta) => {
        streamed += delta;
        setMessages((current) => current.map((message) => message.id === placeholderId ? { ...message, content: streamed } : message));
      }, (stage) => {
        setStreamStatus(stage);
      });
      await loadMessages(activeSession);
      const [nextSessions, nextQuestions] = await Promise.all([api.sessions(), api.reviewQuestions()]);
      setSessions(nextSessions);
      setQuestions(nextQuestions);
    } catch (reason) {
      setMessages(previousMessages);
      setError(reason instanceof Error ? reason.message : "发送消息失败");
    } finally {
      setBusy(false);
    }
  }

  const lastHandoffIndex = messages.reduce(
    (last, message, index) =>
      message.role === "assistant" && message.metadata_json?.handoff ? index : last,
    -1,
  );
  const lastAgentReplyIndex = messages.reduce(
    (last, message, index) => message.role === "agent" ? index : last,
    -1,
  );
  const awaitingHumanReply = lastHandoffIndex > lastAgentReplyIndex;

  async function sendAgentReply(event: FormEvent) {
    event.preventDefault();
    const content = agentReply.trim();
    if (!content || !activeSession || !awaitingHumanReply || agentReplyBusy) return;
    setAgentReplyBusy(true);
    setError("");
    try {
      const saved = await api.agentReply(activeSession, content);
      setMessages((current) => [...current, saved]);
      setAgentReply("");
      const [nextSessions, nextQuestions] = await Promise.all([api.sessions(), api.reviewQuestions()]);
      setSessions(nextSessions);
      setQuestions(nextQuestions);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "人工回复发送失败");
    } finally {
      setAgentReplyBusy(false);
    }
  }

  const visibleSessions = useMemo(() => {
    const normalized = search.trim().toLowerCase();
    return sessions.filter((item) =>
      (sessionFilter === "all" || item.needs_attention)
      && (!normalized || `${item.title} ${item.last_message ?? ""}`.toLowerCase().includes(normalized)),
    );
  }, [sessions, search, sessionFilter]);

  const activeTitle = view === "inbox" ? "客服接待" : view === "knowledge" ? "知识库" : view === "catalog" ? "商品目录" : "待补充问题";

  return (
    <div className="app-shell">
      <aside className="app-sidebar">
        <a className="brand" href="#home" aria-label="ShopMate 首页">
          <span className="brand-mark"><ShoppingBag size={19} /></span>
          <span className="brand-copy"><strong>ShopMate</strong><small>SUPPORT DESK</small></span>
        </a>
        <div className="workspace-label">工作台</div>
        <nav className="primary-nav" aria-label="主导航">
          <button className={view === "inbox" ? "active" : ""} onClick={() => setView("inbox")}><MessageSquareText size={17} /><span>客服接待</span><span className="nav-count">{sessions.length}</span></button>
          <button className={view === "knowledge" ? "active" : ""} onClick={() => setView("knowledge")}><BookOpen size={17} /><span>知识库</span><span className="nav-count">{knowledge.length}</span></button>
          <button className={view === "catalog" ? "active" : ""} onClick={() => setView("catalog")}><ShoppingBag size={17} /><span>商品目录</span><span className="nav-count">{products.length}</span></button>
          <button className={view === "review" ? "active" : ""} onClick={() => setView("review")}><Inbox size={17} /><span>待跟进</span>{questions.length > 0 && <span className="nav-alert">{questions.length}</span>}</button>
        </nav>
        <div className="sidebar-bottom">
          <div className="sidebar-status"><span className="status-indicator" /><span>{config?.model_enabled ? config.model : "本地演示模式"}</span></div>
          <div className="sidebar-user"><span className="user-avatar">Q</span><span><strong>演示客服</strong><small>本地工作区</small></span><MoreHorizontal size={18} /></div>
        </div>
      </aside>

      <main className="main-shell">
        <header className="topbar">
          <div className="breadcrumbs"><span>ShopMate</span><span className="crumb-separator">/</span><strong>{activeTitle}</strong></div>
          <div className="topbar-right">
            <span className={`environment-pill ${ragStatus?.ready ? "model-active" : ""}`} title={ragStatus?.ready ? "BM25 + Ollama BGE-M3 + standalone Milvus 已就绪" : "Milvus/BGE-M3 向量检索暂不可用，将使用 BM25"}><span />{ragStatus?.ready ? "RAG · BM25 + BGE-M3" : "RAG 降级 · BM25"}</span>
            {config?.model_enabled && <span className="environment-pill model-active"><span />{config.model}</span>}
            <button className="icon-button" onClick={() => void reloadWorkspace().catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "刷新服务状态失败"))} title="刷新服务状态" aria-label="刷新服务状态"><Activity size={17} /></button>
            <a className="icon-button" href="/docs" target="_blank" rel="noreferrer" title="打开 API 文档" aria-label="打开 API 文档"><Settings2 size={17} /></a>
          </div>
        </header>

        {error && <div className="error-banner" role="alert"><AlertTriangle size={17} /><span>{error}</span><button onClick={() => setError("")} aria-label="关闭提示"><X size={15} /></button></div>}

        {view === "inbox" && (
          <div className="inbox-layout">
            <aside className="conversation-list">
              <div className="panel-heading"><div><h1>客服接待</h1><span>会话与顾客咨询</span></div><button className="primary-icon-button" onClick={() => void createConversation()} title="新建会话" aria-label="新建会话"><Plus size={18} /></button></div>
              <label className="search-field"><Search size={16} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="搜索会话" /><kbd>/</kbd></label>
              <div className="conversation-filter"><button className={sessionFilter === "all" ? "selected" : ""} onClick={() => setSessionFilter("all")}>全部 <span>{sessions.length}</span></button><button className={sessionFilter === "attention" ? "selected" : ""} onClick={() => setSessionFilter("attention")}>待跟进 <span>{sessions.filter((item) => item.needs_attention).length}</span></button></div>
              <div className="conversation-items">
                {visibleSessions.map((session) => (
                  <div className={`conversation-row ${activeSession === session.id ? "selected" : ""}`} key={session.id}>
                    <button onClick={() => { setActiveSession(session.id); setView("inbox"); }}>
                      <span className="conversation-avatar"><UserRound size={17} /></span>
                      <span className="conversation-copy"><strong>{session.title || "新对话"}</strong><small>{session.last_message || "等待顾客提问"}</small></span>
                      <time>{formatRelative(session.updated_at)}</time>
                    </button>
                    <button className="delete-session" onClick={() => void deleteConversation(session.id)} title="删除会话" aria-label="删除会话"><Trash2 size={14} /></button>
                  </div>
                ))}
                {!visibleSessions.length && <div className="empty-list">没有匹配的会话</div>}
              </div>
              <div className="conversation-footnote"><ShieldCheck size={15} /> 对话记录保存在本地数据库</div>
            </aside>

            <section className="chat-workspace">
              <header className="chat-header">
                <div className="customer-title"><span className="customer-avatar"><UserRound size={18} /></span><span><strong>{sessions.find((item) => item.id === activeSession)?.title || "顾客会话"}</strong><small>演示顾客 · {activeSession.slice(0, 8)}</small></span></div>
                <div className="chat-header-actions"><span className="conversation-open"><i />进行中</span><button className="icon-button" aria-label="更多对话操作"><MoreHorizontal size={18} /></button></div>
              </header>
              <div className="message-stream" id="message-stream">
                {messages.length === 0 ? (
                  <div className="welcome-state">
                    <span className="welcome-icon"><Sparkles size={22} /></span>
                    <h2>有什么可以帮到顾客？</h2>
                    <p>根据对话、演示商品目录、订单记录和店铺知识回答；缺少依据时转人工跟进。</p>
                    <div className="quick-question-list">{quickQuestions.map((question) => <button key={question} onClick={() => void sendMessage(undefined, question)}><span>{question}</span><ArrowDownLeft size={15} /></button>)}</div>
                  </div>
                ) : messages.map((message) => (
                  <MessageRow key={message.id} message={message} onSelectSource={setSelectedSource} />
                ))}
                {busy && messages[messages.length - 1]?.role === "assistant" && !messages[messages.length - 1]?.content && <div className="typing-state"><LoaderCircle size={15} className="spin" /><span>{streamStatus}</span></div>}
              </div>
              {awaitingHumanReply && <form className="agent-reply-composer" onSubmit={(event) => void sendAgentReply(event)}>
                <div className="agent-reply-heading"><strong><UserRound size={14} /> 人工客服回复</strong><span>发送后会保存到会话并关闭本次待跟进</span></div>
                <textarea value={agentReply} onChange={(event) => setAgentReply(event.target.value)} placeholder="输入人工核实后的回复内容…" rows={2} maxLength={2000} />
                <div className="composer-footer"><span><ShieldCheck size={14} /> 发送后顾客可在本会话中看到</span><button className="send-button" type="submit" disabled={agentReplyBusy || !agentReply.trim()}>{agentReplyBusy ? <LoaderCircle size={15} className="spin" /> : <Send size={15} />}<span>{agentReplyBusy ? "发送中" : "发送人工回复"}</span></button></div>
              </form>}
              <form className="composer" onSubmit={(event) => void sendMessage(event)}>
                <textarea value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(); } }} placeholder="模拟顾客发送消息，Enter 发送，Shift + Enter 换行" rows={2} maxLength={2000} />
                <div className="composer-footer"><span><CircleHelp size={14} /> 演示输入：模拟顾客发送消息以测试接待流程</span><button className="send-button" type="submit" disabled={busy || !input.trim()}><Send size={16} /><span>发送顾客消息</span></button></div>
              </form>
            </section>

            <aside className="context-panel">
              <section className="context-section">
                <div className="context-heading"><div><span className="section-kicker">CUSTOMER</span><h2>顾客信息</h2></div><button className="icon-button" title="顾客信息"><MoreHorizontal size={17} /></button></div>
                <div className="customer-card"><span className="customer-avatar large"><UserRound size={20} /></span><div><strong>演示顾客</strong><small>演示账户</small></div></div>
                <div className="detail-line"><span>顾客编号</span><strong>demo-customer</strong></div>
                <div className="detail-line"><span>关联订单</span><strong>{orders.length} 笔演示数据</strong></div>
              </section>
              <section className="context-section orders-section">
                <div className="context-heading"><div><span className="section-kicker">SAMPLE DATA</span><h2>演示订单</h2></div><button className="text-button" onClick={() => void reloadWorkspace()}>刷新</button></div>
                <p className="context-note">仅供本地验证，不连接真实店铺。</p>
                {orders.map((order) => <button className="order-card" key={order.id} onClick={() => void sendMessage(undefined, `帮我查一下订单 ${order.id} 的物流`)}><span className="order-icon"><ShoppingBag size={16} /></span><span className="order-copy"><strong>{order.item_name}</strong><small>{order.id} · {orderStatusLabel(order.status)}</small></span><ChevronDown size={15} className="order-arrow" /></button>)}
              </section>
              <section className="context-section">
                <div className="context-heading"><div><span className="section-kicker">SIMULATED SERVICE</span><h2>模拟退款记录</h2></div><span className="nav-count">{refunds.length}</span></div>
                <p className="context-note">仅写入演示数据库，不会发生真实资金变动。</p>
                {refunds.slice(0, 3).map((refund) => <div className="detail-line" key={refund.id}><span>{refund.order_id} · ¥{Number(refund.amount).toFixed(2)}</span><strong>{refund.status === "simulated_success" ? "模拟成功" : refund.status}</strong></div>)}
                {!refunds.length && <p className="context-note">暂无记录；可用符合演示条件的订单测试退款模拟。</p>}
              </section>
              <section className="safety-note"><ShieldCheck size={17} /><span><strong>安全回复</strong><small>优先利用对话上下文和演示店铺数据；知识不足或目录无匹配时转人工核实。</small></span></section>
            </aside>
          </div>
        )}

        {view === "knowledge" && <KnowledgeView entries={knowledge} onReload={() => void reloadWorkspace()} />}
        {view === "catalog" && <ProductCatalogView products={products} />}
        {view === "review" && <ReviewView questions={questions} onReload={() => void reloadWorkspace()} />}
      </main>
      {selectedSource && <div className="drawer-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setSelectedSource(null); }}><aside className="source-drawer"><header><div><span className="section-kicker">{selectedSource.source_type === "product" ? "STORE CATALOG" : "KNOWLEDGE SOURCE"}</span><h2>引用依据</h2></div><button className="icon-button" onClick={() => setSelectedSource(null)} aria-label="关闭"><X size={18} /></button></header><div className="source-detail"><span className="source-category">{selectedSource.category}</span><h3>{selectedSource.title}</h3><p>{selectedSource.excerpt}</p>{selectedSource.source_type !== "product" && <><div className="source-score"><span>RAG 证据置信提示</span><strong>{Math.round(selectedSource.confidence * 100)}%</strong></div><small>由 BM25 与 BGE-M3 语义向量检索通过 RRF 排名合成；不是经过校准的概率。</small></>}</div></aside></div>}
    </div>
  );
}

function MessageRow({ message, onSelectSource }: { message: SupportMessage; onSelectSource: (source: Source) => void }) {
  const isAssistant = message.role === "assistant";
  const isAgent = message.role === "agent";
  return (
    <article className={"message-row " + (isAssistant ? "assistant" : isAgent ? "agent" : "customer")}>
      <span className={"message-avatar " + (isAssistant ? "bot" : isAgent ? "agent-avatar" : "person")}>{isAssistant ? <Bot size={17} /> : <UserRound size={16} />}</span>
      <div className="message-body">
        <div className="message-meta"><strong>{isAssistant ? "ShopMate 助手" : isAgent ? "人工客服" : "顾客"}</strong><time>{formatTime(message.created_at)}</time>{message.metadata_json?.handoff && <span className="handoff-tag"><ArrowDownLeft size={12} />已转人工</span>}</div>
        <p className="message-content">{message.content}</p>
        {message.sources?.length > 0 && <div className="citation-list"><span><BookOpen size={13} /> 参考依据</span>{message.sources.map((source) => <button key={source.id} onClick={() => onSelectSource(source)}><FilePlus2 size={13} />{source.title}<ExternalLink size={12} /></button>)}</div>}
        {message.metadata_json?.handoff_reason && <div className="handoff-reason"><AlertTriangle size={13} />{message.metadata_json.handoff_reason}</div>}
        {message.metadata_json?.trace_id && <small className="trace-id">TRACE {message.metadata_json.trace_id}</small>}
      </div>
    </article>
  );
}

function KnowledgeView({ entries, onReload }: { entries: KnowledgeEntry[]; onReload: () => void }) {
  const emptyForm = { title: "", category: "售后政策", content: "", keywords: "", enabled: true };
  const [form, setForm] = useState(emptyForm);
  const [editing, setEditing] = useState<number | null>(null);
  const [showForm, setShowForm] = useState(false);
  const [filter, setFilter] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const rows = entries.filter((entry) => `${entry.title} ${entry.category} ${entry.keywords.join(" ")}`.toLowerCase().includes(filter.toLowerCase()));

  function startEdit(entry: KnowledgeEntry) {
    setEditing(entry.id);
    setForm({ title: entry.title, category: entry.category, content: entry.content, keywords: entry.keywords.join("，"), enabled: entry.enabled });
    setShowForm(true);
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError("");
    const payload = { ...form, keywords: form.keywords.split(/[，,]/).map((value) => value.trim()).filter(Boolean) };
    try {
      if (editing) await api.updateKnowledge(editing, payload);
      else await api.createKnowledge(payload);
      setShowForm(false);
      setEditing(null);
      setForm(emptyForm);
      onReload();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "保存失败");
    } finally {
      setSaving(false);
    }
  }

  async function remove(entry: KnowledgeEntry) {
    if (!window.confirm(`删除知识条目“${entry.title}”？`)) return;
    try { await api.deleteKnowledge(entry.id); onReload(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "删除失败"); }
  }

  return (
    <section className="management-page">
      <header className="management-header"><div><span className="section-kicker">KNOWLEDGE MANAGEMENT</span><h1>知识库</h1><p>维护客服回答依据；停用的条目不会参与检索。</p></div><button className="primary-button" onClick={() => { setEditing(null); setForm(emptyForm); setShowForm(true); }}><Plus size={16} /> 新增知识</button></header>
      <div className="management-toolbar"><label className="search-field"><Search size={16} /><input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="搜索标题、分类或关键词" /></label><span>{entries.filter((item) => item.enabled).length} 条启用 · 共 {entries.length} 条</span></div>
      {error && <div className="inline-error" role="alert">{error}</div>}
      {showForm && <form className="knowledge-form" onSubmit={(event) => void save(event)}><div className="form-title"><strong>{editing ? "编辑知识条目" : "新增知识条目"}</strong><button type="button" className="icon-button" onClick={() => setShowForm(false)} aria-label="关闭"><X size={17} /></button></div><div className="form-grid"><label>标题<input required minLength={2} maxLength={180} value={form.title} onChange={(event) => setForm({ ...form, title: event.target.value })} /></label><label>分类<input required minLength={2} maxLength={64} value={form.category} onChange={(event) => setForm({ ...form, category: event.target.value })} /></label></div><label>知识内容<textarea required minLength={10} maxLength={6000} rows={4} value={form.content} onChange={(event) => setForm({ ...form, content: event.target.value })} /></label><label>检索关键词<input value={form.keywords} onChange={(event) => setForm({ ...form, keywords: event.target.value })} placeholder="用中文逗号分隔" /></label><label className="checkbox-line"><input type="checkbox" checked={form.enabled} onChange={(event) => setForm({ ...form, enabled: event.target.checked })} />启用检索</label><div className="form-actions"><button type="button" className="secondary-button" onClick={() => setShowForm(false)}>取消</button><button className="primary-button" disabled={saving}>{saving ? <LoaderCircle className="spin" size={16} /> : <Check size={16} />}保存条目</button></div></form>}
      <div className="knowledge-table-wrap"><table className="knowledge-table"><thead><tr><th>知识条目</th><th>分类</th><th>关键词</th><th>状态</th><th>操作</th></tr></thead><tbody>{rows.map((entry) => <tr key={entry.id}><td><strong>{entry.title}</strong><p>{entry.content}</p></td><td><span className="category-chip">{entry.category}</span></td><td><div className="keyword-list">{entry.keywords.slice(0, 4).map((keyword) => <span key={keyword}>{keyword}</span>)}</div></td><td><span className={`enabled-state ${entry.enabled ? "on" : "off"}`}><i />{entry.enabled ? "启用" : "停用"}</span></td><td><div className="row-actions"><button onClick={() => startEdit(entry)}>编辑</button><button className="danger-action" onClick={() => void remove(entry)} aria-label={`删除 ${entry.title}`}><Trash2 size={14} /></button></div></td></tr>)}</tbody></table>{rows.length === 0 && <div className="empty-management">没有找到匹配条目。</div>}</div>
      <div className="management-footnote"><ShieldCheck size={15} /> 客服回答只引用已启用知识；知识库变更会立即影响后续检索。</div>
    </section>
  );
}

function ProductCatalogView({ products }: { products: Product[] }) {
  return (
    <section className="management-page">
      <header className="management-header"><div><span className="section-kicker">DEMO STORE INTEGRATION</span><h1>模拟店铺商品目录</h1><p>客服 Agent 从这份本地演示目录查询商品、售价和库存。数据不连接真实店铺。</p></div><span className="open-queue-count"><ShoppingBag size={16} />{products.length} 款商品</span></header>
      <div className="product-catalog-grid">
        {products.map((product) => (
          <article className="product-catalog-card" key={product.id}>
            <div className="product-catalog-card__top"><span className="category-chip">{product.category}</span><span className={product.stock > 0 ? "stock-pill in-stock" : "stock-pill out-of-stock"}>{product.stock > 0 ? `库存 ${product.stock}` : "暂时无货"}</span></div>
            <h2>{product.name}</h2>
            <p>{product.description}</p>
            <details className="variant-details">
              <summary>颜色、尺码与规格库存</summary>
              <div className="variant-list">
                {product.variants.map((variant) => (
                  <span key={variant.sku} className={variant.stock > 0 ? "variant-in-stock" : "variant-out-of-stock"}>
                    {variant.color} · {variant.size}：{variant.stock}件
                  </span>
                ))}
              </div>
            </details>
            <div className="product-catalog-card__bottom"><strong>¥{Number(product.price).toFixed(2)}</strong><small>{product.sku}</small></div>
          </article>
        ))}
      </div>
      <div className="management-footnote"><ShieldCheck size={15} />商品资料作为 Agent 的结构化查询依据；没有匹配到的商品或库存信息会转交人工核实。</div>
    </section>
  );
}

function ReviewView({ questions, onReload }: { questions: ReviewQuestion[]; onReload: () => void }) {
  const [selected, setSelected] = useState<ReviewQuestion | null>(null);
  const [title, setTitle] = useState("");
  const [category, setCategory] = useState("常见问题");
  const [answer, setAnswer] = useState("");
  const [keywords, setKeywords] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  async function resolve(event: FormEvent) {
    event.preventDefault();
    if (!selected) return;
    setSaving(true);
    setError("");
    try {
      await api.resolveReview(selected.id, { title, category, answer, keywords: keywords.split(/[，,]/).map((item) => item.trim()).filter(Boolean) });
      setSelected(null);
      setTitle(""); setAnswer(""); setKeywords("");
      onReload();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "保存审核结果失败");
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="management-page">
      <header className="management-header"><div><span className="section-kicker">HUMAN REVIEW LOOP</span><h1>待跟进问题</h1><p>无可靠知识或商品证据、用户要求人工、投诉及高风险问题会进入这里。</p></div><span className="open-queue-count"><Inbox size={17} />{questions.length} 条待处理</span></header>
      {error && <div className="inline-error" role="alert">{error}</div>}
      <div className="review-list">{questions.map((question) => <article className="review-item" key={question.id}><div className="review-icon"><CircleHelp size={18} /></div><div className="review-content"><div className="review-meta"><span className="status-pending"><i />待补充</span><span>{question.reason}</span><time><Clock3 size={13} />{formatTime(question.created_at)}</time></div><h2>{question.question}</h2><p>意图：{question.intent}{question.session_id ? ` · 会话 ${question.session_id.slice(0, 8)}` : ""}</p></div><button className="secondary-button" onClick={() => { setSelected(question); setTitle(question.question.slice(0, 80)); setAnswer(""); setKeywords(""); }}>补充知识 <Plus size={15} /></button></article>)}{questions.length === 0 && <div className="review-empty"><span><TicketCheck size={24} /></span><h2>问题池是空的</h2><p>这里显示需要人工跟进或核实的重点问题。</p></div>}</div>
      {selected && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setSelected(null); }}><form className="resolve-modal" onSubmit={(event) => void resolve(event)}><header><div><span className="section-kicker">KNOWLEDGE FLYWHEEL</span><h2>将答案补入知识库</h2></div><button className="icon-button" type="button" onClick={() => setSelected(null)} aria-label="关闭"><X size={18} /></button></header><div className="question-quote"><small>顾客原问题</small><p>{selected.question}</p><span>{selected.reason}</span></div><label>知识标题<input required minLength={2} value={title} onChange={(event) => setTitle(event.target.value)} /></label><label>分类<input required minLength={2} value={category} onChange={(event) => setCategory(event.target.value)} /></label><label>审核后的标准答复<textarea required minLength={10} rows={5} value={answer} onChange={(event) => setAnswer(event.target.value)} placeholder="请填写审核确认、可公开给顾客的答复" /></label><label>检索关键词<input value={keywords} onChange={(event) => setKeywords(event.target.value)} placeholder="用中文逗号分隔" /></label><p className="modal-note"><ShieldCheck size={14} />保存后会新增一条启用知识，并关闭此问题。</p>{error && <div className="inline-error">{error}</div>}<footer><button type="button" className="secondary-button" onClick={() => setSelected(null)}>取消</button><button className="primary-button" disabled={saving}>{saving ? <LoaderCircle className="spin" size={16} /> : <Check size={16} />}保存并更新知识</button></footer></form></div>}
    </section>
  );
}

export default App;
