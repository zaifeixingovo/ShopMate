export type Source = {
  id: number;
  title: string;
  category: string;
  excerpt: string;
  score: number;
  confidence: number;
  source_type?: "knowledge" | "product";
};

export type Product = {
  id: number;
  sku: string;
  name: string;
  category: string;
  description: string;
  price: number | string;
  stock: number;
  variants: { sku: string; color: string; size: string; stock: number }[];
  keywords: string[];
  enabled: boolean;
  updated_at: string;
};

export type SupportMessage = {
  id: number;
  role: "user" | "assistant" | "agent";
  content: string;
  intent: string | null;
  sources: Source[];
  metadata_json: { handoff?: boolean; handoff_reason?: string; awaiting_order_number?: boolean; awaiting_intent?: string | null; trace_id?: string; tool_calls?: string[] };
  created_at: string;
};

export type SupportSession = {
  id: string;
  title: string;
  customer_id: string;
  created_at: string;
  updated_at: string;
  last_message: string | null;
  needs_attention: boolean;
};

export type KnowledgeEntry = {
  id: number;
  title: string;
  category: string;
  content: string;
  keywords: string[];
  enabled: boolean;
  updated_at: string;
};

export type ReviewQuestion = {
  id: number;
  session_id: string | null;
  question: string;
  intent: string;
  reason: string;
  status: string;
  resolution: string | null;
  created_at: string;
};

export type DemoOrder = {
  id: string;
  customer_id: string;
  item_name: string;
  product_sku: string | null;
  color: string | null;
  size: string | null;
  quantity: number;
  status: string;
  amount: number;
  tracking_number: string | null;
  tracking_events: {status: string; at: string}[];
};

export type DemoRefund = {
  id: string;
  order_id: string;
  customer_id: string;
  amount: number | string;
  reason: string;
  status: string;
  real_payment_changed: boolean;
  created_at: string;
  demo_only: boolean;
};

export type ClientConfig = { model_enabled: boolean; model: string; provider: string };

export type RagStatus = {
  provider: string;
  model: string;
  model_available: boolean;
  ollama_status: string;
  vector_store: string;
  collection: string;
  milvus_status: string;
  ready: boolean;
};

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new Error(detail?.detail ?? `请求失败 (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export const api = {
  agentReply: (id: string, content: string) =>
    request<SupportMessage>("/api/sessions/" + id + "/agent-messages", {
      method: "POST",
      body: JSON.stringify({ content }),
    }),
  config: () => request<ClientConfig>("/api/config"),
  sessions: (needsAttention?: boolean) => request<SupportSession[]>(`/api/sessions${needsAttention === undefined ? "" : `?needs_attention=${needsAttention}`}`),
  createSession: () => request<SupportSession>("/api/sessions", { method: "POST", body: JSON.stringify({}) }),
  deleteSession: (id: string) => request<void>(`/api/sessions/${id}`, { method: "DELETE" }),
  messages: (id: string) => request<SupportMessage[]>(`/api/sessions/${id}/messages`),
  knowledge: (includeDisabled = true) => request<KnowledgeEntry[]>(`/api/knowledge?include_disabled=${includeDisabled}`),
  createKnowledge: (payload: Omit<KnowledgeEntry, "id" | "updated_at">) =>
    request<KnowledgeEntry>("/api/knowledge", { method: "POST", body: JSON.stringify(payload) }),
  updateKnowledge: (id: number, payload: Omit<KnowledgeEntry, "id" | "updated_at">) =>
    request<KnowledgeEntry>(`/api/knowledge/${id}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteKnowledge: (id: number) => request<void>(`/api/knowledge/${id}`, { method: "DELETE" }),
  reviewQuestions: () => request<ReviewQuestion[]>("/api/review-questions"),
  resolveReview: (id: number, payload: { answer: string; title: string; category: string; keywords: string[] }) =>
    request<ReviewQuestion>(`/api/review-questions/${id}/resolve`, { method: "POST", body: JSON.stringify(payload) }),
  demoOrders: (customerId: string) => request<DemoOrder[]>(`/api/demo/orders?customer_id=${encodeURIComponent(customerId)}`),
  demoRefunds: (customerId: string) => request<DemoRefund[]>(`/api/demo/refunds?customer_id=${encodeURIComponent(customerId)}`),
  catalogProducts: () => request<Product[]>("/api/catalog/products"),
  ragStatus: () => request<RagStatus>("/api/rag/status"),
};

export async function streamMessage(
  sessionId: string,
  content: string,
  onDelta: (text: string) => void,
  onStatus?: (stage: string) => void,
): Promise<{ sources: Source[]; handoff: boolean; awaitingOrderNumber: boolean; awaitingIntent: string | null; traceId: string }> {
  const response = await fetch(`/api/sessions/${sessionId}/messages/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ content }),
  });
  if (!response.ok || !response.body) {
    const detail = await response.json().catch(() => null);
    throw new Error(detail?.detail ?? "无法连接客服服务");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result = { sources: [] as Source[], handoff: false, awaitingOrderNumber: false, awaitingIntent: null as string | null, traceId: "" };
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const event = frame.match(/^event: (.+)$/m)?.[1];
      const dataText = frame.match(/^data: (.+)$/m)?.[1];
      if (!event || !dataText) continue;
      const data = JSON.parse(dataText) as Record<string, unknown>;
      if (event === "delta") onDelta(String(data.text ?? ""));
      if (event === "status") onStatus?.(String(data.stage ?? "处理中"));
      if (event === "sources") result.sources = (data.items ?? []) as Source[];
      if (event === "done") {
        result = {
          ...result,
          handoff: Boolean(data.handoff),
          awaitingOrderNumber: Boolean(data.awaiting_order_number),
          awaitingIntent: typeof data.awaiting_intent === "string" ? data.awaiting_intent : null,
          traceId: String(data.trace_id ?? ""),
        };
      }
    }
  }
  return result;
}
